###############################################################################
# fp8 forward+backward accuracy test, COPIED from tests/pytorch/ops/test_mega_moe_fused.py.
# The forward runner is mega_moe_forward_fp8 (autograd.Function -> mega_moe_backward_fp8); grads are
# taken with autograd.grad exactly like the bf16 test. References: turbo DeepEP MoE (differentiable,
# the golden for dx/dl1/dl2/dtw) + bf16 mega (mega_moe_fused, sanity). fp8 thresholds are relaxed
# (fp8 quant floor ~28dB per single GEMM; the 4-stage fwd + 5-stage bwd chain lands ~23dB), while the
# bf16 sanity keeps the real 25dB floor. Structure/warmup/config kept identical to the proven bf16 test.
#
# CRITICAL ordering: bf16 (has_scale=False) and fp8 (has_scale=True) share ONE global symm singleton;
# a key switch destroys+rebuilds it. So each path runs fully in sequence (turbo -> bf16 warmup+capture
# -> fp8 warmup+measure), never alternating.
###############################################################################
from __future__ import annotations

import math
import unittest

import pytest  # noqa: E402
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.testing._internal.common_distributed import MultiProcContinuousTest, skip_if_lt_x_gpu
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import primus_turbo.pytorch as turbo  # noqa: E402
from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250  # noqa: E402

if is_gfx1250():
    pytest.skip("mega_moe_fused is not supported on gfx1250", allow_module_level=True)

from primus_turbo.pytorch.ops import grouped_gemm as _turbo_gg  # noqa: E402
from primus_turbo.pytorch.ops.moe.mega_moe_fused import mega_moe_fused  # noqa: E402
from primus_turbo.flydsl.mega.mega_moe_fp8 import mega_moe_forward_fp8  # noqa: E402
from tests.pytorch.test_utils import compute_snr  # noqa: E402

# fp8 quant floor ~28dB/GEMM; the fwd(4-stage)+bwd(5-stage) fp8 chain lands ~23dB vs the turbo golden.
_FP8_SNR_DB = 18.0   # fp8 fwd/grads vs turbo (relaxed; observed ~23-24dB)
_BF16_SNR_DB = 25.0  # bf16 mega vs turbo sanity (real floor; observed 28-35dB)

skip_unless_gfx950 = unittest.skipUnless(
    torch.cuda.is_available() and is_gfx950(), "mega_moe_fused only supports gfx950"
)


def _weighted_swiglu(fc1_out, weights):
    gate, up = fc1_out.chunk(2, dim=-1)
    return F.silu(gate) * up * weights


def generate_inputs(rank, world, *, num_tokens, hidden, inter, num_experts, num_topk, device="cuda"):
    epr = num_experts // world
    g = torch.Generator(device=device).manual_seed(1234 + rank)
    x = torch.randn((num_tokens, hidden), generator=g, device=device, dtype=torch.float32).bfloat16()
    l1_weight = torch.randn((epr, 2 * inter, hidden), generator=g, device=device, dtype=torch.bfloat16)
    l1_weight *= 2.0 / math.sqrt(hidden)
    l2_weight = torch.randn((epr, hidden, inter), generator=g, device=device, dtype=torch.bfloat16)
    l2_weight *= 2.0 / math.sqrt(inter)
    logits = torch.randn(num_tokens, num_experts, generator=g, device=device, dtype=torch.float32)
    topk_weight, topk_idx = torch.topk(logits.softmax(-1), num_topk, dim=-1)
    return x, l1_weight, l2_weight, topk_idx.to(torch.int64), topk_weight.to(torch.float32)


def baseline_reference(group, x, topk_idx, topk_weight, l1_weight, l2_weight, *, num_experts, num_topk):
    """Turbo DeepEP MoE forward; differentiable in x/l1/l2/topk_weight -> the backward golden."""
    gate_logits = torch.zeros(x.shape[0], num_experts, device=x.device, dtype=torch.float32).scatter(
        1, topk_idx, topk_weight
    )
    dispatcher = turbo.modules.DeepEPTokenDispatcher(
        num_experts=num_experts, router_topk=num_topk, ep_group=group, deepep_num_use_cu=80
    )
    permuted_hidden, tokens_per_expert, permuted_probs = dispatcher.token_dispatch(
        x, gate_logits, indices=topk_idx
    )
    group_lens = tokens_per_expert.to(device=x.device, dtype=torch.int64)
    fc1_out = _turbo_gg(permuted_hidden, l1_weight, group_lens, trans_b=True)
    inter = _weighted_swiglu(fc1_out, permuted_probs.unsqueeze(-1)).to(x.dtype)
    fc2_out = _turbo_gg(inter, l2_weight, group_lens, trans_b=True)
    return dispatcher.token_combine(fc2_out)


@instantiate_parametrized_tests
class MegaMoEFusedFP8Test(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls) -> str:
        return "nccl"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _setup_device(self):
        torch.cuda.set_device(self.device)
        torch.manual_seed(42 + self.rank)

    def _snr(self, actual, ref, *, tag):
        snr = torch.tensor([compute_snr(ref, actual)], device=self.device)
        dist.all_reduce(snr, op=dist.ReduceOp.MIN)
        snr = float(snr.item())
        if self.rank == 0:
            print(f"[{tag}] min SNR = {snr:.2f} dB", flush=True)
        return snr

    @staticmethod
    def _grads(fwd, x, l1, l2, tw, gy, iters):
        """iters fwd+bwd on the persistent symm (warmup + measured last); returns (y, [dx,dl1,dl2,dtw])."""
        xm = x.detach().requires_grad_(True)
        l1m = l1.detach().requires_grad_(True)
        l2m = l2.detach().requires_grad_(True)
        twm = tw.detach().requires_grad_(True)
        y = gs = None
        for _ in range(iters):
            y = fwd(xm, twm, l1m, l2m)
            gs = torch.autograd.grad(y, [xm, l1m, l2m, twm], gy, retain_graph=False)
        return y.detach().clone(), [g.detach().clone() for g in gs]

    @skip_unless_gfx950
    @skip_if_lt_x_gpu(8)
    @parametrize("hidden, inter, num_experts, num_topk, num_tokens", [(7168, 2048, 256, 8, 8192)])
    def test_forward_backward_fp8(self, hidden, inter, num_experts, num_topk, num_tokens):
        self._setup_device()
        group = dist.group.WORLD
        x, l1, l2, ti, tw = generate_inputs(
            self.rank, self.world_size, num_tokens=num_tokens, hidden=hidden, inter=inter,
            num_experts=num_experts, num_topk=num_topk, device=self.device,
        )
        gy = torch.randn(x.shape, device=self.device, dtype=torch.bfloat16)

        # turbo DeepEP reference (differentiable) -- the golden for fwd + dx/dl1/dl2/dtw
        xt = x.detach().requires_grad_(True); l1t = l1.detach().requires_grad_(True)
        l2t = l2.detach().requires_grad_(True); twt = tw.detach().requires_grad_(True)
        yt = baseline_reference(group, xt, ti, twt, l1t, l2t, num_experts=num_experts, num_topk=num_topk)
        gt = [g.detach().clone() for g in torch.autograd.grad(yt, [xt, l1t, l2t, twt], gy)]
        yt = yt.detach().clone()
        torch.cuda.synchronize(); group.barrier()

        # bf16 mega (sanity): fully warm its persistent symm + capture BEFORE fp8 switches the singleton
        y_bf, g_bf = self._grads(
            lambda a, twm, b, c: mega_moe_fused(group, a, ti, twm, b, c), x, l1, l2, tw, gy, 4)
        torch.cuda.synchronize(); group.barrier()

        # fp8 mega: switches the singleton to has_scale=True; 4-iter warmup on the persistent fp8 symm
        y_fp, g_fp = self._grads(
            lambda a, twm, b, c: mega_moe_forward_fp8(a, b, c, group, ti, twm), x, l1, l2, tw, gy, 4)
        torch.cuda.synchronize(); group.barrier()

        labels = ["dx", "dl1_weight", "dl2_weight", "dtw"]
        # bf16-vs-turbo sanity (fwd + 4 grads) -- proves harness/reference are valid (~28-35dB)
        self._snr(y_bf, yt, tag="fwd bf16-vs-turbo(sanity)")
        for i, lb in enumerate(labels):
            self._snr(g_bf[i], gt[i], tag=f"{lb} bf16-vs-turbo(sanity)")
        # fp8-vs-turbo (the real assertions) + fp8-vs-bf16 (reported)
        s_fwd = self._snr(y_fp, yt, tag="fwd fp8-vs-turbo")
        self._snr(y_fp, y_bf, tag="fwd fp8-vs-bf16")
        s_g = []
        for i, lb in enumerate(labels):
            s_g.append(self._snr(g_fp[i], gt[i], tag=f"{lb} fp8-vs-turbo"))
            self._snr(g_fp[i], g_bf[i], tag=f"{lb} fp8-vs-bf16")

        # bf16 sanity must hold at the real floor; fp8 fwd+grads at the relaxed fp8 floor
        self.assertGreaterEqual(self._snr(y_bf, yt, tag="fwd bf16 sanity(assert)"), _BF16_SNR_DB)
        self.assertGreaterEqual(s_fwd, _FP8_SNR_DB, f"fp8 fwd {s_fwd:.2f} < {_FP8_SNR_DB}")
        for lb, s in zip(labels, s_g):
            self.assertGreaterEqual(s, _FP8_SNR_DB, f"fp8 {lb} {s:.2f} < {_FP8_SNR_DB}")


if __name__ == "__main__":
    run_tests()
