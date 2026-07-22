###############################################################################
# fp8 forward-only accuracy test, COPIED from tests/pytorch/ops/test_mega_moe_fused.py.
# Only the forward runner is swapped to mega_moe_forward_fp8 (persistent-symm reuse + 4-iter
# warmup, exactly like the bf16 test). References: turbo DeepEP MoE (variant2) + bf16 mega
# (variant1). Backward is SKIPPED (fp8 bwd unimplemented -> TODO). Structure/warmup/config
# kept identical to the proven bf16 test so the harness itself is trusted.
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

_SNR_THRESHOLD_DB = 20.0  # fp8 vs bf16-mega/turbo: quant floor ~28dB, allow margin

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
class MegaMoEFusedFP8ForwardTest(MultiProcContinuousTest):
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

    @skip_unless_gfx950
    @skip_if_lt_x_gpu(2)
    @parametrize("hidden, inter, num_experts, num_topk, num_tokens", [(7168, 2048, 256, 8, 8192)])
    def test_forward_fp8(self, hidden, inter, num_experts, num_topk, num_tokens):
        self._setup_device()
        group = dist.group.WORLD
        x, l1, l2, ti, tw = generate_inputs(
            self.rank, self.world_size, num_tokens=num_tokens, hidden=hidden, inter=inter,
            num_experts=num_experts, num_topk=num_topk, device=self.device,
        )
        # turbo DeepEP reference (variant2)
        y_ref = baseline_reference(group, x, ti, tw, l1, l2, num_experts=num_experts, num_topk=num_topk)
        # bf16 mega (variant1) -- 4-iter warmup on its persistent symm
        for _ in range(4):
            y_bf = mega_moe_fused(group, x, ti, tw, l1, l2)
        y_bf = y_bf.detach().clone()
        torch.cuda.synchronize()
        # fp8 mega -- 4-iter warmup; reuses the persistent fp8 symm across calls (epoch advances)
        for _ in range(4):
            y_fp = mega_moe_forward_fp8(x, l1, l2, group, ti, tw)
        torch.cuda.synchronize()
        group.barrier()
        s_turbo = self._snr(y_fp, y_ref, tag="fwd fp8-vs-turbo(v2)")
        s_bf = self._snr(y_fp, y_bf, tag="fwd fp8-vs-bf16(v1)")
        # sanity: is bf16 itself warmed/correct vs turbo?
        self._snr(y_bf, y_ref, tag="fwd bf16-vs-turbo(sanity)")
        # forward-only: assert the fp8 forward; bwd (dx/dl1/dl2/dtw) SKIPPED -- fp8 bwd is TODO
        self.assertGreaterEqual(s_turbo, _SNR_THRESHOLD_DB, f"fp8-vs-turbo {s_turbo:.2f} < {_SNR_THRESHOLD_DB}")


if __name__ == "__main__":
    run_tests()
