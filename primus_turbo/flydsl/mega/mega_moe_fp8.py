###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 128-blockwise mega MoE forward+backward orchestration.

Forward (launch-(g)): wires the 3 fp8 launches (dispatch+GEMM1-fp8 / swiglu-fp8 /
GEMM2-fp8+combine-bf16) + weight prequant. Backward mirrors the bf16
``mega_moe_backward_impl.execute`` 5-step chain over the SAME persistent symm/handle:
L2-dgrad(nn fused) -> swiglu-bwd -> dW2(tn fused) -> L1-dgrad(nn fused + combine-nn) ->
dW1(tn fused). ``MegaMoEForwardFP8Function`` joins it to autograd, mapping grads back to
(x, topk_idx, topk_weights, w1, w2, group) exactly like the bf16 ``MegaMoEFusedFunction``.

Scale scheme = DeepSeek fp32 per-128 (A: 1x128 per-token, W: 128x128 block). Standalone entry
(NV-safe: nothing here runs unless called); the bf16 mega path is untouched. world=1 self-a2a is
the known fused L1-staleness artifact (shared with bf16); fused bwd is only meaningful world>=2."""

from typing import Optional, Tuple

import torch

from primus_turbo.flydsl.mega.col_requant_fp8_kernel import col_requant_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_bwd_nn_kernel import (
    dispatch_grouped_gemm_fp8_bwd_nn_flydsl_kernel,
)
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_bwd_tn_kernel import (
    dispatch_grouped_gemm_fp8_bwd_tn_flydsl_kernel,
)
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_kernel import (
    dispatch_grouped_gemm_fp8_flydsl_kernel,
)
from primus_turbo.flydsl.mega.grouped_gemm_combine_fp8_kernel import (
    grouped_gemm_combine_fp8_flydsl_kernel,
)
from primus_turbo.flydsl.mega.swiglu_bwd_fp8_kernel import swiglu_backward_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.swiglu_fp8_kernel import swiglu_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.symm_buffer import get_symm_buffer_for_mega_moe

FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
_BM = 256  # pool block rows (256-aligned per-expert tiles)


def quant_1x128_rowblock(x):
    """x[M,K] -> (fp8[M,K], scale[M,K//128] fp32). Per-token 1x128 dequant multiplier = amax/448."""
    M, K = x.shape
    xb = x.reshape(M, K // 128, 128).float()
    scale = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / _FP8_MAX
    q = (xb / scale).clamp(-_FP8_MAX, _FP8_MAX).to(FP8)
    return q.reshape(M, K).contiguous(), scale.squeeze(-1).contiguous()


def quant_128x128_block(w):
    """w[N,K] -> (fp8[N,K], scale[N//128,K//128] fp32). 128x128 block dequant multiplier."""
    N, K = w.shape
    wb = w.reshape(N // 128, 128, K // 128, 128).float()
    scale = wb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / _FP8_MAX
    q = (wb / scale).clamp(-_FP8_MAX, _FP8_MAX).to(FP8)
    return q.reshape(N, K).contiguous(), scale.reshape(N // 128, K // 128).contiguous()


def _prequant_experts(w):
    """w[G,N,K] bf16 -> (fp8[G,N,K], scale[G,N//128,K//128] fp32) per-expert 128x128 block.
    Scale layout [G,Nb,Kb] feeds the *nt* GEMM (forward B_T per expert)."""
    G, N, K = w.shape
    wf = torch.empty(G, N, K, dtype=FP8, device=w.device)
    Nb, Kb = N // 128, K // 128
    ws = torch.empty(G, Nb, Kb, dtype=torch.float32, device=w.device)
    for g in range(G):
        wf[g], ws[g] = quant_128x128_block(w[g])
    return wf, ws


def _prequant_experts_nn_dgrad(w):
    """w[G,K,N] bf16 -> (fp8[G,K,N], scale[G,N//128,K//128]=[G,Nb,Kb] fp32) for the *nn* dgrad GEMM
    (B[K,N] per expert). quant is 128x128 over the [K,N] block; the nn tile wants the scale
    transposed to [Nb,Kb], matching t_bwd_nn_fused/_combine_nn."""
    G, K, N = w.shape
    wf = torch.empty(G, K, N, dtype=FP8, device=w.device)
    ws = torch.empty(G, N // 128, K // 128, dtype=torch.float32, device=w.device)
    for g in range(G):
        q, s = quant_128x128_block(w[g])  # q[K,N], s[Kb,Nb]
        wf[g] = q
        ws[g] = s.t().contiguous()  # [Nb,Kb]
    return wf, ws


def _group_offs(handle, G, device):
    """256-aligned per-expert cumulative pool-row offsets [G+1] i32 from the tile->expert layout
    (handle[5] = tile_to_expert, handle[8] = num_tile_blocks). Feeds the tn wgrad kernels."""
    nblk = int(handle[8].item())
    te = handle[5][:nblk].tolist()
    counts = [0] * G
    for e in te:
        counts[e] += 1
    offs = [0]
    for gg in range(G):
        offs.append(offs[-1] + counts[gg] * _BM)
    return torch.tensor(offs, dtype=torch.int32, device=device)


def _mega_moe_forward_fp8_core(x, w1, w2, group, topk_idx, topk_weights):
    """Raw 3-launch fp8 forward. Returns (y[T,H] bf16, l1_out[npt,2I] bf16,
    dispatch_weights[npt] f32 = per-dispatched-token routing weight, handle)."""
    topk_idx = topk_idx.to(torch.int64)
    qx, sx = quant_1x128_rowblock(x)
    w1f, w1s = _prequant_experts(w1)
    w2f, w2s = _prequant_experts(w2)

    # Clean the dispatch pool's unfilled tile rows before dispatch. The pool is bf16-sized but the fp8
    # forward writes fp8 into it, so its unfilled rows hold dtype-mismatched garbage (~1e38). GEMM1 reads
    # them into l1's non-token rows; those never reach y (forward is fine) BUT they poison the backward's
    # per-128-block col-quant / 256-padded tn wgrad. The bf16 path avoids this via unpadded variable_k.
    symm = get_symm_buffer_for_mega_moe(
        group, num_experts=w1.shape[0] * group.size(), num_max_tokens_per_rank=x.shape[0],
        num_topk=topk_idx.shape[-1], hidden=x.shape[1], intermediate_hidden=w1.shape[1] // 2,
        has_scale=True,
    )
    symm.dispatch_token_pool.zero_()

    # launch-1: dispatch a2a + GEMM1 (fp8); l1[npt,2I]; symm holds per-token routing weight
    l1, symm, handle = dispatch_grouped_gemm_fp8_flydsl_kernel(
        qx, sx, w1f, w1s, group, topk_idx, topk_weights
    )
    # launch-2: swiglu (fp8 out + 1x128 scale); routing weight applied later at combine
    act_fp8, act_scale = swiglu_fp8_flydsl_kernel(l1, num_tile_blocks=handle[8])
    # launch-3: GEMM2 (fp8) + combine (bf16 a2a) + topk reduce (applies topk_weights)
    y, _ = grouped_gemm_combine_fp8_flydsl_kernel(
        act_fp8, act_scale, w2f, w2s, handle,
        topk_indices=topk_idx.contiguous().view(-1),
        topk_weights=topk_weights.to(torch.float32).contiguous().view(-1),
    )
    return y, l1, symm.weight_recv_buf, handle


def mega_moe_backward_fp8(
    grad_y, saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, handle, group, num_tokens, num_topk
):
    """Fused fp8 MoE backward, mirror of ``mega_moe_backward_impl.execute`` (conjugate of forward via
    Dispatch<->Combine duality). Returns (dx[T,H], grad_topk_weights[T,topk], dW1[G,2I,H], dW2[G,H,I]).

    Chain: L2-dgrad(nn) -> swiglu^T (re-inject routing weight) -> dW2(tn) -> L1-dgrad combine(nn) ->
    dW1(tn). All over the active persistent symm + this forward's handle."""
    G, two_I, H = w1.shape
    I = two_I // 2
    device = grad_y.device
    dy = grad_y.contiguous().to(torch.bfloat16)
    topk_idx = topk_idx.to(torch.int64)

    # prequant weights fp8 for the two dgrad (nn) GEMMs
    w2f, w2s = _prequant_experts_nn_dgrad(w2)  # w2[G,H,I]=[G,K,N]  -> scale[G,Ib,Hb]
    w1f, w1s = _prequant_experts_nn_dgrad(w1)  # w1[G,2I,H]=[G,K,N] -> scale[G,Hb,2Ib]

    # clean the pool's unfilled tile rows before the backward re-dispatches over it (see forward core);
    # the backward re-dispatches dy/saved_x into the same pool, so wiping it here is safe.
    get_symm_buffer_for_mega_moe().dispatch_token_pool.zero_()

    # step 1: L2 dgrad -- cross-rank dispatch PUSH(dy, bf16) + grouped GEMM (nn) -> grad_swiglu[npt,I]
    grad_swiglu, _, _ = dispatch_grouped_gemm_fp8_bwd_nn_flydsl_kernel(dy, w2f, w2s, group, handle)

    # step 2: SwiGLU^T (re-inject routing weight via scale) -> grad_l1 (fp8 row-wise + bf16 dual),
    # grad_gate (dtw carry), act_weighted (dW2 operand)
    gl_fp8, gl_scale, grad_gate, act_w, gl_bf16 = swiglu_backward_fp8_flydsl_kernel(
        grad_swiglu, l1_out, num_tile_blocks=handle[8], scale=dispatch_weights,
        return_gate=True, return_act_w=True, return_grad_l1_bf16=True,
    )

    group_offs = _group_offs(handle, G, device)

    # step 3: dW2 = dispatch_l2_grad^T @ act_weighted (tn variable-K wgrad). Re-dispatch dy (idempotent,
    # reproduces dispatch_l2_grad); B = act_weighted col-quant. out[G*H,I] -> [G,H,I] == w2 layout.
    aw_fp8, aw_scale = col_requant_fp8_flydsl_kernel(act_w)  # [npt,I] col-wise 128x1
    dW2 = dispatch_grouped_gemm_fp8_bwd_tn_flydsl_kernel(dy, aw_fp8, aw_scale, group_offs, handle)[0]
    dW2 = dW2.view(G, H, I)

    # step 4: L1 dgrad (grad_l1 @ w1, nn) + combine PUSH + dx reduce + grad_gate scatter.
    # topk_weights=None: routing weight already folded into grad_l1 by swiglu^T.
    dx, d_topk_w = grouped_gemm_combine_fp8_flydsl_kernel(
        gl_fp8, gl_scale, w1f, w1s, handle,
        topk_indices=topk_idx.contiguous().view(-1), topk_weights=None,
        grad_gate=grad_gate, layout="nn",
    )

    # step 5: dW1 = pool(x)^T @ grad_l1 (tn variable-K wgrad; re-dispatch saved_x). B = grad_l1 col-quant.
    # out[G*H,2I] -> transpose -> [G,2I,H] == w1 layout.
    gl1c_fp8, gl1c_scale = col_requant_fp8_flydsl_kernel(gl_bf16)  # [npt,2I] col-wise 128x1
    dW1 = dispatch_grouped_gemm_fp8_bwd_tn_flydsl_kernel(
        saved_x.contiguous().to(torch.bfloat16), gl1c_fp8, gl1c_scale, group_offs, handle
    )[0]
    dW1 = dW1.view(G, H, two_I).transpose(1, 2).contiguous()  # [G,2I,H]

    grad_topk_weights = d_topk_w.view(num_tokens, num_topk)
    return dx, grad_topk_weights, dW1.to(w1.dtype), dW2.to(w2.dtype)


class MegaMoEForwardFP8Function(torch.autograd.Function):
    """Joins the fp8 3-launch forward to autograd; backward = ``mega_moe_backward_fp8``. Mirrors the
    bf16 ``MegaMoEFusedFunction`` argument/gradient mapping."""

    @staticmethod
    def forward(ctx, x, topk_idx, topk_weights, w1, w2, group):
        assert x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16, (
            f"x must be 2D bf16 CUDA, got {tuple(x.shape)}/{x.dtype}"
        )
        num_tokens = x.shape[0]
        num_topk = topk_idx.shape[-1]
        topk_idx = topk_idx.to(torch.int64)
        ctx.set_materialize_grads(False)

        y, l1_out, dispatch_weights, handle = _mega_moe_forward_fp8_core(
            x, w1, w2, group, topk_idx, topk_weights
        )

        if any(ctx.needs_input_grad):
            # weight_recv_buf is a symm view -> clone before a later launch overwrites it
            dispatch_weights = dispatch_weights.clone()
            ctx.group = group
            ctx.num_tokens = num_tokens
            ctx.num_topk = num_topk
            ctx.save_for_backward(x, l1_out, dispatch_weights, w1, w2, topk_idx, *handle)
        return y

    @staticmethod
    @torch.no_grad()
    def backward(ctx, grad_y: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        if grad_y is None:
            return (None,) * 6
        saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, *handle = ctx.saved_tensors
        handle = tuple(handle)
        dx, grad_topk_weights, dW1, dW2 = mega_moe_backward_fp8(
            grad_y, saved_x, l1_out, dispatch_weights, w1, w2, topk_idx, handle,
            ctx.group, ctx.num_tokens, ctx.num_topk,
        )
        # grads for (x, topk_idx, topk_weights, w1, w2, group)
        return (dx, None, grad_topk_weights, dW1, dW2, None)


def mega_moe_forward_fp8(x, w1, w2, group, topk_idx, topk_weights):
    """Full fp8 3-launch mega MoE forward, autograd-joined. x[T,H] bf16, w1[G,2I,H] bf16,
    w2[G,H,I] bf16. Returns y[T,H] bf16 that carries grads for x/w1/w2/topk_weights."""
    return MegaMoEForwardFP8Function.apply(x, topk_idx, topk_weights, w1, w2, group)
