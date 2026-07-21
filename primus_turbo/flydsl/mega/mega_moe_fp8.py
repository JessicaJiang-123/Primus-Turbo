###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 128-blockwise mega MoE forward orchestration (launch-(g)): wires the 3 fp8 launches
(dispatch+GEMM1-fp8 / swiglu-fp8 / GEMM2-fp8+combine-bf16) + weight prequant. Standalone entry
(NV-safe: nothing here runs unless called); the bf16 mega path is untouched. Scale scheme =
DeepSeek fp32 per-128 (A: 1x128 per-token, W: 128x128 block). world=1 self-a2a end-to-end is the
known fused L1-staleness artifact (shared with bf16); per-stage validation is single-card."""

import torch

from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_kernel import (
    dispatch_grouped_gemm_fp8_flydsl_kernel,
)
from primus_turbo.flydsl.mega.grouped_gemm_combine_fp8_kernel import (
    grouped_gemm_combine_fp8_flydsl_kernel,
)
from primus_turbo.flydsl.mega.swiglu_fp8_kernel import swiglu_fp8_flydsl_kernel

FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0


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
    """w[G,N,K] bf16 -> (fp8[G,N,K], scale[G,N//128,K//128] fp32) per-expert 128x128 block."""
    G, N, K = w.shape
    wf = torch.empty(G, N, K, dtype=FP8, device=w.device)
    Nb, Kb = N // 128, K // 128
    ws = torch.empty(G, Nb, Kb, dtype=torch.float32, device=w.device)
    for g in range(G):
        wf[g], ws[g] = quant_128x128_block(w[g])
    return wf, ws


def mega_moe_forward_fp8(x, w1, w2, group, topk_idx, topk_weights):
    """Full fp8 3-launch mega MoE forward. x[T,H] bf16, w1[G,2I,H] bf16, w2[G,H,I] bf16.
    Returns y[T,H] bf16. Weights are prequantized fp8 + [G,Nb,Kb] block scale on the fly."""
    topk_idx = topk_idx.to(torch.int64)
    # prequant activations + both weight matrices (fp8 + fp32 block/token scale)
    qx, sx = quant_1x128_rowblock(x)
    w1f, w1s = _prequant_experts(w1)
    w2f, w2s = _prequant_experts(w2)

    # launch-1: dispatch a2a + GEMM1 (fp8)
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
    return y
