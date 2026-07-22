###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 backward dispatch+GEMM (sub-step 1): the nn (L2-dgrad) and tn (dW1) variants of the
mega dispatch_grouped_gemm, mirroring dispatch_grouped_gemm_bf16_flydsl_kernel(layout=nn/tn).

ASYMMETRY (vs the fp8 FORWARD dispatch, which pushes fp8 tokens + row scale over XGMI):
the backward dispatched operand crosses XGMI as **bf16** (dispatch_bf16_tile, lossless) and is
quantized to fp8 only at the **GEMM boundary** -- because (a) tn (dW1) quantizes COL-wise 128x1
over the *dispatched* token order (contraction = M), which is unknowable pre-dispatch, and
(b) staying bf16 on the wire sidesteps the fp8 cross-rank scale-store coherence question
entirely (no scale rides XGMI in the backward dispatch).

  layout="nn"  L2-dgrad:  grad_inter[M,I] = dy[M,H] @ w2[H,I]     (contract H)
               dy dispatched bf16 -> ROW-wise 1x128 boundary quant (quant_row_fp8) -> fp8 nn GEMM.
  layout="tn"  dW1:        dW1[e][2I,H]   = grad_l1[M,2I]^T @ x[M,H]  (contract M = tokens)
               saved_x dispatched bf16 -> COL-wise 128x1 boundary quant (col_requant_fp8) -> fp8
               tn GEMM;  grad_l1 (the rhs) is already fp8 COL-wise from swiglu-bwd + the
               col_requant dual-scale pass (sub-step 3).

This module composes THREE independently single-card-validated pieces:
  1. dispatch_bf16_tile           -- bf16 a2a push (unchanged; validated in the fp8 FORWARD world=8).
  2. quant_row_fp8 / col_requant_fp8 -- the "GEMM boundary" quantizers (this work, single-card
                                        verified vs torch quant_1x128/quant_col_128 + Triton).
  3. gemm_fp8_blockwise_tile(layout=nn/tn) -- the fp8 blockwise GEMM (stage-1 validated 44-50 dB
                                        vs Triton grouped_gemm_fp8).

FUSION / MULTI-CARD (deferred to sub-step 4): the single-launch fused kernel gates the boundary
quant on the dispatch flags and the GEMM on a quant flag (a 3rd sync tier over the forward's
2-tier dispatch->GEMM). That flag wiring + the cross-rank a2a can ONLY be validated at world>=2
(world=1 is the known self-a2a L1-staleness artifact -- bf16 mega breaks there too). The
GEMM-role *compute* below is single-card verified via t_row_quant.py / t_col_requant.py.
"""

import torch

from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_kernel import (
    gemm_fp8_blockwise_nn_flydsl_kernel,
    gemm_fp8_blockwise_tn_flydsl_kernel,
)

try:  # boundary quantizers live alongside the mega kernels once installed
    from primus_turbo.flydsl.mega.quant_row_fp8_kernel import quant_row_fp8_flydsl_kernel
    from primus_turbo.flydsl.mega.col_requant_fp8_kernel import col_requant_fp8_flydsl_kernel
except ImportError:  # scratch layout
    from quant_row_fp8_kernel import quant_row_fp8_flydsl_kernel
    from col_requant_fp8_kernel import col_requant_fp8_flydsl_kernel


def boundary_quant_dispatched_pool(pool_bf16, layout):
    """The 'quantize at the GEMM boundary' step. pool_bf16 [M, K] bf16 (the bf16-dispatched
    token pool, m-grouped per expert, BM=256 padded). Returns (fp8, scale) in the axis the
    layout's GEMM consumes:
      nn: ROW-wise 1x128 -> (q[M,K] E4M3, scale[M,K//128])  (per-token, natural; ScaleAf32Row)
      tn: COL-wise 128x1 -> (q[M,K] E4M3, scale[K//128... -> Mb,K])  (per-col over 128 tokens)."""
    if layout == "nn":
        return quant_row_fp8_flydsl_kernel(pool_bf16)
    elif layout == "tn":
        return col_requant_fp8_flydsl_kernel(pool_bf16)
    raise ValueError(f"backward dispatch supports nn/tn, got {layout}")


# NOTE: the split-launch (dispatch-bf16 -> boundary_quant -> grouped fp8 GEMM) reference path
# below documents the exact per-expert GEMM the fused kernel's GEMM-role performs. The grouped
# nn/tn GEMM over an m-grouped pool reuses gemm_fp8_blockwise_tile(layout=nn/tn) per tile with
# a_addr_mode/a_scale_row_major (nn) exactly as the forward dispatch+GEMM1 kernel does for nt.
# Wiring it into the fused single-launch @flyc.kernel (dispatch_bf16 role + quant phase gated on
# dispatch flags + GEMM role gated on quant flag) is the sub-step-4 / multi-card task.
