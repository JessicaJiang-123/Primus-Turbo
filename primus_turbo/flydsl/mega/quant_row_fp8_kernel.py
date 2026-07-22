###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""ROW-wise 1x128 fp8 quant device pass = the nn-dispatch "GEMM-boundary" quantizer.

Backward dispatch is asymmetric: tokens cross XGMI as bf16 (dispatch_bf16_tile, lossless),
then get quantized to fp8 at the GEMM boundary. For L2-dgrad (nn) the dispatched operand dy
is quantized ROW-wise 1x128 (per token, blocked over the contraction H) -- exactly the
forward's quant_1x128_rowblock. This is the same per-16-lane-group 128-block amax
(shuffle_xor) as swiglu_backward_fp8's quantize(), just over a plain [M,K] tensor.

Input bf16 [M,K] (the bf16 pool rows). Output fp8 [M,K] (int8 view) + scale [M, K//128] f32
(natural per-token layout the fp8 tile reads via ScaleAf32Row). Requires K % 128 == 0."""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch
from flydsl.expr import rocdl
from flydsl.expr.arith import ArithValue
from flydsl.expr.buffer_ops import buffer_load, buffer_store, create_buffer_resource
from flydsl.expr.typing import Vector as Vec

_SAT = 448.0
_VEC = 8
_WARP = 64


def _clamps(v):
    return fmath.clampf(v, fx.Float32(-_SAT), fx.Float32(_SAT))


@functools.lru_cache(maxsize=32)
def _compile_row_quant(K, block_threads=256):
    cols_per_block = block_threads * _VEC
    assert K % 128 == 0, f"K={K} must be a multiple of 128"
    assert cols_per_block % 128 == 0
    blocks_per_tile = cols_per_block // 128
    n_col_tiles = (K + cols_per_block - 1) // cols_per_block
    assert K % cols_per_block == 0, f"K={K} must be a multiple of {cols_per_block}"
    Kb = K // 128
    F32 = fx.Float32
    I32 = fx.Int32

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def row_quant_kernel(
        X: fx.Tensor,       # bf16 [M, K]
        Q: fx.Tensor,       # fp8 [M, K] (int8 view)
        SCALE: fx.Tensor,   # [M, K//128] f32
    ):
        IRI = I32.ir_type
        f32v = fx.T.VectorType.get([_VEC], fx.T.f32())
        tid = fx.thread_idx.x
        m, ct, _ = fx.block_idx  # m = token row, ct = col-tile
        x_rsrc = create_buffer_resource(X, max_size=True)
        q_rsrc = create_buffer_resource(Q, max_size=True)
        s_rsrc = create_buffer_resource(SCALE, max_size=True)
        z = I32(0)

        col = ct * I32(cols_per_block) + tid * I32(_VEC)
        row_base = m * I32(K)
        v = fx.arith.extf(f32v, buffer_load(x_rsrc, row_base + col, vec_width=_VEC, dtype=fx.T.bf16()))
        vv = Vec(v)
        amax = fmath.absf(vv).reduce("max")
        for k in (1, 2, 4, 8):  # 16-lane group == one 128-col block
            other = ArithValue(amax.shuffle_xor(I32(k), 64))
            amax = (amax > other).select(amax, other)
        amax = (amax > F32(1e-8)).select(amax, F32(1e-8))
        scale = amax / F32(_SAT)
        inv = F32(_SAT) / amax
        qf = vv * inv  # Vec * scalar -> Vec (broadcast)
        w0 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[0]), _clamps(qf[1]), z, 0))
        w0 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[2]), _clamps(qf[3]), w0, 1))
        w1 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[4]), _clamps(qf[5]), z, 0))
        w1 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[6]), _clamps(qf[7]), w1, 1))
        buffer_store(w0, q_rsrc, row_base + col, offset_is_bytes=True)
        buffer_store(w1, q_rsrc, row_base + col + I32(4), offset_is_bytes=True)
        # one scale per 128-block; all 16 lanes of a group share it (redundant same-value store)
        blk = ct * I32(blocks_per_tile) + tid // I32(16)
        buffer_store(scale, s_rsrc, m * I32(Kb) + blk)

    @flyc.jit
    def launch(X, Q, SCALE, M, stream: fx.Stream):
        row_quant_kernel(X, Q, SCALE).launch(
            grid=(M, n_col_tiles, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


def _pick_block_threads(K):
    for bt in (256, 128, 64):
        if K % (bt * _VEC) == 0:
            return bt
    raise AssertionError(f"K={K} not divisible by any supported block_threads*{_VEC}")


def quant_row_fp8_flydsl_kernel(x_bf16):
    """x_bf16 [M,K] bf16 -> (q_fp8 [M,K] E4M3 row-wise 1x128, scale [M,K//128] f32 natural)."""
    M, K = x_bf16.shape
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    scale = torch.empty((M, K // 128), dtype=torch.float32, device=x_bf16.device)
    launch = _compile_row_quant(K, _pick_block_threads(K))
    launch(x_bf16.contiguous(), q.view(torch.int8), scale, M, torch.cuda.current_stream())
    return q, scale
