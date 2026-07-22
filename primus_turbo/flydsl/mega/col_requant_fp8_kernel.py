###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""grad_l1 dual-scale (sub-step 3): a small COL-WISE 128x1 re-quant pass.

swiglu_backward_fp8 emits grad_l1 fp8 + per-token ROW-wise 1x128 scale (feeds L1-dgrad nn,
step4). dW1 (tn wgrad, step5) needs the SAME grad_l1 quantized COL-WISE 128x1: per output
column (the 2I / hidden dim), blocked over 128 contraction tokens -- exactly Triton
grouped_gemm_fp8's a_fp8_col recipe (quant_col_128 in fp8_mega_golden).

Input here is bf16 grad_l1 [M, F] (F = 2I): the DEQUANTIZED grad_l1 (what the real chain
carries after the row-wise fp8 round-trip). Output is fp8 [M, F] (col-wise quantized, same
[M,F] row-major storage the tn tile reads as A[K=M, out=F]) + scale [Mb, F] fp32
(Mb = M//128). Correctness-first: one warp-tile owns _VEC contiguous columns for all 128
tokens of a block, does a serial 128-token amax then a serial quant+pack store (2-pass).
Rows are assumed padded to a 128 multiple (the mega pool is BM=256 padded)."""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch
from flydsl.expr import rocdl
from flydsl.expr.buffer_ops import buffer_load, buffer_store, create_buffer_resource
from flydsl.expr.typing import Vector as Vec

_SAT = 448.0
_VEC = 4


def _clamps(v):
    return fmath.clampf(v, fx.Float32(-_SAT), fx.Float32(_SAT))


def _pick_block_threads(F):
    assert F % _VEC == 0, f"F={F} must be a multiple of {_VEC}"
    for bt in (256, 128, 64):
        if F % (bt * _VEC) == 0:
            return bt
    raise AssertionError(f"F={F} not divisible by any supported block_threads*{_VEC}")


@functools.lru_cache(maxsize=32)
def _compile_col_requant(F, block_threads=256):
    cols_per_block = block_threads * _VEC
    assert F % cols_per_block == 0, f"F={F} must be a multiple of block_threads*_VEC={cols_per_block}"
    n_col_tiles = F // cols_per_block
    F32 = fx.Float32
    I32 = fx.Int32

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def col_requant_kernel(
        X: fx.Tensor,       # grad_l1 bf16 [M, F] (dequantized)
        Q: fx.Tensor,       # grad_l1 col-wise fp8 [M, F] (int8 view)
        SCALE: fx.Tensor,   # col-wise scale [Mb, F] f32
    ):
        IRI = I32.ir_type
        f32v = fx.T.VectorType.get([_VEC], fx.T.f32())
        tid = fx.thread_idx.x
        bx, by, _ = fx.block_idx  # bx = col-tile, by = mb (128-token block)
        x_rsrc = create_buffer_resource(X, max_size=True)
        q_rsrc = create_buffer_resource(Q, max_size=True)
        s_rsrc = create_buffer_resource(SCALE, max_size=True)
        f0 = bx * I32(cols_per_block) + tid * I32(_VEC)
        row0 = by * I32(128)

        # pass 1: per-column amax over the 128 tokens of this block (serial reduce down rows)
        amax = fx.arith.constant_vector(1e-8, f32v)
        for t in range(128):
            row = row0 + I32(t)
            v = fx.arith.extf(f32v, buffer_load(x_rsrc, row * I32(F) + f0, vec_width=_VEC, dtype=fx.T.bf16()))
            amax = fx.arith.maximumf(amax, fmath.absf(v))
        scale = fx.arith.divf(amax, fx.arith.constant_vector(_SAT, f32v))
        inv = fx.arith.divf(fx.arith.constant_vector(_SAT, f32v), amax)
        sv = Vec(scale)
        # store the 4 per-column scales into SCALE[mb, f0:f0+4]
        s_idx = by * I32(F) + f0
        buffer_store(sv[0], s_rsrc, s_idx)
        buffer_store(sv[1], s_rsrc, s_idx + I32(1))
        buffer_store(sv[2], s_rsrc, s_idx + I32(2))
        buffer_store(sv[3], s_rsrc, s_idx + I32(3))

        # pass 2: quantize each token's 4 columns and pack into one i32 (4 fp8 bytes)
        z = I32(0)
        for t in range(128):
            row = row0 + I32(t)
            v = fx.arith.extf(f32v, buffer_load(x_rsrc, row * I32(F) + f0, vec_width=_VEC, dtype=fx.T.bf16()))
            qf = Vec(fx.arith.mulf(v, inv))
            w = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[0]), _clamps(qf[1]), z, 0))
            w = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[2]), _clamps(qf[3]), w, 1))
            buffer_store(w, q_rsrc, row * I32(F) + f0, offset_is_bytes=True)

    @flyc.jit
    def launch(X, Q, SCALE, Mb: fx.Int32, stream: fx.Stream):
        col_requant_kernel(X, Q, SCALE).launch(
            grid=(n_col_tiles, Mb, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


def col_requant_fp8_flydsl_kernel(x_bf16):
    """x_bf16 [M, F] bf16 (dequantized grad_l1). Returns (q_fp8 [M,F] E4M3 col-wise,
    scale [Mb,F] f32). M must be a multiple of 128 (pad the pool to 128; mega pool is 256-padded)."""
    M, F = x_bf16.shape
    assert M % 128 == 0, f"M={M} must be a multiple of 128 (pad the pool)"
    Mb = M // 128
    q = torch.empty((M, F), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    scale = torch.empty((Mb, F), dtype=torch.float32, device=x_bf16.device)
    launch = _compile_col_requant(F, _pick_block_threads(F))
    launch(x_bf16.contiguous(), q.view(torch.int8), scale, Mb, torch.cuda.current_stream())
    return q, scale
