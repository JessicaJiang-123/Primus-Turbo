###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 SwiGLU epilogue for the mega fp8 path (launch-2). Same clamp semantics as the bf16
swiglu_kernel (gate/up clamp to +-10, act = silu(clamp gate) * clamp up, optional per-row
weight), but the output is quantized to fp8 E4M3 + a per-token 1x128 fp32 scale (natural
[M, I//128] layout) so it feeds gemm_fp8_blockwise_tile as GEMM2's A. Scale = amax/448.

Layout: block_threads = I // 8 (one lane owns 8 contiguous cols; a 128-col block = 16 lanes,
always within one 64-lane warp -> amax reduce via shuffle_xor(1,2,4,8), no LDS). Requires
I % 128 == 0 and I//8 <= 1024."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fm
import torch
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import rocdl
from flydsl.expr.arith import ArithValue
from flydsl.expr.buffer_ops import buffer_load, buffer_store, create_buffer_resource
from flydsl.expr.typing import Vector as Vec

ACTIVATION_CLAMP = 10.0
_VEC = 8
_WARP = 64
_POOL_BLOCK_M = 256
_SAT = 448.0  # E4M3 max


def _clampv(x, lo, hi):
    return fx.arith.minimumf(fx.arith.maximumf(x, lo), hi)


@functools.lru_cache(maxsize=32)
def _compile_swiglu_fp8(I: int, with_scale: bool, BM: int = 256, grid_x: int = 1024):
    assert I % 128 == 0 and I % _VEC == 0, f"I={I} must be a multiple of 128"
    two_I = 2 * I
    block_threads = I // _VEC
    assert block_threads <= 1024, f"I//8={block_threads} exceeds max block size"
    Kb = I // 128  # per-token scale count (contraction blocks for GEMM2)

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def swiglu_fp8_kernel(ACC1: fx.Tensor, ACT_FP8: fx.Tensor, ASCALE: fx.Tensor,
                          SCALE: fx.Tensor, NUM_TILE_BLOCKS: fx.Tensor):
        f32v = fx.T.VectorType.get([_VEC], fx.T.f32())
        F32 = fx.Float32
        I32 = fx.Int32
        z = I32(0)
        IRI = fx.Int32.ir_type
        tid = fx.thread_idx.x
        block_index_x, _by, _bz = fx.block_idx
        col = tid * fx.Int32(_VEC)          # one lane owns cols [col, col+8)
        blk128 = tid // fx.Int32(16)        # which 128-col block (16 lanes each)

        acc_rsrc = create_buffer_resource(ACC1, max_size=True)
        act_rsrc = create_buffer_resource(ACT_FP8, max_size=True)
        asc_rsrc = create_buffer_resource(ASCALE, max_size=True)
        scale_rsrc = create_buffer_resource(SCALE, max_size=True) if with_scale else None
        lo = fx.arith.constant_vector(-ACTIVATION_CLAMP, f32v)
        hi = fx.arith.constant_vector(ACTIVATION_CLAMP, f32v)
        one = fx.arith.constant_vector(1.0, f32v)
        neg1 = fx.arith.constant_vector(-1.0, f32v)

        def compute_row(m):
            row_base = m * fx.Int32(two_I)
            gate = buffer_load(acc_rsrc, row_base + col, vec_width=_VEC, dtype=fx.T.bf16())
            up = buffer_load(acc_rsrc, row_base + fx.Int32(I) + col, vec_width=_VEC, dtype=fx.T.bf16())
            g = _clampv(fx.arith.extf(f32v, gate), lo, hi)
            u = _clampv(fx.arith.extf(f32v, up), lo, hi)
            denom = fx.arith.addf(one, fm.exp(fx.arith.mulf(g, neg1)))
            act = fx.arith.mulf(fx.arith.divf(g, denom), u)
            if with_scale:
                sc = buffer_load(scale_rsrc, m, vec_width=1, dtype=fx.T.f32())
                act = fx.arith.mulf(act, _vector.broadcast(f32v, sc))
            act_v = Vec(act)

            # per-128-block amax: local (8 elems) then reduce across the 16 lanes of the block
            amax = fm.absf(act_v).reduce("max")
            for k in (1, 2, 4, 8):
                other = ArithValue(amax.shuffle_xor(fx.Int32(k), 64))
                amax = (amax > other).select(amax, other)
            amax = (amax > F32(1e-8)).select(amax, F32(1e-8))
            scale = amax / F32(_SAT)     # dequant multiplier (amax/448)
            inv = F32(_SAT) / amax       # 448/amax
            qf = act_v * inv

            word0 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[0]), _clamps(qf[1]), z, 0))
            word0 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[2]), _clamps(qf[3]), word0, 1))
            word1 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[4]), _clamps(qf[5]), z, 0))
            word1 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[6]), _clamps(qf[7]), word1, 1))
            base_b = m * fx.Int32(I) + col
            buffer_store(word0, act_rsrc, base_b, offset_is_bytes=True)
            buffer_store(word1, act_rsrc, base_b + fx.Int32(4), offset_is_bytes=True)
            if tid % fx.Int32(16) == fx.Int32(0):
                buffer_store(scale, asc_rsrc, m * fx.Int32(Kb) + blk128)

        m_real = buffer_load(
            create_buffer_resource(NUM_TILE_BLOCKS, max_size=True), 0, vec_width=1, dtype=fx.T.i32()
        ) * fx.Int32(BM)
        m = block_index_x
        while m < m_real:
            compute_row(m)
            m = m + fx.Int32(grid_x)

    @flyc.jit
    def launch(ACC1, ACT_FP8, ASCALE, SCALE, NUM_TILE_BLOCKS, stream: fx.Stream):
        swiglu_fp8_kernel(ACC1, ACT_FP8, ASCALE, SCALE, NUM_TILE_BLOCKS).launch(
            grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


def _clamps(v):
    return fm.clampf(v, fx.Float32(-_SAT), fx.Float32(_SAT))


def swiglu_fp8_flydsl_kernel(x, num_tile_blocks, scale=None):
    """x=l1_out[M,2I] bf16 (gate||up). Returns (act_fp8[M,I] E4M3, act_scale[M,I//128] fp32).
    Same clamp as bf16 swiglu; output quantized 1x128 per-token for GEMM2."""
    M, two_I = x.shape
    assert two_I % 2 == 0
    I = two_I // 2
    Kb = I // 128
    act = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=x.device)
    asc = torch.empty((M, Kb), dtype=torch.float32, device=x.device)
    with_scale = scale is not None
    scale_d = scale if with_scale else x
    launch = _compile_swiglu_fp8(I, with_scale)
    launch(x.contiguous(), act.view(torch.int8), asc, scale_d, num_tile_blocks,
           torch.cuda.current_stream())
    return act, asc
