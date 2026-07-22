###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 SwiGLU backward for the mega fp8 path. Exact copy of the bf16 _make_swiglu_bwd
math (clamp +-10, grad_gate cross-warp LDS reduce, act_weighted recompute) EXCEPT the
grad_l1 output (DACC1) is quantized to fp8 E4M3 + a per-token 1x128 fp32 scale (natural
[M, 2I//128] layout), the carry that feeds L1-dgrad(nn) and dW1(tn). Scale = amax/448.

grad_l1[:, :I]=dgate and grad_l1[:, I:]=dup are quantized as separate 128-col blocks; a
128-block = 16 consecutive lanes (amax via shuffle_xor within the 16-lane group). Requires
I % 128 == 0."""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import rocdl
from flydsl.expr.arith import ArithValue
from flydsl.expr.buffer_ops import (
    _unwrap_value,
    buffer_load,
    buffer_store,
    create_buffer_resource,
)
from flydsl.expr.primitive import get_dyn_shared
from flydsl.expr.primitive import ptrtoint as _fly_ptrtoint
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.mega.prims import ld, st

ACTIVATION_CLAMP = 10.0
_VEC = 8
_WARP = 64
_POOL_BLOCK_M = 256
_SAT = 448.0  # E4M3 max


def _clampv(x, lo, hi):
    return fx.arith.minimumf(fx.arith.maximumf(x, lo), hi)


def _clamps(v):
    return fmath.clampf(v, fx.Float32(-_SAT), fx.Float32(_SAT))


def _make_swiglu_bwd_fp8(I, BM, grid_x, block_threads, with_gate, with_act_w, with_bf16=False):
    two_I = 2 * I
    Kb2 = two_I // 128  # grad_l1 per-token scale count
    assert I % 128 == 0, f"I={I} must be a multiple of 128 for fp8 1x128 quant"
    if with_gate:
        assert block_threads % _WARP == 0, f"block_threads must be a multiple of {_WARP}"
    cols_per_block = _VEC * block_threads
    assert cols_per_block % 128 == 0
    blocks_per_tile = cols_per_block // 128
    assert I % _VEC == 0
    n_col_tiles = (I + cols_per_block - 1) // cols_per_block
    partial_tail = I % cols_per_block != 0
    n_warps = block_threads // _WARP

    F32 = fx.Float32
    I32 = fx.Int32

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def swiglu_bwd_fp8_kernel(
        DACT: fx.Tensor,       # grad_swiglu [N, I] bf16
        ACC1: fx.Tensor,       # l1_out [N, 2I] bf16 (gate||up)
        DACC1: fx.Tensor,      # grad_l1 [N, 2I] fp8 (int8 view)
        ASCALE: fx.Tensor,     # grad_l1 scale [N, 2I//128] f32
        SCALE: fx.Tensor,      # probs [N] f32
        NUM_TILE_BLOCKS: fx.Tensor,
        GRAD_GATE: fx.Tensor,  # grad_probs [N] f32
        ACT_W: fx.Tensor,      # act_weighted [N, I] bf16
        DACC1_BF16: fx.Tensor, # grad_l1 [N, 2I] bf16 (optional, dual carry for col_requant tn dW1)
    ):
        IRI = fx.Int32.ir_type
        f32v = fx.T.VectorType.get([_VEC], fx.T.f32())
        bf16v = fx.T.VectorType.get([_VEC], fx.T.bf16())
        thread_index = fx.thread_idx.x
        block_index_x, block_index_y, _ = fx.block_idx
        lds_base = _unwrap_value(_fly_ptrtoint(get_dyn_shared())) if with_gate else None

        dact_rsrc = create_buffer_resource(DACT, max_size=True)
        acc_rsrc = create_buffer_resource(ACC1, max_size=True)
        dacc_rsrc = create_buffer_resource(DACC1, max_size=True)
        asc_rsrc = create_buffer_resource(ASCALE, max_size=True)
        scale_rsrc = create_buffer_resource(SCALE, max_size=True)
        grad_gate_rsrc = create_buffer_resource(GRAD_GATE, max_size=True) if with_gate else None
        act_w_rsrc = create_buffer_resource(ACT_W, max_size=True) if with_act_w else None
        dbf_rsrc = create_buffer_resource(DACC1_BF16, max_size=True) if with_bf16 else None
        lo = fx.arith.constant_vector(-ACTIVATION_CLAMP, f32v)
        hi = fx.arith.constant_vector(ACTIVATION_CLAMP, f32v)
        one = fx.arith.constant_vector(1.0, f32v)
        zero = fx.arith.constant_vector(0.0, f32v)
        neg1 = fx.arith.constant_vector(-1.0, f32v)
        z = I32(0)

        def quantize(vec_f32):
            """Pure: 8-vec f32 -> (w0, w1, scale) with per-16-lane-group 1x128 amax. No stores
            (the 16 lanes of a group share amax via shuffle_xor, so share one scale)."""
            v = Vec(vec_f32)
            amax = fmath.absf(v).reduce("max")
            for k in (1, 2, 4, 8):
                other = ArithValue(amax.shuffle_xor(I32(k), 64))
                amax = (amax > other).select(amax, other)
            amax = (amax > F32(1e-8)).select(amax, F32(1e-8))
            scale = amax / F32(_SAT)
            inv = F32(_SAT) / amax
            qf = v * inv
            w0 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[0]), _clamps(qf[1]), z, 0))
            w0 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[2]), _clamps(qf[3]), w0, 1))
            w1 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[4]), _clamps(qf[5]), z, 0))
            w1 = I32(rocdl.cvt_pk_fp8_f32(IRI, _clamps(qf[6]), _clamps(qf[7]), w1, 1))
            return w0, w1, scale

        def compute_tile(m, col, ct, gate_parts=None, guard=False):
            row_base = m * I32(two_I)
            # OOB-column lanes (tail tile) load a valid in-row location; their results are
            # discarded (stores guarded, gate contrib zeroed). Avoids past-allocation loads.
            col_ld = fx.arith.select(col < I32(I), col, I32(I - _VEC)) if guard else col
            gate = fx.arith.extf(f32v, buffer_load(acc_rsrc, row_base + col_ld, vec_width=_VEC, dtype=fx.T.bf16()))
            up = fx.arith.extf(f32v, buffer_load(acc_rsrc, row_base + I32(I) + col_ld, vec_width=_VEC, dtype=fx.T.bf16()))
            d = fx.arith.extf(f32v, buffer_load(dact_rsrc, m * I32(I) + col_ld, vec_width=_VEC, dtype=fx.T.bf16()))
            d_raw = d
            sc = buffer_load(scale_rsrc, m, vec_width=1, dtype=fx.T.f32())
            d = fx.arith.mulf(d, _vector.broadcast(f32v, sc))

            gc = _clampv(gate, lo, hi)
            uc = _clampv(up, lo, hi)
            sig = fx.arith.divf(one, fx.arith.addf(one, fmath.exp(fx.arith.mulf(gc, neg1))))
            s = fx.arith.mulf(gc, sig)
            duc = fx.arith.mulf(d, s)
            dsilu = fx.arith.mulf(sig, fx.arith.addf(one, fx.arith.mulf(gc, fx.arith.subf(one, sig))))
            dgc = fx.arith.mulf(fx.arith.mulf(d, uc), dsilu)
            mg = fx.arith.select(fx.arith.cmpf(fx.arith.CmpFPredicate.OEQ, gate, gc), one, zero)
            mu = fx.arith.select(fx.arith.cmpf(fx.arith.CmpFPredicate.OEQ, up, uc), one, zero)
            dgate = fx.arith.mulf(dgc, mg)   # f32 8-vec (quantized below, not trunc'd to bf16)
            dup = fx.arith.mulf(duc, mu)

            # blk = which 128-block within the row for the gate half; up half is +I//128.
            blk = I32(ct * blocks_per_tile) + thread_index // I32(16)
            g_scale_idx = m * I32(Kb2) + blk
            u_scale_idx = g_scale_idx + I32(I // 128)
            gw0, gw1, gscale = quantize(dgate)
            uw0, uw1, uscale = quantize(dup)
            in_bounds = (col < I32(I)) if guard else None
            if not guard or in_bounds:
                buffer_store(gw0, dacc_rsrc, row_base + col, offset_is_bytes=True)
                buffer_store(gw1, dacc_rsrc, row_base + col + I32(4), offset_is_bytes=True)
                buffer_store(uw0, dacc_rsrc, row_base + I32(I) + col, offset_is_bytes=True)
                buffer_store(uw1, dacc_rsrc, row_base + I32(I) + col + I32(4), offset_is_bytes=True)
                # All 16 lanes of a group share the (amax,scale); redundant same-value writes
                # to the one per-block slot avoid a nested flydsl predicate.
                buffer_store(gscale, asc_rsrc, g_scale_idx)
                buffer_store(uscale, asc_rsrc, u_scale_idx)
                # zero-cost dual carry: emit the same dgate/dup as bf16 (col_requant tn dW1 input,
                # avoids an fp8 round-trip + dequant pass). dgate/dup are already the f32 8-vecs.
                if with_bf16:
                    buffer_store(fx.arith.trunc_f(bf16v, dgate), dbf_rsrc, row_base + col)
                    buffer_store(fx.arith.trunc_f(bf16v, dup), dbf_rsrc, row_base + I32(I) + col)
                if with_act_w:
                    act_w_v = fx.arith.mulf(fx.arith.mulf(s, uc), _vector.broadcast(f32v, sc))
                    buffer_store(fx.arith.trunc_f(bf16v, act_w_v), act_w_rsrc, m * I32(I) + col)

            if with_gate:
                contrib = fx.arith.mulf(d_raw, fx.arith.mulf(s, uc))
                if guard:
                    contrib = fx.arith.select(in_bounds, contrib, zero)
                gate_parts.append(
                    ArithValue(_vector.reduction(fx.T.f32(), _vector.CombiningKind.ADD, contrib))
                )

        def compute_row(m):
            if with_gate:
                col0 = thread_index * I32(_VEC)
                gate_parts = []
                for ct in fx.range_constexpr(n_col_tiles):
                    guard = partial_tail and (ct == n_col_tiles - 1)
                    compute_tile(m, I32(ct * cols_per_block) + col0, ct, gate_parts, guard=guard)
                partial = gate_parts[0]
                for p in gate_parts[1:]:
                    partial = partial.addf(p)
                wave_off = 1
                while wave_off < 64:
                    partial = partial.addf(ArithValue(partial.shuffle_xor(wave_off, 64)))
                    wave_off = wave_off * 2
                if thread_index % I32(_WARP) == z:
                    st(lds_base, thread_index // I32(_WARP), partial, scope="workgroup", space=3)
                fx.gpu.barrier()
                if thread_index == z:
                    total = ArithValue(ld(lds_base, I32(0), scope="workgroup", space=3, dtype=fx.T.f32()))
                    for w in range(1, n_warps):
                        total = total.addf(ArithValue(ld(lds_base, I32(w), scope="workgroup", space=3, dtype=fx.T.f32())))
                    buffer_store(total, grad_gate_rsrc, m)
                fx.gpu.barrier()
            else:
                ct = block_index_y
                compute_tile(
                    m,
                    block_index_y * I32(cols_per_block) + thread_index * I32(_VEC),
                    ct,
                    guard=partial_tail,
                )

        m_real = buffer_load(
            create_buffer_resource(NUM_TILE_BLOCKS, max_size=True), 0, vec_width=1, dtype=fx.T.i32()
        ) * I32(BM)
        m = block_index_x
        while m < m_real:
            compute_row(m)
            m = m + I32(grid_x)

    return swiglu_bwd_fp8_kernel


@functools.lru_cache(maxsize=32)
def _compile_swiglu_bwd_fp8(I, with_gate, with_act_w, with_bf16=0, BM=_POOL_BLOCK_M, grid_x=2048, block_threads=256):
    cols_per_block = _VEC * block_threads
    n_col_tiles = (I + cols_per_block - 1) // cols_per_block
    kernel = _make_swiglu_bwd_fp8(I, BM, grid_x, block_threads, bool(with_gate), bool(with_act_w), bool(with_bf16))

    @flyc.jit
    def launch(DACT, ACC1, DACC1, ASCALE, SCALE, NUM_TILE_BLOCKS, GRAD_GATE, ACT_W, DACC1_BF16, stream: fx.Stream):
        grid_y = 1 if with_gate else n_col_tiles
        smem = (block_threads // _WARP) * 4 if with_gate else 0
        kernel(DACT, ACC1, DACC1, ASCALE, SCALE, NUM_TILE_BLOCKS, GRAD_GATE, ACT_W, DACC1_BF16).launch(
            grid=(grid_x, grid_y, 1), block=(block_threads, 1, 1), stream=stream, smem=smem)

    return launch, block_threads


def swiglu_backward_fp8_flydsl_kernel(dact, x, num_tile_blocks, scale, return_gate=True, return_act_w=True,
                                      return_grad_l1_bf16=False):
    """dact=grad_swiglu[M,I] bf16, x=l1_out[M,2I] bf16 (gate||up), scale=probs[M].
    Returns (grad_l1_fp8[M,2I] E4M3, grad_l1_scale[M,2I//128] f32, grad_probs[M] f32,
    act_weighted[M,I] bf16[, grad_l1_bf16[M,2I] bf16]). fp8 1x128 per-token carry on grad_l1;
    the optional bf16 grad_l1 (zero-cost, same dgate/dup) feeds col_requant for the tn dW1 dual-scale."""
    M, two_I = x.shape
    assert two_I % 2 == 0
    I = two_I // 2
    assert dact.size(1) == I
    x = x.contiguous()
    dact = dact.contiguous()
    # zeros (not empty): the kernel only writes real tile-block rows [0, m_real); padding rows must be
    # finite 0. Downstream col_requant (per-128-block col amax) and the 256-padded tn wgrad
    # (pool A_pad=0, so 0*B) would otherwise hit 0*inf=nan on uninitialized padding. Padding grads are 0.
    dx = torch.zeros((M, two_I), dtype=torch.float8_e4m3fn, device=x.device)
    dx_scale = torch.zeros((M, two_I // 128), dtype=torch.float32, device=x.device)
    grad_gate = torch.zeros((M,), dtype=torch.float32, device=x.device) if return_gate else x
    act_w = torch.zeros((M, I), dtype=torch.bfloat16, device=x.device) if return_act_w else x
    grad_l1_bf16 = torch.zeros((M, two_I), dtype=torch.bfloat16, device=x.device) if return_grad_l1_bf16 else x
    launch, _ = _compile_swiglu_bwd_fp8(I, int(return_gate), int(return_act_w), int(return_grad_l1_bf16))
    launch(dact, x, dx.view(torch.int8), dx_scale, scale, num_tile_blocks, grad_gate, act_w,
           grad_l1_bf16, torch.cuda.current_stream())
    out = [dx, dx_scale]
    if return_gate:
        out.append(grad_gate)
    if return_act_w:
        out.append(act_w)
    if return_grad_l1_bf16:
        out.append(grad_l1_bf16)
    return tuple(out)
