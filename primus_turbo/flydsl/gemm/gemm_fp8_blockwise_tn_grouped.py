###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.
###############################################################################
"""Variable-K GROUPED blockwise-fp8 TN wgrad (col-wise 128x1 scales) -- the tn analog of the
grouped nn/nt fp8 blockwise GEMM, but with the contraction (tokens) VARIABLE per expert.

C[g] = A_g^T @ B_g,  A_g=[m_g, OUT_M] fp8, B_g=[m_g, OUT_N] fp8 (both token-major = contraction
over rows). Col-wise blockwise scales A_scale[total_mb, OUT_M], B_scale[total_mb, OUT_N] fp32
(mb = global-token-block = token//128; the layout col_requant_fp8 emits). Output C[G*OUT_M,OUT_N].

This is NOT the shipped fixed-K gemm_fp8_blockwise_tile(layout="tn"): the wgrad contraction is
per-expert-runtime, so the K-loop is a RUNTIME scf.for (rmem accumulators) with the per-group
m_start folded into the SRD base (i64 rebase) + the per-group K-tail masked by the SRD
num_records clamp (over-read past m_end -> 0). Structure ported from gemm_fp8_grouped_kernel's
per-tensor _compile_grouped_tn_wgrad_masked, but per-128-K-block COL-WISE promotion (sa*sb per
k-block into the fp32 accumulator) replaces the per-tensor store-time scale. Non-pipelined
(correctness first).

The per-tile body is factored into ``gemm_fp8_blockwise_tn_tile`` (caller-allocated LDS +
resolved tile indices) so the FUSED backward dispatch+GEMM kernel can call the identical GEMM
role after its inline col-quant, exactly as the nn fused kernel reuses gemm_fp8_blockwise_tile."""

import functools
import torch

from primus_turbo.flydsl.utils.gemm_helper import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoaderTr,
    StoreCPerTensor,
    ceildiv,
    compute_global_swizzle_nn,
    make_fp8_buffer_tensor_rebased,
    make_value_attrs,
    wait_barrier,
    xcd_remap_pid,
)
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.buffer_ops import (
    buffer_load as _buffer_load,
    create_buffer_resource as _create_buf,
)

from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_kernel import (
    ScaleAf32,
    ScaleBf32Col,
    make_fp8_shared_storage,
)

BLOCK_K = 128


def _load_go(go_rsrc, idx):
    return _buffer_load(go_rsrc, idx, vec_width=1, dtype=T.i32)


def _wgrad_k_body(
    k_local, kb_global, mfma, a_g2s, b_g2s, a_s2r, b_s2r,
    a0_lds, a1_lds, b0_lds, b1_lds, A0_off, A1_off, B0_off, B1_off, AM, BNs,
    N_LDS_ROUNDS, sca, scb, base_row, base_col, LDS_BLOCK_M, LDS_BLOCK_N,
    N_TILES_A, N_TILES_B, acc00, acc01, acc10, acc11,
):
    """One runtime K-block: G2S->S2R the fp8 tiles, mfma into a FRESH zero frag, then
    fp32 promote (acc += p * (sa_k * sb_k)) with this block's col-wise scales, storing the
    accumulator back to rmem so it survives the scf.for boundary. Free function (obj.method
    allowed; the kernel-level scf.for body forbids it)."""
    k1 = arith.index_cast(T.index, k_local)  # index for the i64 SRD step
    rocdl.s_barrier()
    b_g2s.load(b0_lds, B0_off + k1 * BNs)
    b_g2s.load(b1_lds, B1_off + k1 * BNs)
    a_g2s.load(a0_lds, A0_off + k1 * AM)
    a_g2s.load(a1_lds, A1_off + k1 * AM)
    wait_barrier(0)
    rocdl.s_barrier()

    a0 = a_s2r.load(a0_lds)
    a1 = a_s2r.load(a1_lds)
    b0 = b_s2r.load(b0_lds)
    b1 = b_s2r.load(b1_lds)

    def _promote(a_frag, b_frag, acc, brow, bcol):
        p = mfma.call(a_frag, b_frag, [mfma.zero_value] * (N_TILES_A * N_TILES_B))
        for ti in range_constexpr(N_TILES_A):
            sa = sca.load(brow, ti, kb_global)
            for tj in range_constexpr(N_TILES_B):
                sb = scb.load(bcol, tj, kb_global, fx.Int32(0))
                ix = mfma.idx(ti, tj)
                cur = Vec(fx.memref_load_vec(acc[ix]))
                fx.memref_store_vec(cur + p[ix] * (sa * sb), acc[ix])

    _promote(a0, b0, acc00, base_row, base_col)
    _promote(a0, b1, acc01, base_row, base_col + LDS_BLOCK_N)
    _promote(a1, b0, acc10, base_row + LDS_BLOCK_M, base_col)
    _promote(a1, b1, acc11, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)


class _TnTile:
    """Loop-invariant state for one variable-K tn wgrad output tile, built by ``_tn_tile_setup``.
    The RUNTIME K-loop (`for k in range(tile.k_iters): tile.k_body(k)`) must live LEXICALLY in the
    @flyc.kernel body (flydsl AST-rewrites `for ... in range(runtime)` -> scf.for only there, not
    in a called function), so the loop stays in each kernel; setup + k_body + store are shared."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def loop_args(self):
        """Return the loop-invariants (as bare values) the caller feeds to `_wgrad_k_body` per
        runtime K-iteration. Order MUST match the caller's unpack."""
        return (
            self.k_iters, self.mb_start, self.mfma, self.a_g2s, self.b_g2s, self.a_s2r, self.b_s2r,
            self.a0_lds, self.a1_lds, self.b0_lds, self.b1_lds,
            self.A0_off, self.A1_off, self.B0_off, self.B1_off, self.AM, self.BNs,
            self.N_LDS_ROUNDS, self.sca, self.scb, self.base_row, self.base_col,
            self.LDS_BLOCK_M, self.LDS_BLOCK_N, self.N_TILES_A, self.N_TILES_B,
            self.acc00, self.acc01, self.acc10, self.acc11,
        )

    def store(self):
        c00 = [Vec(fx.memref_load_vec(_r)) for _r in self.acc00]
        c01 = [Vec(fx.memref_load_vec(_r)) for _r in self.acc01]
        c10 = [Vec(fx.memref_load_vec(_r)) for _r in self.acc10]
        c11 = [Vec(fx.memref_load_vec(_r)) for _r in self.acc11]
        out_base_row = self.group_idx * fx.Int32(self.OUT_M) + self.base_row
        sc = self.store_c
        sc.store(c00, out_base_row, self.base_col)
        sc.store(c01, out_base_row, self.base_col + self.LDS_BLOCK_N)
        sc.store(c10, out_base_row + self.LDS_BLOCK_M, self.base_col)
        sc.store(c11, out_base_row + self.LDS_BLOCK_M, self.base_col + self.LDS_BLOCK_N)


def _tn_tile_setup(
    A, B, C, A_scale, B_scale, lds, *,
    group_idx, block_m, block_n, m_start, m_end,
    OUT_M, OUT_N, G, total_mb, BLOCK_M=256, BLOCK_N=256,
):
    """Emit all loop-invariant IR for one tn output tile (block_m over OUT_M rows, block_n over
    OUT_N cols) of expert ``group_idx``, contracting runtime tokens [m_start, m_end). Reads a
    caller-allocated ``lds`` (make_fp8_shared_storage(BLOCK_M, BLOCK_N)). A/B/A_scale/B_scale/C are
    plain tensors (token-major fp8 + col-wise fp32 scale). Returns a ``_TnTile``; the caller runs
    `for k in range(tile.k_iters): tile.k_body(k)` then `tile.store()`."""
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = max(LDS_BLOCK_M // 64, 2)
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    F8 = fx.Float8E4M3FN.ir_type

    mb_start = m_start // fx.Int32(128)
    a0_lds, a1_lds = lds.A_lds_0, lds.A_lds_1
    b0_lds, b1_lds = lds.B_lds_0, lds.B_lds_1

    lane_id = fx.thread_idx.x % 64
    wave_id = fx.thread_idx.x // 64
    wave_m = wave_id // 4
    wave_n = wave_id % 4

    # per-group SRD re-base: fold m_start into the i64 base, num_records = mg*OUT (K-tail clamp)
    a_base = arith.index_cast(T.index, m_start) * arith.index(OUT_M)
    b_base = arith.index_cast(T.index, m_start) * arith.index(OUT_N)
    mg = arith.index_cast(T.index, m_end) - arith.index_cast(T.index, m_start)
    a_nrec = mg * arith.index(OUT_M)
    b_nrec = mg * arith.index(OUT_N)
    gA = make_fp8_buffer_tensor_rebased(A, F8, a_base, a_nrec)
    gB = make_fp8_buffer_tensor_rebased(B, F8, b_base, b_nrec)
    a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
    b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

    gl_off_a = compute_global_swizzle_nn(lane_id, wave_id, OUT_M, N_LDS_ROUNDS)
    gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, OUT_N, N_LDS_ROUNDS)
    a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8, wave_id,
                      rebase=(A, F8, a_base, a_nrec))
    b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8, wave_id,
                      rebase=(B, F8, b_base, b_nrec))
    a_s2r = S2RLoaderTr(wave_m, N_TILES_A, LDS_BLOCK_M // 2)
    b_s2r = S2RLoaderTr(wave_n, N_TILES_B, 32)
    mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)

    # col-wise scales indexed by GLOBAL token-block (mb_start + k_local):
    #   A_scale[mb, OUT_M] (== ScaleAf32's [Kb, M] layout, M=OUT_M) -> per-output-row vec4
    #   B_scale[mb, OUT_N] (ScaleBf32Col, N=OUT_N) -> per-output-col scalar
    sca = ScaleAf32(A_scale, OUT_M, total_mb)
    scb = ScaleBf32Col(B_scale, OUT_N, total_mb, 1)

    A0_off = arith.index_cast(T.index, block_m * fx.Int32(BLOCK_M))
    A1_off = A0_off + arith.index(LDS_BLOCK_M)
    B0_off = arith.index_cast(T.index, block_n * fx.Int32(BLOCK_N))
    B1_off = B0_off + arith.index(LDS_BLOCK_N)
    AM = arith.index(BLOCK_K * OUT_M)
    BNs = arith.index(BLOCK_K * OUT_N)

    wave_m_offset = wave_m * (N_TILES_A * 16)
    wave_n_offset = wave_n * (N_TILES_B * 16)
    base_row = block_m * fx.Int32(BLOCK_M) + wave_m_offset
    base_col = block_n * fx.Int32(BLOCK_N) + wave_n_offset

    acc00 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
    acc01 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
    acc10 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
    acc11 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(N_ACCUMS)]
    for _q in (acc00, acc01, acc10, acc11):
        for _r in _q:
            fx.memref_store_vec(mfma.zero_value, _r)

    k_iters = (m_end - m_start + fx.Int32(BLOCK_K - 1)) // fx.Int32(BLOCK_K)
    store_c = StoreCPerTensor(None, None, C, fx.Int32(G * OUT_M), fx.Int32(OUT_N),
                              mfma.idx, N_TILES_A, N_TILES_B, fx.BFloat16)

    return _TnTile(
        k_iters=k_iters, mb_start=mb_start, group_idx=group_idx, OUT_M=OUT_M,
        mfma=mfma, a_g2s=a_g2s, b_g2s=b_g2s, a_s2r=a_s2r, b_s2r=b_s2r,
        a0_lds=a0_lds, a1_lds=a1_lds, b0_lds=b0_lds, b1_lds=b1_lds,
        A0_off=A0_off, A1_off=A1_off, B0_off=B0_off, B1_off=B1_off, AM=AM, BNs=BNs,
        N_LDS_ROUNDS=N_LDS_ROUNDS, sca=sca, scb=scb, base_row=base_row, base_col=base_col,
        LDS_BLOCK_M=LDS_BLOCK_M, LDS_BLOCK_N=LDS_BLOCK_N,
        N_TILES_A=N_TILES_A, N_TILES_B=N_TILES_B,
        acc00=acc00, acc01=acc01, acc10=acc10, acc11=acc11, store_c=store_c,
    )


@functools.lru_cache(maxsize=64)
def _compile_grouped_tn_blockwise(OUT_M, OUT_N, G, total_mb, BLOCK_M=256, BLOCK_N=256,
                                  waves_per_eu=2, num_xcd=8):
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert OUT_M % BLOCK_M == 0 and OUT_N % BLOCK_N == 0
    N_BLOCKS_M = OUT_M // BLOCK_M
    N_BLOCKS_N = OUT_N // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
    TOTAL = G * TILES_PER_GROUP
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_tn_blockwise(A, B, C, A_scale, B_scale, GROUP_OFFS):
        _ = str(fx.thread_idx.x)
        go_rsrc = _create_buf(GROUP_OFFS, max_size=True)

        pid = xcd_remap_pid(fx.block_idx.x, TOTAL, num_xcd)
        group_idx = pid // fx.Int32(TILES_PER_GROUP)
        local = pid % fx.Int32(TILES_PER_GROUP)
        block_m = local // fx.Int32(N_BLOCKS_N)
        block_n = local % fx.Int32(N_BLOCKS_N)
        m_start = _load_go(go_rsrc, group_idx)
        m_end = _load_go(go_rsrc, group_idx + fx.Int32(1))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        tile = _tn_tile_setup(
            A, B, C, A_scale, B_scale, lds,
            group_idx=group_idx, block_m=block_m, block_n=block_n,
            m_start=m_start, m_end=m_end,
            OUT_M=OUT_M, OUT_N=OUT_N, G=G, total_mb=total_mb,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        # bind loop-invariants to BARE locals: the runtime scf.for's carry analysis flags any
        # attribute/method access on a non-MLIR object in the body, so the loop must call a
        # module-level function with bare-name args (mirrors the original tn kernel).
        (k_iters, mb_start, mfma, a_g2s, b_g2s, a_s2r, b_s2r, a0_lds, a1_lds, b0_lds, b1_lds,
         A0_off, A1_off, B0_off, B1_off, AM, BNs, N_LDS_ROUNDS, sca, scb, base_row, base_col,
         LDS_BLOCK_M, LDS_BLOCK_N, N_TILES_A, N_TILES_B, acc00, acc01, acc10, acc11) = tile.loop_args()
        for k in range(k_iters):
            _wgrad_k_body(
                k, mb_start + k, mfma, a_g2s, b_g2s, a_s2r, b_s2r,
                a0_lds, a1_lds, b0_lds, b1_lds, A0_off, A1_off, B0_off, B1_off, AM, BNs,
                N_LDS_ROUNDS, sca, scb, base_row, base_col, LDS_BLOCK_M, LDS_BLOCK_N,
                N_TILES_A, N_TILES_B, acc00, acc01, acc10, acc11,
            )
        tile.store()

    @flyc.jit
    def launch(A, B, C, A_scale, B_scale, GROUP_OFFS, stream: fx.Stream):
        kernel_grouped_tn_blockwise(A, B, C, A_scale, B_scale, GROUP_OFFS,
                                    value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(TOTAL, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


def _as_i8_flat(t):
    return t.contiguous().view(torch.int8).reshape(-1)


def gemm_fp8_blockwise_tn_grouped_flydsl_kernel(a_fp8, a_scale, b_fp8, b_scale, group_offs,
                                                OUT_M, OUT_N, G):
    """a_fp8[total_M, OUT_M] E4M3 (token-major, contraction over rows), a_scale[total_mb, OUT_M] f32
    (col-wise, mb=token//128). b_fp8[total_M, OUT_N] E4M3, b_scale[total_mb, OUT_N] f32.
    group_offs[G+1] i32 cumulative token offsets (256-aligned per expert). Returns C[G*OUT_M, OUT_N]
    bf16: C[g] = a_fp8[g]^T @ b_fp8[g] per expert (variable-K tn wgrad)."""
    out = torch.empty((G * OUT_M, OUT_N), dtype=torch.bfloat16, device=a_fp8.device)
    total_mb = a_scale.shape[0] if a_scale.dim() == 2 else (a_fp8.shape[0] // 128)
    launch = _compile_grouped_tn_blockwise(int(OUT_M), int(OUT_N), int(G), int(total_mb))
    launch(_as_i8_flat(a_fp8), _as_i8_flat(b_fp8), out.contiguous(),
           a_scale.contiguous().reshape(-1), b_scale.contiguous().reshape(-1),
           group_offs.to(torch.int32).contiguous(), torch.cuda.current_stream())
    return out
