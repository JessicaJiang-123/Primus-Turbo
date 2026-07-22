"""Standalone FlyDSL fp8 128-blockwise (fp32 scale) dense GEMM, NT layout.
Phase-1 non-pipelined version (correctness first; re-pipeline later).

Blockwise vs the per-tensor kernel (gemm_fp8_kernel.py): per 128-K block, MMA into a
FRESH zero fragment `part`, then `final += part * (sa*sb)` in fp32 (software promotion),
because gfx950 has no fp32-per-128 hardware scaled-MMA. A_scale is passed TRANSPOSED
[Kb, M] fp32 so a lane's 4 output rows are one vec4 load; B_scale is [Nb, Kb] fp32.
Golden: fp8_mega_golden.gemm_fp8_blockwise_eager (>=40 dB). Scale = amax/448 (dequant mult).

`gemm_fp8_blockwise_tile` is the reusable tile op (mirrors gemm_bf16_nt_tile): it takes a
caller-allocated LDS (make_fp8_shared_storage) and per-tile absolute row/col bases, so the
mega dispatch/combine kernels can call it after their a2a. Both the dense and grouped
standalone kernels below are thin wrappers around it (their tests re-validate the tile)."""

import functools
import torch

# isort: off
from primus_turbo.flydsl.utils.gemm_helper import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoader,
    S2RLoaderTr,
    StoreCPerTensor,
    ceildiv,
    compute_global_swizzle,
    compute_global_swizzle_nn,
    make_fp8_buffer_tensor_rebased,
    make_fp8_buffer_tensor_rebased_addr,
    make_value_attrs,
    mask_a_tail,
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
    create_buffer_resource_from_addr as _create_buf_addr,
)
# isort: on

BLOCK_K = 128


class ScaleAf32:
    """A_scale [Kb, M] fp32 (transposed). Rows base_row + ti*16 + (lane//16)*4 + {0..3}
    (== StoreCPerTensor row_local) -> one contiguous vec4 load. Returns Vec[4] fp32.
    `sa_stride` = M (the transposed inner dim); pass the pool total_M in the mega path."""

    def __init__(self, sa_tensor, sa_stride, Kb):
        self.M = sa_stride
        self.lane = fx.thread_idx.x % 64
        self.rsrc = _create_buf(sa_tensor, max_size=False, num_records_bytes=Kb * sa_stride * 4)

    def load(self, base_row, ti, k):
        row0 = base_row + ti * 16 + (self.lane // 16) * 4
        return Vec(_buffer_load(self.rsrc, k * self.M + row0, vec_width=4, dtype=T.f32))


class ScaleBf32:
    """B_scale [G, Nb, Kb] fp32 (G=1 for dense). Col-block ((base_col+tj*16)//128) at k,
    expert ``group_idx`` -> one fp32 scalar."""

    def __init__(self, sb_tensor, Nb, Kb, G=1):
        self.Nb = Nb
        self.Kb = Kb
        self.rsrc = _create_buf(sb_tensor, max_size=False, num_records_bytes=G * Nb * Kb * 4)

    def load(self, base_col, tj, k, group_idx=0):
        nb = (base_col + tj * 16) // 128
        idx = group_idx * (self.Nb * self.Kb) + nb * self.Kb + k
        # vec_width=1 buffer_load returns a scalar f32 directly (not a 1-vector)
        return _buffer_load(self.rsrc, idx, vec_width=1, dtype=T.f32)


class ScaleBf32Col:
    """B_scale [Kb, N] fp32 (col-wise / contraction-major) for the tn wgrad. This mirrors the
    Triton grouped_gemm_fp8 wgrad recipe: both operands quantized COL-WISE = 128(contraction)x1
    (free) blocks, so the scale is per-output-column (granularity 1 along the free dim), blocked
    by 128 along the contraction. In the mfma frag each lane owns ONE output column
    (base_col + tj*16 + lane%16), so we return a single fp32 scalar (not a vec4 of rows like
    ScaleBf32's per-128-block scalar or ScaleAf32's per-row vec4). group_idx kept for call
    symmetry with ScaleBf32 (dense tn -> 0)."""

    def __init__(self, sb_tensor, N, Kb, G=1):
        self.N = N
        self.lane = fx.thread_idx.x % 64
        self.rsrc = _create_buf(sb_tensor, max_size=False, num_records_bytes=G * Kb * N * 4)

    def load(self, base_col, tj, k, group_idx=0):
        col = base_col + tj * 16 + (self.lane % 16)
        return _buffer_load(self.rsrc, k * self.N + col, vec_width=1, dtype=T.f32)


class ScaleAf32Row:
    """A_scale [total_M, Kb] fp32 (NATURAL per-token layout, NOT transposed). This is the
    layout the mega dispatch a2a writes: each token's Kb scales are row-contiguous. A lane's
    4 output rows (base_row + ti*16 + (lane//16)*4 + {0..3}) are stride-Kb apart here, so we
    do 4 scalar loads and pack into a Vec[4] (correctness first; a transposed vec4 is faster
    but needs a scatter-transpose in dispatch). `sa_stride` unused (kept for call symmetry)."""

    def __init__(self, sa_tensor, total_rows, Kb, addr_mode=False):
        self.Kb = Kb
        self.lane = fx.thread_idx.x % 64
        if addr_mode:  # sa_tensor is a raw i64 device address (mega dispatch_scale pool)
            self.rsrc = _create_buf_addr(sa_tensor, num_records_bytes=total_rows * Kb * 4)
        else:
            self.rsrc = _create_buf(sa_tensor, max_size=False, num_records_bytes=total_rows * Kb * 4)

    def load(self, base_row, ti, k):
        row0 = base_row + ti * 16 + (self.lane // 16) * 4
        base = row0 * self.Kb + k
        v0 = _buffer_load(self.rsrc, base, vec_width=1, dtype=T.f32)
        v1 = _buffer_load(self.rsrc, base + self.Kb, vec_width=1, dtype=T.f32)
        v2 = _buffer_load(self.rsrc, base + 2 * self.Kb, vec_width=1, dtype=T.f32)
        v3 = _buffer_load(self.rsrc, base + 3 * self.Kb, vec_width=1, dtype=T.f32)
        return Vec.from_elements([v0, v1, v2, v3], fx.Float32)


def make_fp8_shared_storage(BLOCK_M: int, BLOCK_N: int):
    """LDS layout for the fp8 blockwise tile (non-pipelined, single-buffered A/B halves).
    Geometry differs from bf16 (Mfma16x16x128 + fp8 elems), so bf16 LDS can't be reused."""
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorage:
        A_lds_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    return SharedStorage


def gemm_fp8_blockwise_tile(
    A, B_T, C, A_scale, B_scale, lds, *,
    a_row_base,     # abs first row in A / A_scale for this tile
    b_row_base,     # abs first row in B_T (= group_idx*N + block_n*BLOCK_N)
    col_base,       # abs first col in C (= block_n*BLOCK_N); also picks B_scale N-block
    m_bound,        # store row upper bound (c_m dense / m_end grouped)
    n_bound,        # store col bound (c_n / N)
    group_idx,      # expert index for B_scale (0 for dense)
    K, BLOCK_M, BLOCK_N,
    sa_stride,      # A_scale inner stride (M dense / total_M grouped)
    Nb,             # B_scale N-block count
    b_total_rows,   # rows in B_T for buffer nrec bound (c_n dense / G*N grouped)
    b_scale_groups=1,  # G: expert count for B_scale [G,Nb,Kb] buffer bound
    a_scale_row_major=False,  # False: A_scale [Kb, sa_stride] transposed (standalone);
                              # True: A_scale [sa_stride, Kb] natural per-token (mega a2a)
    a_addr_mode=False,        # True: A and A_scale are raw i64 device addrs (mega pool), not tensors
    c_cache_modifier=0,       # 19 (sc0+sc1) -> push GEMM2 store to MALL for the same-kernel combine
    layout="nt",              # "nt": C=A@B_T (B_T[N,K]); "nn": C=A@B (B[K,N], B transposed);
                              # "tn": C=A^T@B (A[K,M],B[K,N], both transposed) -- wgrad
):
    """Non-pipelined blockwise-fp8 MMA + fp32 promotion + store for one BLOCK_M x BLOCK_N
    tile, reading a caller-allocated `lds` (make_fp8_shared_storage). Mirrors
    gemm_bf16_nt_tile's role (shared LDS, per-tile bases) but for the fp8 scale path.
    nn mirrors gemm_fp8_kernel.py's NN kernel: A unchanged, B[K,N] read transposed via
    S2RLoaderTr + compute_global_swizzle_nn; the output-geometry-indexed blockwise scale
    (sa per output row, sb per output col-block) is IDENTICAL to nt, so promotion is reused."""
    assert layout in ("nt", "nn", "tn")
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    # S2RLoaderTr lazily reads thread_idx.x inside range_constexpr loops; materialize it first
    # so the ds_read_tr8_b64 load order is correct (mirrors gemm_fp8_kernel.py NN/TN).
    if layout in ("nn", "tn"):
        _ = str(fx.thread_idx.x)
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 1
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    # tn A is transpose-loaded (tr8 spans K_log [0,128)) -> needs >= 2 G2S rounds (16K slot).
    N_LDS_STEPS_A = max(LDS_BLOCK_M // 64, 2) if layout == "tn" else LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    Kb = K_ITERS

    F8_IR_t = fx.Float8E4M3FN.ir_type
    a0_lds = lds.A_lds_0
    a1_lds = lds.A_lds_1
    b0_lds = lds.B_lds_0
    b1_lds = lds.B_lds_1

    lane_id = fx.thread_idx.x % 64
    wave_id = fx.thread_idx.x // 64
    wave_m = wave_id // 4
    wave_n = wave_id % 4

    if layout == "tn":
        # A is [K, M] (K-major, contraction over rows). Descriptor base = column base
        # (a_row_base = block_m*BLOCK_M); the k*BLOCK_K*c_m row step folds into the SRD per load
        # (i64 rebase). A read transposed (S2RLoaderTr) into the MMA A-frag layout, same path
        # as nn's B. cm_i is the A free-dim stride (c_m output rows).
        cm_i = arith.index_cast(T.index, m_bound)
        a_base = arith.index_cast(T.index, a_row_base)
        a_nrec = arith.index(K) * cm_i - a_base
        A0_off = 0
        A1_off = LDS_BLOCK_M  # column half offset (elements), not *K
        gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle_nn(lane_id, wave_id, m_bound, N_LDS_ROUNDS)
        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id,
                          rebase=(A, F8_IR_t, a_base, a_nrec))
        a_s2r = S2RLoaderTr(wave_m, N_TILES_A, LDS_BLOCK_M // 2)
    else:
        a_base = arith.index_cast(T.index, a_row_base) * arith.index(K)
        a_nrec = (arith.index_cast(T.index, m_bound) - arith.index_cast(T.index, a_row_base)) * arith.index(K)
        A0_off = 0
        A1_off = LDS_BLOCK_M * K
        if a_addr_mode:
            gA = make_fp8_buffer_tensor_rebased_addr(A, F8_IR_t, a_base, a_nrec)
        else:
            gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
        a_s2r = S2RLoader(wave_m, N_TILES_A)

    if layout in ("nn", "tn"):
        # B is [K, N] per group (K-major, contraction over rows). Descriptor base = expert
        # offset (g*K*N) + column base; the k*BLOCK_K*c_n row step folds into the SRD per load
        # (i64 rebase). B read transposed (S2RLoaderTr) into the same MMA frag layout as nt.
        cn_i = arith.index_cast(T.index, n_bound)
        b_base = (arith.index_cast(T.index, group_idx) * arith.index(K) * cn_i
                  + arith.index_cast(T.index, col_base))
        b_nrec = arith.index(K) * cn_i - arith.index_cast(T.index, col_base)
        B0_off = 0
        B1_off = LDS_BLOCK_N  # column half offset (elements), not *K
        gB = make_fp8_buffer_tensor_rebased(B_T, F8_IR_t, b_base, b_nrec)
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_b = compute_global_swizzle_nn(lane_id, wave_id, n_bound, N_LDS_ROUNDS)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id,
                          rebase=(B_T, F8_IR_t, b_base, b_nrec))
        b_s2r = S2RLoaderTr(wave_n, N_TILES_B, 32)
    else:
        b_base = arith.index_cast(T.index, b_row_base) * arith.index(K)
        b_nrec = (arith.index_cast(T.index, b_total_rows) - arith.index_cast(T.index, b_row_base)) * arith.index(K)
        B0_off = 0
        B1_off = LDS_BLOCK_N * K
        gB = make_fp8_buffer_tensor_rebased(B_T, F8_IR_t, b_base, b_nrec)
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_b = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
        b_s2r = S2RLoader(wave_n, N_TILES_B)

    mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
    store_c = StoreCPerTensor(None, None, C, m_bound, n_bound, mfma.idx, N_TILES_A, N_TILES_B, fx.BFloat16,
                              cache_modifier=c_cache_modifier)

    if layout == "tn":
        # wgrad col-wise scales (both contraction-major [Kb, free]): A per-output-row (vec4
        # via ScaleAf32, sa_stride = c_m output rows), B per-output-column (ScaleBf32Col,
        # n_bound = c_n output cols). Promotion body is identical (sca->vec4, scb->scalar).
        sca = ScaleAf32(A_scale, sa_stride, Kb)
        scb = ScaleBf32Col(B_scale, n_bound, Kb, b_scale_groups)
    else:
        if a_scale_row_major:
            sca = ScaleAf32Row(A_scale, sa_stride, Kb, addr_mode=a_addr_mode)
        else:
            sca = ScaleAf32(A_scale, sa_stride, Kb)
        scb = ScaleBf32(B_scale, Nb, Kb, b_scale_groups)
    wave_m_offset = wave_m * (N_TILES_A * 16)
    wave_n_offset = wave_n * (N_TILES_B * 16)
    base_row = a_row_base + wave_m_offset
    base_col = col_base + wave_n_offset

    c00 = [mfma.zero_value] * N_ACCUMS
    c01 = [mfma.zero_value] * N_ACCUMS
    c10 = [mfma.zero_value] * N_ACCUMS
    c11 = [mfma.zero_value] * N_ACCUMS

    for k in range_constexpr(K_ITERS):
        rocdl.s_barrier()  # protect LDS from previous iter's reads
        if layout in ("nn", "tn"):
            bstep = arith.index(k * BLOCK_K) * cn_i  # K-row jump * c_n stride (i64)
            b_g2s.load(b0_lds, B0_off + bstep)
            b_g2s.load(b1_lds, B1_off + bstep)
        else:
            b_g2s.load(b0_lds, B0_off + k * BLOCK_K)
            b_g2s.load(b1_lds, B1_off + k * BLOCK_K)
        if layout == "tn":
            astep = arith.index(k * BLOCK_K) * cm_i  # A[K,M] K-row jump * c_m stride (i64)
            a_g2s.load(a0_lds, A0_off + astep)
            a_g2s.load(a1_lds, A1_off + astep)
        else:
            a_g2s.load(a0_lds, A0_off + k * BLOCK_K)
            a_g2s.load(a1_lds, A1_off + k * BLOCK_K)
        wait_barrier(0)
        rocdl.s_barrier()

        a0 = a_s2r.load(a0_lds)
        a1 = a_s2r.load(a1_lds)
        b0 = b_s2r.load(b0_lds)
        b1 = b_s2r.load(b1_lds)
        # tn needs no K-tail mask: A[K,M]/B[K,N] invalid K-rows are out of the SRD num_records
        # bound and clamp to 0 (mirrors gemm_fp8_kernel.py TN). nt masks A's partial K-block.
        if K_TAIL != 0 and k == K_ITERS - 1 and layout != "tn":
            a0 = mask_a_tail(a0, lane_id, K_TAIL)
            a1 = mask_a_tail(a1, lane_id, K_TAIL)

        # quadrant 00 (rows base_row, cols base_col); reuse `p` per quadrant (reg pressure)
        p = mfma.call(a0, b0, [mfma.zero_value] * N_ACCUMS)
        for ti in range_constexpr(N_TILES_A):
            sa = sca.load(base_row, ti, k)
            for tj in range_constexpr(N_TILES_B):
                sb = scb.load(base_col, tj, k, group_idx)
                ix = mfma.idx(ti, tj)
                c00[ix] = c00[ix] + p[ix] * (sa * sb)
        # quadrant 01 (rows base_row, cols base_col + LDS_BLOCK_N)
        p = mfma.call(a0, b1, [mfma.zero_value] * N_ACCUMS)
        for ti in range_constexpr(N_TILES_A):
            sa = sca.load(base_row, ti, k)
            for tj in range_constexpr(N_TILES_B):
                sb = scb.load(base_col + LDS_BLOCK_N, tj, k, group_idx)
                ix = mfma.idx(ti, tj)
                c01[ix] = c01[ix] + p[ix] * (sa * sb)
        # quadrant 10 (rows base_row + LDS_BLOCK_M, cols base_col)
        p = mfma.call(a1, b0, [mfma.zero_value] * N_ACCUMS)
        for ti in range_constexpr(N_TILES_A):
            sa = sca.load(base_row + LDS_BLOCK_M, ti, k)
            for tj in range_constexpr(N_TILES_B):
                sb = scb.load(base_col, tj, k, group_idx)
                ix = mfma.idx(ti, tj)
                c10[ix] = c10[ix] + p[ix] * (sa * sb)
        # quadrant 11 (rows base_row + LDS_BLOCK_M, cols base_col + LDS_BLOCK_N)
        p = mfma.call(a1, b1, [mfma.zero_value] * N_ACCUMS)
        for ti in range_constexpr(N_TILES_A):
            sa = sca.load(base_row + LDS_BLOCK_M, ti, k)
            for tj in range_constexpr(N_TILES_B):
                sb = scb.load(base_col + LDS_BLOCK_N, tj, k, group_idx)
                ix = mfma.idx(ti, tj)
                c11[ix] = c11[ix] + p[ix] * (sa * sb)

    store_c.store(c00, base_row, base_col)
    store_c.store(c01, base_row, base_col + LDS_BLOCK_N)
    store_c.store(c10, base_row + LDS_BLOCK_M, base_col)
    store_c.store(c11, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)


@functools.lru_cache(maxsize=128)
def _compile_dense_blockwise(K: int, BLOCK_M: int = 256, BLOCK_N: int = 256, GROUP_M: int = 1,
                             waves_per_eu: int = 2, num_xcd: int = 8):
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_blockwise_nt(A, B_T, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32):
        n_blocks = ceildiv(c_n, BLOCK_N)
        Nb = ceildiv(c_n, 128)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        num_pid_m = ceildiv(c_m, BLOCK_M)
        pid = xcd_remap_pid(fx.block_idx.x, num_pid_m * n_blocks, num_xcd)
        num_pid_in_group = GROUP_M * n_blocks
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * GROUP_M
        remaining_m = num_pid_m - first_pid_m
        group_size_m = arith.select(remaining_m < GROUP_M, remaining_m, fx.Int32(GROUP_M))
        block_m = first_pid_m + (pid_in_group % group_size_m)
        block_n = pid_in_group // group_size_m

        gemm_fp8_blockwise_tile(
            A, B_T, C, A_scale, B_scale, lds,
            a_row_base=block_m * BLOCK_M,
            b_row_base=block_n * BLOCK_N,
            col_base=block_n * BLOCK_N,
            m_bound=c_m, n_bound=c_n, group_idx=fx.Int32(0),
            K=K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            sa_stride=c_m, Nb=Nb, b_total_rows=c_n,
        )

    @flyc.jit
    def launch(A, B_T, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32, stream: fx.Stream):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        kernel_blockwise_nt(A, B_T, C, A_scale, B_scale, c_m, c_n,
                            value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


# ── Grouped (m-grouped contiguous, per-expert) blockwise-fp8 GEMM, NT.
#    A [total_M, K] fp8 (tokens stacked per expert), B [G, N, K] fp8 (per-expert weight,
#    B_T storage), C [total_M, N] bf16. A_scale [Kb, total_M] fp32, B_scale [G, Nb, Kb] fp32,
#    GO [G+1] i32 (cumulative token offsets). Grid = total_tiles (host-computed from GO).
@functools.lru_cache(maxsize=128)
def _compile_grouped_blockwise(G: int, K: int, N: int, BLOCK_M: int = 256, BLOCK_N: int = 256,
                               waves_per_eu: int = 2, a_scale_row_major: bool = False):
    assert N % BLOCK_N == 0
    n_blocks = N // BLOCK_N
    Nb = (N + 127) // 128
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_blockwise(A, B, C, A_scale, B_scale, GO, total_M: fx.Int32, c_n: fx.Int32):
        t = fx.block_idx.x
        go_rsrc = _create_buf(GO, max_size=True)

        # O(G) scan: t -> (group_idx, tile_start)
        cum = fx.Int32(0)
        group_idx = fx.Int32(0)
        tile_start = fx.Int32(0)
        p2 = _buffer_load(go_rsrc, 0, vec_width=1, dtype=T.i32)
        for g in range_constexpr(G):
            nx = _buffer_load(go_rsrc, g + 1, vec_width=1, dtype=T.i32)
            tg = ceildiv(nx - p2, BLOCK_M) * n_blocks
            nc = cum + tg
            inq = (t >= cum) & (t < nc)
            group_idx = arith.select(inq, fx.Int32(g), group_idx)
            tile_start = arith.select(inq, cum, tile_start)
            cum = nc
            p2 = nx
        m_start = _buffer_load(go_rsrc, group_idx, vec_width=1, dtype=T.i32)
        m_end = _buffer_load(go_rsrc, group_idx + 1, vec_width=1, dtype=T.i32)
        local = t - tile_start
        local_block_m = local // n_blocks
        block_n = local % n_blocks
        m_row = m_start + local_block_m * BLOCK_M

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        b_row_base = group_idx * fx.Int32(N) + block_n * BLOCK_N

        gemm_fp8_blockwise_tile(
            A, B, C, A_scale, B_scale, lds,
            a_row_base=m_row,
            b_row_base=b_row_base,
            col_base=block_n * BLOCK_N,
            m_bound=m_end, n_bound=c_n, group_idx=group_idx,
            K=K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            sa_stride=total_M, Nb=Nb, b_total_rows=fx.Int32(G * N),
            b_scale_groups=G, a_scale_row_major=a_scale_row_major,
        )

    @flyc.jit
    def launch(A, B, C, A_scale, B_scale, GO, total_M: fx.Int32, c_n: fx.Int32,
               total_tiles: fx.Int32, stream: fx.Stream):
        kernel_grouped_blockwise(A, B, C, A_scale, B_scale, GO, total_M, c_n,
                                 value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(total_tiles, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


# ── addr-mode grouped variant (test-only): A + A_scale come from raw i64 device addrs,
#    m_bound forced to a caller value (mimics the mega tile invocation exactly).
@functools.lru_cache(maxsize=64)
def _compile_grouped_blockwise_addr(G: int, K: int, N: int, m_bound_val: int,
                                    BLOCK_M: int = 256, BLOCK_N: int = 256, waves_per_eu: int = 2):
    assert N % BLOCK_N == 0
    n_blocks = N // BLOCK_N
    Nb = (N + 127) // 128
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def k(A_ADDR: fx.Int64, ASC_ADDR: fx.Int64, B, C, B_scale, GO, total_M: fx.Int32, c_n: fx.Int32):
        t = fx.block_idx.x
        go_rsrc = _create_buf(GO, max_size=True)
        cum = fx.Int32(0); group_idx = fx.Int32(0); tile_start = fx.Int32(0)
        p2 = _buffer_load(go_rsrc, 0, vec_width=1, dtype=T.i32)
        for g in range_constexpr(G):
            nx = _buffer_load(go_rsrc, g + 1, vec_width=1, dtype=T.i32)
            tg = ceildiv(nx - p2, BLOCK_M) * n_blocks
            nc = cum + tg
            inq = (t >= cum) & (t < nc)
            group_idx = arith.select(inq, fx.Int32(g), group_idx)
            tile_start = arith.select(inq, cum, tile_start)
            cum = nc; p2 = nx
        m_start = _buffer_load(go_rsrc, group_idx, vec_width=1, dtype=T.i32)
        local = t - tile_start
        block_n = local % n_blocks
        m_row = m_start + (local // n_blocks) * BLOCK_M
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        gemm_fp8_blockwise_tile(
            A_ADDR, B, C, ASC_ADDR, B_scale, lds,
            a_row_base=m_row, b_row_base=group_idx * fx.Int32(N) + block_n * BLOCK_N,
            col_base=block_n * BLOCK_N, m_bound=fx.Int32(m_bound_val), n_bound=c_n, group_idx=group_idx,
            K=K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, sa_stride=fx.Int32(m_bound_val), Nb=Nb,
            b_total_rows=fx.Int32(G * N), b_scale_groups=G, a_scale_row_major=True, a_addr_mode=True)

    @flyc.jit
    def launch(A_ADDR: fx.Int64, ASC_ADDR: fx.Int64, B, C, B_scale, GO, total_M: fx.Int32,
               c_n: fx.Int32, total_tiles: fx.Int32, stream: fx.Stream):
        k(A_ADDR, ASC_ADDR, B, C, B_scale, GO, total_M, c_n,
          value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(total_tiles, 1, 1), block=(512, 1, 1), stream=stream)
    return launch


def gemm_fp8_blockwise_grouped_addr_kernel(a_fp8, a_scale, b_fp8, b_scale, go, m_bound_val):
    """Test-only: same as grouped kernel but A + A_scale via raw i64 addr (a_addr_mode) and
    m_bound=m_bound_val (mimics mega). a_scale is [total_M,Kb] natural (row-major)."""
    total_M, K = a_fp8.shape
    G, N, K2 = b_fp8.shape
    n_blocks = (N + 255) // 256
    go_cpu = go.cpu()
    m_per = (go_cpu[1:] - go_cpu[:-1]).clamp(min=0)
    total_tiles = int((((m_per + 255) // 256) * n_blocks).sum().item())
    out = torch.empty((total_M, N), dtype=torch.bfloat16, device=a_fp8.device)
    a_i8 = a_fp8.contiguous().view(torch.int8).reshape(-1)   # keep refs alive for data_ptr()
    asc = a_scale.contiguous().reshape(-1)
    launch = _compile_grouped_blockwise_addr(G, K, N, int(m_bound_val))
    launch(a_i8.data_ptr(), asc.data_ptr(),
           _as_i8_flat(b_fp8), out.contiguous(), b_scale.contiguous().reshape(-1),
           go.to(torch.int32).contiguous(), total_M, N, total_tiles, torch.cuda.current_stream())
    return out


def gemm_fp8_blockwise_grouped_flydsl_kernel(a_fp8, a_scale, b_fp8, b_scale, go,
                                             a_scale_row_major=False):
    """a_fp8[total_M,K] E4M3, b_fp8[G,N,K] E4M3 (B_T per expert), b_scale[G,Nb,Kb] fp32,
    go[G+1] i32 (cumulative token offsets). Returns out[total_M,N] bf16.
    a_scale: [Kb,total_M] transposed (default) OR [total_M,Kb] natural (a_scale_row_major=True,
    the mega dispatch a2a layout)."""
    total_M, K = a_fp8.shape
    G, N, K2 = b_fp8.shape
    assert K == K2
    n_blocks = (N + 255) // 256
    go_cpu = go.cpu()
    m_per = (go_cpu[1:] - go_cpu[:-1]).clamp(min=0)
    total_tiles = int((((m_per + 255) // 256) * n_blocks).sum().item())
    out = torch.empty((total_M, N), dtype=torch.bfloat16, device=a_fp8.device)
    launch = _compile_grouped_blockwise(G, K, N, a_scale_row_major=a_scale_row_major)
    launch(_as_i8_flat(a_fp8), _as_i8_flat(b_fp8), out.contiguous(),
           a_scale.contiguous().reshape(-1), b_scale.contiguous().reshape(-1),
           go.to(torch.int32).contiguous(), total_M, N, total_tiles, torch.cuda.current_stream())
    return out


def _as_i8_flat(t):
    return t.contiguous().view(torch.int8).reshape(-1)


def gemm_fp8_blockwise_flydsl_kernel(a_fp8, a_scale, b_fp8, b_scale):
    """a_fp8[M,K] E4M3, a_scale[Kb,M] fp32 (transposed), b_fp8[N,K] E4M3 (B_T storage),
    b_scale[Nb,Kb] fp32. Returns out[M,N] bf16. NT: C = a @ b.T (blockwise-fp8 promotion)."""
    M, K = a_fp8.shape
    N, Kb2 = b_fp8.shape
    assert K == Kb2
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_fp8.device)
    launch = _compile_dense_blockwise(K)
    launch(_as_i8_flat(a_fp8), _as_i8_flat(b_fp8), out.contiguous(),
           a_scale.contiguous().reshape(-1), b_scale.contiguous().reshape(-1),
           M, N, torch.cuda.current_stream())
    return out


# ── Dense NN blockwise-fp8 GEMM: C[M,N] = A[M,K] @ B[K,N] (B transposed-loaded).
@functools.lru_cache(maxsize=128)
def _compile_dense_blockwise_nn(K: int, BLOCK_M: int = 256, BLOCK_N: int = 256, GROUP_M: int = 1,
                                waves_per_eu: int = 2, num_xcd: int = 8):
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_blockwise_nn(A, B, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32):
        n_blocks = ceildiv(c_n, BLOCK_N)
        Nb = ceildiv(c_n, 128)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        num_pid_m = ceildiv(c_m, BLOCK_M)
        pid = xcd_remap_pid(fx.block_idx.x, num_pid_m * n_blocks, num_xcd)
        num_pid_in_group = GROUP_M * n_blocks
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * GROUP_M
        remaining_m = num_pid_m - first_pid_m
        group_size_m = arith.select(remaining_m < GROUP_M, remaining_m, fx.Int32(GROUP_M))
        block_m = first_pid_m + (pid_in_group % group_size_m)
        block_n = pid_in_group // group_size_m
        gemm_fp8_blockwise_tile(
            A, B, C, A_scale, B_scale, lds,
            a_row_base=block_m * BLOCK_M,
            b_row_base=fx.Int32(0),               # unused for nn
            col_base=block_n * BLOCK_N,
            m_bound=c_m, n_bound=c_n, group_idx=fx.Int32(0),
            K=K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            sa_stride=c_m, Nb=Nb, b_total_rows=c_n, layout="nn",
        )

    @flyc.jit
    def launch(A, B, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32, stream: fx.Stream):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        kernel_blockwise_nn(A, B, C, A_scale, B_scale, c_m, c_n,
                            value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


def gemm_fp8_blockwise_nn_flydsl_kernel(a_fp8, a_scale, b_fp8, b_scale):
    """a_fp8[M,K] E4M3, a_scale[Kb,M] fp32 (transposed), b_fp8[K,N] E4M3, b_scale[Nb,Kb] fp32.
    Returns out[M,N] bf16. NN: C = a @ b (blockwise-fp8 promotion, B read transposed)."""
    M, K = a_fp8.shape
    K2, N = b_fp8.shape
    assert K == K2
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_fp8.device)
    launch = _compile_dense_blockwise_nn(K)
    launch(_as_i8_flat(a_fp8), _as_i8_flat(b_fp8), out.contiguous(),
           a_scale.contiguous().reshape(-1), b_scale.contiguous().reshape(-1),
           M, N, torch.cuda.current_stream())
    return out


# ── Dense TN blockwise-fp8 GEMM: C[M,N] = A[K,M]^T @ B[K,N] (both transposed-loaded). wgrad.
#    Col-wise scales (Triton grouped_gemm_fp8 recipe): A_scale[Kb,M], B_scale[Kb,N] fp32.
@functools.lru_cache(maxsize=128)
def _compile_dense_blockwise_tn(K: int, BLOCK_M: int = 256, BLOCK_N: int = 256, GROUP_M: int = 1,
                                waves_per_eu: int = 2, num_xcd: int = 8):
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_blockwise_tn(A, B, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32):
        n_blocks = ceildiv(c_n, BLOCK_N)
        Nb = ceildiv(c_n, 128)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        num_pid_m = ceildiv(c_m, BLOCK_M)
        pid = xcd_remap_pid(fx.block_idx.x, num_pid_m * n_blocks, num_xcd)
        num_pid_in_group = GROUP_M * n_blocks
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * GROUP_M
        remaining_m = num_pid_m - first_pid_m
        group_size_m = arith.select(remaining_m < GROUP_M, remaining_m, fx.Int32(GROUP_M))
        block_m = first_pid_m + (pid_in_group % group_size_m)
        block_n = pid_in_group // group_size_m
        gemm_fp8_blockwise_tile(
            A, B, C, A_scale, B_scale, lds,
            a_row_base=block_m * BLOCK_M,         # A[K,M] column base = output M-row base
            b_row_base=fx.Int32(0),               # unused for tn
            col_base=block_n * BLOCK_N,
            m_bound=c_m, n_bound=c_n, group_idx=fx.Int32(0),
            K=K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            sa_stride=c_m, Nb=Nb, b_total_rows=c_n, layout="tn",
        )

    @flyc.jit
    def launch(A, B, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32, stream: fx.Stream):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        kernel_blockwise_tn(A, B, C, A_scale, B_scale, c_m, c_n,
                            value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


def gemm_fp8_blockwise_tn_flydsl_kernel(a_fp8, a_scale, b_fp8, b_scale):
    """a_fp8[K,M] E4M3, a_scale[Kb,M] fp32 (col-wise), b_fp8[K,N] E4M3, b_scale[Kb,N] fp32
    (col-wise). Returns out[M,N] bf16. TN: C = a^T @ b (blockwise-fp8 promotion, both transposed
    loaded). Contraction over K (rows); this is the wgrad dW = grad^T @ act."""
    K, M = a_fp8.shape
    K2, N = b_fp8.shape
    assert K == K2
    out = torch.empty((M, N), dtype=torch.bfloat16, device=a_fp8.device)
    launch = _compile_dense_blockwise_tn(K)
    launch(_as_i8_flat(a_fp8), _as_i8_flat(b_fp8), out.contiguous(),
           a_scale.contiguous().reshape(-1), b_scale.contiguous().reshape(-1),
           M, N, torch.cuda.current_stream())
    return out
