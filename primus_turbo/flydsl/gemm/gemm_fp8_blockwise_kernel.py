"""Standalone FlyDSL fp8 128-blockwise (fp32 scale) dense GEMM, NT layout.
Phase-1 non-pipelined version (correctness first; re-pipeline later).

Blockwise vs the per-tensor kernel (gemm_fp8_kernel.py): per 128-K block, MMA into a
FRESH zero fragment `part`, then `final += part * (sa*sb)` in fp32 (software promotion),
because gfx950 has no fp32-per-128 hardware scaled-MMA. A_scale is passed TRANSPOSED
[Kb, M] fp32 so a lane's 4 output rows are one vec4 load; B_scale is [Nb, Kb] fp32.
Golden: fp8_mega_golden.gemm_fp8_blockwise_eager (>=40 dB). Scale = amax/448 (dequant mult)."""

import functools
import torch

# isort: off
from primus_turbo.flydsl.utils.gemm_helper import (
    G2SLoader,
    Mfma16x16x128,
    S2RLoader,
    StoreCPerTensor,
    ceildiv,
    compute_global_swizzle,
    make_fp8_buffer_tensor_rebased,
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
from flydsl.expr.buffer_ops import buffer_load as _buffer_load, create_buffer_resource as _create_buf
# isort: on


class ScaleAf32:
    """A_scale [Kb, M] fp32 (transposed). Rows base_row + ti*16 + (lane//16)*4 + {0..3}
    (== StoreCPerTensor row_local) -> one contiguous vec4 load. Returns Vec[4] fp32."""

    def __init__(self, sa_tensor, M, Kb):
        self.M = M
        self.lane = fx.thread_idx.x % 64
        self.rsrc = _create_buf(sa_tensor, max_size=False, num_records_bytes=Kb * M * 4)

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


@functools.lru_cache(maxsize=128)
def _compile_dense_blockwise(K: int, BLOCK_M: int = 256, BLOCK_N: int = 256, GROUP_M: int = 1,
                             waves_per_eu: int = 2, num_xcd: int = 8):
    BLOCK_K = 128
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    assert K_ITERS >= 1
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorage:
        A_lds_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_blockwise_nt(A, B_T, C, A_scale, B_scale, c_m: fx.Int32, c_n: fx.Int32):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        n_blocks = ceildiv(c_n, BLOCK_N)
        Kb = K_ITERS
        Nb = ceildiv(c_n, 128)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a0_lds = lds.A_lds_0
        a1_lds = lds.A_lds_1
        b0_lds = lds.B_lds_0
        b1_lds = lds.B_lds_1

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4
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

        a_base = arith.index_cast(T.index, block_m * BLOCK_M) * arith.index(K)
        b_base = arith.index_cast(T.index, block_n * BLOCK_N) * arith.index(K)
        a_nrec = (arith.index_cast(T.index, c_m) - arith.index_cast(T.index, block_m * BLOCK_M)) * arith.index(K)
        b_nrec = (arith.index_cast(T.index, c_n) - arith.index_cast(T.index, block_n * BLOCK_N)) * arith.index(K)
        A0_off = 0
        A1_off = LDS_BLOCK_M * K
        B0_off = 0
        B1_off = LDS_BLOCK_N * K

        gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
        gB = make_fp8_buffer_tensor_rebased(B_T, F8_IR_t, b_base, b_nrec)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
        gl_off_b = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)

        mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
        a_s2r = S2RLoader(wave_m, N_TILES_A)
        b_s2r = S2RLoader(wave_n, N_TILES_B)
        store_c = StoreCPerTensor(None, None, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B, fx.BFloat16)

        sca = ScaleAf32(A_scale, c_m, Kb)
        scb = ScaleBf32(B_scale, Nb, Kb)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        wave_n_offset = wave_n * (N_TILES_B * 16)
        base_row = block_m * BLOCK_M + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset

        c00 = [mfma.zero_value] * N_ACCUMS
        c01 = [mfma.zero_value] * N_ACCUMS
        c10 = [mfma.zero_value] * N_ACCUMS
        c11 = [mfma.zero_value] * N_ACCUMS

        for k in range_constexpr(K_ITERS):
            rocdl.s_barrier()  # protect LDS from previous iter's reads
            b_g2s.load(b0_lds, B0_off + k * BLOCK_K)
            a_g2s.load(a0_lds, A0_off + k * BLOCK_K)
            b_g2s.load(b1_lds, B1_off + k * BLOCK_K)
            a_g2s.load(a1_lds, A1_off + k * BLOCK_K)
            wait_barrier(0)
            rocdl.s_barrier()

            a0 = a_s2r.load(a0_lds)
            a1 = a_s2r.load(a1_lds)
            b0 = b_s2r.load(b0_lds)
            b1 = b_s2r.load(b1_lds)
            if K_TAIL != 0 and k == K_ITERS - 1:
                a0 = mask_a_tail(a0, lane_id, K_TAIL)
                a1 = mask_a_tail(a1, lane_id, K_TAIL)

            # quadrant 00 (rows base_row, cols base_col); reuse `p` per quadrant (reg pressure)
            p = mfma.call(a0, b0, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col, tj, k)
                    ix = mfma.idx(ti, tj)
                    c00[ix] = c00[ix] + p[ix] * (sa * sb)
            # quadrant 01 (rows base_row, cols base_col + LDS_BLOCK_N)
            p = mfma.call(a0, b1, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col + LDS_BLOCK_N, tj, k)
                    ix = mfma.idx(ti, tj)
                    c01[ix] = c01[ix] + p[ix] * (sa * sb)
            # quadrant 10 (rows base_row + LDS_BLOCK_M, cols base_col)
            p = mfma.call(a1, b0, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row + LDS_BLOCK_M, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col, tj, k)
                    ix = mfma.idx(ti, tj)
                    c10[ix] = c10[ix] + p[ix] * (sa * sb)
            # quadrant 11 (rows base_row + LDS_BLOCK_M, cols base_col + LDS_BLOCK_N)
            p = mfma.call(a1, b1, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row + LDS_BLOCK_M, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col + LDS_BLOCK_N, tj, k)
                    ix = mfma.idx(ti, tj)
                    c11[ix] = c11[ix] + p[ix] * (sa * sb)

        store_c.store(c00, base_row, base_col)
        store_c.store(c01, base_row, base_col + LDS_BLOCK_N)
        store_c.store(c10, base_row + LDS_BLOCK_M, base_col)
        store_c.store(c11, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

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
                               waves_per_eu: int = 2):
    BLOCK_K = 128
    assert N % BLOCK_N == 0
    K_ITERS = (K + BLOCK_K - 1) // BLOCK_K
    K_TAIL = K % BLOCK_K
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K
    n_blocks = N // BLOCK_N
    Kb = K_ITERS
    Nb = (N + 127) // 128

    @fx.struct
    class SharedStorage:
        A_lds_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_blockwise(A, B, C, A_scale, B_scale, GO, total_M: fx.Int32, c_n: fx.Int32):
        F8_IR_t = fx.Float8E4M3FN.ir_type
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
        a0_lds = lds.A_lds_0
        a1_lds = lds.A_lds_1
        b0_lds = lds.B_lds_0
        b1_lds = lds.B_lds_1
        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4

        # A [total_M, K]: rows m_row..; B [G, N, K]: expert group_idx, N-block block_n.
        a_base = arith.index_cast(T.index, m_row) * arith.index(K)
        b_row = arith.index_cast(T.index, group_idx) * arith.index(N) + arith.index_cast(T.index, block_n * BLOCK_N)
        b_base = b_row * arith.index(K)
        a_nrec = (arith.index_cast(T.index, total_M) - arith.index_cast(T.index, m_row)) * arith.index(K)
        b_nrec = (arith.index(G * N) - b_row) * arith.index(K)
        A0_off = 0
        A1_off = LDS_BLOCK_M * K
        B0_off = 0
        B1_off = LDS_BLOCK_N * K

        gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
        gB = make_fp8_buffer_tensor_rebased(B, F8_IR_t, b_base, b_nrec)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
        gl_off_b = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)

        mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
        a_s2r = S2RLoader(wave_m, N_TILES_A)
        b_s2r = S2RLoader(wave_n, N_TILES_B)
        store_c = StoreCPerTensor(None, None, C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, fx.BFloat16)

        sca = ScaleAf32(A_scale, total_M, Kb)
        scb = ScaleBf32(B_scale, Nb, Kb, G)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        wave_n_offset = wave_n * (N_TILES_B * 16)
        base_row = m_row + wave_m_offset
        base_col = block_n * BLOCK_N + wave_n_offset

        c00 = [mfma.zero_value] * N_ACCUMS
        c01 = [mfma.zero_value] * N_ACCUMS
        c10 = [mfma.zero_value] * N_ACCUMS
        c11 = [mfma.zero_value] * N_ACCUMS

        for k in range_constexpr(K_ITERS):
            rocdl.s_barrier()
            b_g2s.load(b0_lds, B0_off + k * BLOCK_K)
            a_g2s.load(a0_lds, A0_off + k * BLOCK_K)
            b_g2s.load(b1_lds, B1_off + k * BLOCK_K)
            a_g2s.load(a1_lds, A1_off + k * BLOCK_K)
            wait_barrier(0)
            rocdl.s_barrier()
            a0 = a_s2r.load(a0_lds)
            a1 = a_s2r.load(a1_lds)
            b0 = b_s2r.load(b0_lds)
            b1 = b_s2r.load(b1_lds)
            if K_TAIL != 0 and k == K_ITERS - 1:
                a0 = mask_a_tail(a0, lane_id, K_TAIL)
                a1 = mask_a_tail(a1, lane_id, K_TAIL)

            p = mfma.call(a0, b0, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col, tj, k, group_idx)
                    ix = mfma.idx(ti, tj)
                    c00[ix] = c00[ix] + p[ix] * (sa * sb)
            p = mfma.call(a0, b1, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col + LDS_BLOCK_N, tj, k, group_idx)
                    ix = mfma.idx(ti, tj)
                    c01[ix] = c01[ix] + p[ix] * (sa * sb)
            p = mfma.call(a1, b0, [mfma.zero_value] * N_ACCUMS)
            for ti in range_constexpr(N_TILES_A):
                sa = sca.load(base_row + LDS_BLOCK_M, ti, k)
                for tj in range_constexpr(N_TILES_B):
                    sb = scb.load(base_col, tj, k, group_idx)
                    ix = mfma.idx(ti, tj)
                    c10[ix] = c10[ix] + p[ix] * (sa * sb)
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

    @flyc.jit
    def launch(A, B, C, A_scale, B_scale, GO, total_M: fx.Int32, c_n: fx.Int32,
               total_tiles: fx.Int32, stream: fx.Stream):
        kernel_grouped_blockwise(A, B, C, A_scale, B_scale, GO, total_M, c_n,
                                 value_attrs=make_value_attrs(waves_per_eu, 0, "512,512")).launch(
            grid=(total_tiles, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


def gemm_fp8_blockwise_grouped_flydsl_kernel(a_fp8, a_scale, b_fp8, b_scale, go):
    """a_fp8[total_M,K] E4M3, a_scale[Kb,total_M] fp32, b_fp8[G,N,K] E4M3 (B_T per expert),
    b_scale[G,Nb,Kb] fp32, go[G+1] i32 (cumulative token offsets). Returns out[total_M,N] bf16."""
    total_M, K = a_fp8.shape
    G, N, K2 = b_fp8.shape
    assert K == K2
    n_blocks = (N + 255) // 256
    go_cpu = go.cpu()
    m_per = (go_cpu[1:] - go_cpu[:-1]).clamp(min=0)
    total_tiles = int((((m_per + 255) // 256) * n_blocks).sum().item())
    out = torch.empty((total_M, N), dtype=torch.bfloat16, device=a_fp8.device)
    launch = _compile_grouped_blockwise(G, K, N)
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
