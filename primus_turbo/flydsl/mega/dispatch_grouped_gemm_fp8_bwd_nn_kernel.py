###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 backward L2-dgrad (nn) FUSED dispatch+GEMM kernel (single launch, multi-card a2a).

ASYMMETRIC backward dispatch: the dispatched operand dy crosses XGMI as **bf16**
(dispatch_bf16_tile -- the exact path already validated at world=8 in the bf16 mega), and is
quantized to fp8 ROW-wise 1x128 only at the GEMM boundary. The quant is folded INTO the GEMM
role, intra-block: after a GEMM tile passes the dispatch-flag gate, its own 512 threads quantize
their BLOCK_M rows of the bf16 pool into an fp8 scratch region (reusing the bf16 l2_token_buffer
region) + the dispatch_scale region, then run gemm_fp8_blockwise_tile(layout="nn").

Because quant->GEMM is intra-block (same CU/L1), there is NO producer/consumer L1 staleness across
the quant->GEMM boundary (the class of bug that breaks world=1 self-a2a), and NO third global
flag/sync tier is needed: the only cross-block a2a is the bf16 dispatch, whose dispatch_flag gate
is identical to the validated bf16/forward path. Redundant quant across the N-tiles of one M-block
writes byte-identical fp8 (deterministic) -> correct, just extra bandwidth.

  nn L2-dgrad:  grad_swiglu[M,I] = dy[M,H] @ w2[H,I]   (contract H); per expert g, B = w2[g][H,I].
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch
from flydsl.expr import arith
from flydsl.expr.arith import ArithValue
from flydsl.expr.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    create_buffer_resource_from_addr,
)
from flydsl.expr import rocdl
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_kernel import (
    gemm_fp8_blockwise_tile,
    make_fp8_shared_storage,
)
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_bf16_kernel import _make_epoch_bump
from primus_turbo.flydsl.mega.dispatch_prologue_kernel import (
    dispatch_prologue_flydsl_kernel,
)
from primus_turbo.flydsl.mega.ep_intranode import _BLOCK_THREADS, dispatch_bf16_tile
from primus_turbo.flydsl.mega.prims import cast, ld, read_clock, spin_timed_out
from primus_turbo.flydsl.mega.symm_buffer import (
    TOKEN_DTYPE,
    SymBuffer,
    Workspace,
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.flydsl.utils.gemm_helper import make_value_attrs

FP8_DTYPE = torch.float8_e4m3fn
_SAT = 448.0


def _clampf(v):
    return fmath.clampf(v, fx.Float32(-_SAT), fx.Float32(_SAT))


@functools.lru_cache(maxsize=64)
def _make_fp8_bwd_nn_kernel(
    out_features,          # I (nn output cols)
    hidden_size,           # H (contraction; dy/w2 K)
    num_max_pool_tokens,
    BLOCK_M,
    BLOCK_N,
    num_dispatch_cu,
    num_comm,
    G_experts,
    GROUP_M=1,
    num_ranks=8,
    num_experts=0,
    num_max_tokens_per_rank=0,
    num_topk=0,
):
    K = hidden_size
    N = out_features
    Kb = K // 128
    Nb = N // 128
    npt = num_max_pool_tokens
    assert N % BLOCK_N == 0
    assert K % 128 == 0
    n_blocks = N // BLOCK_N
    worst_case_tiles = npt // BLOCK_M
    NPB = npt // BLOCK_M
    # inline row-quant geometry: 512 threads = 32 groups of 16 lanes; one group quants one
    # (row, 128-block) pair per iteration. BLOCK_M * Kb pairs, 32 per iter.
    QUANT_PAIRS = BLOCK_M * Kb
    assert QUANT_PAIRS % 32 == 0
    QUANT_ITERS = QUANT_PAIRS // 32
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)
    f32v8 = fx.T.VectorType.get([8], fx.T.f32())
    IRI = fx.Int32.ir_type

    @flyc.kernel(known_block_size=[_BLOCK_THREADS, 1, 1])
    def dispatch_grouped_gemm_fp8_bwd_nn_kernel(
        INPUT_TOKENS: fx.Tensor,      # bf16 dy viewed as i32 (hidden/2 i32 per row)
        EXPERT_SEND_DST_RANK: fx.Tensor,
        EXPERT_SEND_DST_ROW: fx.Tensor,
        EXPERT_SEND_COUNT: fx.Tensor,
        EXPERT_SEND_OFFSET: fx.Tensor,
        DISPATCHED_TOKEN_IDX: fx.Tensor,
        sym_buffer: SymBuffer,
        WEIGHTS: fx.Tensor,           # w2 fp8 [G*K, N] (int8 flat)
        WEIGHT_SCALE: fx.Tensor,      # w2 scale [G, Nb, Kb] f32
        OUTPUT: fx.Tensor,            # grad_swiglu [npt, N] bf16
        TILE_TO_GROUP: fx.Tensor,
        NUM_TILE_BLOCKS: fx.Tensor,
        c_n: fx.Int32,
        DISP_PARITY: fx.Tensor,
        DISP_EXPECTED: fx.Tensor,
    ):
        thread_index = fx.thread_idx.x
        block_index, _b, _c = fx.block_idx
        comm_block_count = fx.Int32(num_dispatch_cu)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        workspace = Workspace(
            sym_buffer.get_base_ptr(),
            num_ranks,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden_size,
            token_dtype=TOKEN_DTYPE,   # bf16 pool
            has_scale=True,            # dispatch_scale region present
        )
        dispatch_flag_base = workspace.get_dispatch_flag_ptr()
        pool_bf16_base = workspace.get_dispatch_token_pool_ptr()     # bf16 dy pool
        fp8_scratch_base = workspace.get_l2_token_buffer_ptr()       # reuse l2 region as fp8 scratch
        scale_base = workspace.get_dispatch_scale_ptr()             # per-token 1x128 scale

        disp_parity_res = create_buffer_resource(DISP_PARITY, max_size=True)
        disp_expected_res = create_buffer_resource(DISP_EXPECTED, max_size=True)
        disp_parity = cast(
            buffer_load(disp_parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64()), fx.T.i32()
        )
        bank_offset = disp_parity * fx.Int32(NPB)
        expected_dispatch_i64 = buffer_load(disp_expected_res, disp_parity, vec_width=1, dtype=fx.T.i64())

        input_resource = create_buffer_resource(INPUT_TOKENS, max_size=True)
        esr = create_buffer_resource(EXPERT_SEND_DST_RANK, max_size=True)
        edr = create_buffer_resource(EXPERT_SEND_DST_ROW, max_size=True)
        ecr = create_buffer_resource(EXPERT_SEND_COUNT, max_size=True)
        eor = create_buffer_resource(EXPERT_SEND_OFFSET, max_size=True)
        dti = create_buffer_resource(DISPATCHED_TOKEN_IDX, max_size=True)
        group_resource = create_buffer_resource(TILE_TO_GROUP, max_size=True)
        num_tile_blocks_resource = create_buffer_resource(NUM_TILE_BLOCKS, max_size=True)

        if block_index < comm_block_count:
            # ---- Tier 1: bf16 dispatch push (identical to bf16/forward dispatch) ----
            local_task_count = (
                fx.Int32(num_comm) - block_index + comm_block_count - fx.Int32(1)
            ) // comm_block_count
            for task_iteration in range(local_task_count):
                dispatch_bf16_tile(
                    sym_buffer,
                    workspace,
                    thread_index=thread_index,
                    hidden_size=hidden_size,
                    input_res=input_resource,
                    expert_send_dst_rank_res=esr,
                    expert_send_dst_row_res=edr,
                    expert_send_count_res=ecr,
                    expert_send_offset_res=eor,
                    dispatched_token_idx_res=dti,
                    task_index=block_index + task_iteration * comm_block_count,
                    signal=True,
                    disp_parity=disp_parity,
                    num_ranks=num_ranks,
                )
        else:
            tile_index = block_index - comm_block_count
            real_tiles = buffer_load(num_tile_blocks_resource, fx.Int32(0), vec_width=1, dtype=fx.T.i32())
            real_grid = real_tiles * fx.Int32(n_blocks)
            if tile_index < real_grid:
                num_pid_in_group = fx.Int32(GROUP_M * n_blocks)
                group_id = tile_index // num_pid_in_group
                pid_in_group = tile_index % num_pid_in_group
                first_pid_m = group_id * fx.Int32(GROUP_M)
                remaining_m = real_tiles - first_pid_m
                group_size_m = arith.select(remaining_m < fx.Int32(GROUP_M), remaining_m, fx.Int32(GROUP_M))
                block_m = first_pid_m + (pid_in_group % group_size_m)
                block_n = pid_in_group // group_size_m
                g_idx = buffer_load(group_resource, block_m, vec_width=1, dtype=fx.T.i32())
                blk = bank_offset + g_idx
                # ---- Tier 2a: dispatch-flag gate (bf16 tokens delivered for this expert) ----
                if thread_index == fx.Int32(0):
                    spin_start = read_clock()
                    signal = ld(dispatch_flag_base, blk, scope="sys", dtype=fx.T.i64())
                    while signal != expected_dispatch_i64:
                        fx.rocdl.s_sleep(fx.Int32(2))
                        if spin_timed_out(spin_start):
                            fx.printf(
                                "MEGA fp8 bwd-nn dispatch gate timeout: expert={} signal={} expected={}\n",
                                g_idx,
                                signal,
                                expected_dispatch_i64,
                            )
                            spin_start = read_clock()
                        signal = ld(dispatch_flag_base, blk, scope="sys", dtype=fx.T.i64())
                fx.gpu.barrier()

                # ---- Tier 2b: inline ROW-wise 1x128 quant of THIS block's BLOCK_M rows ----
                # 512 threads -> 32 groups of 16 lanes; each group quants one (row,128-block) pair
                # per iter. Writes fp8 -> fp8_scratch region + scale -> dispatch_scale region.
                pool_res = create_buffer_resource_from_addr(
                    pool_bf16_base, num_records_bytes=npt * K * 2
                )
                q_res = create_buffer_resource_from_addr(
                    fp8_scratch_base, num_records_bytes=npt * K * 1
                )
                s_res = create_buffer_resource_from_addr(
                    scale_base, num_records_bytes=npt * Kb * 4
                )
                lane_in_group = thread_index % fx.Int32(16)
                q_group = thread_index // fx.Int32(16)
                m_base = block_m * fx.Int32(BLOCK_M)
                for it in range(QUANT_ITERS):
                    pair = fx.Int32(it * 32) + q_group
                    row = pair // fx.Int32(Kb)
                    kb = pair % fx.Int32(Kb)
                    grow = m_base + row
                    col = kb * fx.Int32(128) + lane_in_group * fx.Int32(8)
                    elem = grow * fx.Int32(K) + col
                    v = fx.arith.extf(
                        f32v8, buffer_load(pool_res, elem, vec_width=8, dtype=fx.T.bf16())
                    )
                    vv = Vec(v)
                    amax = fmath.absf(vv).reduce("max")
                    for kk in (1, 2, 4, 8):
                        other = ArithValue(amax.shuffle_xor(fx.Int32(kk), 64))
                        amax = (amax > other).select(amax, other)
                    amax = (amax > fx.Float32(1e-8)).select(amax, fx.Float32(1e-8))
                    scale = amax / fx.Float32(_SAT)
                    inv = fx.Float32(_SAT) / amax
                    qf = vv * inv
                    z = fx.Int32(0)
                    w0 = fx.Int32(rocdl.cvt_pk_fp8_f32(IRI, _clampf(qf[0]), _clampf(qf[1]), z, 0))
                    w0 = fx.Int32(rocdl.cvt_pk_fp8_f32(IRI, _clampf(qf[2]), _clampf(qf[3]), w0, 1))
                    w1 = fx.Int32(rocdl.cvt_pk_fp8_f32(IRI, _clampf(qf[4]), _clampf(qf[5]), z, 0))
                    w1 = fx.Int32(rocdl.cvt_pk_fp8_f32(IRI, _clampf(qf[6]), _clampf(qf[7]), w1, 1))
                    buffer_store(w0, q_res, elem, offset_is_bytes=True)
                    buffer_store(w1, q_res, elem + fx.Int32(4), offset_is_bytes=True)
                    if lane_in_group == fx.Int32(0):
                        buffer_store(scale, s_res, grow * fx.Int32(Kb) + kb)
                fx.gpu.barrier()

                # ---- Tier 3: fp8 nn GEMM reading the fp8 scratch + scale (intra-block, no stale) ----
                gemm_fp8_blockwise_tile(
                    fp8_scratch_base,
                    WEIGHTS,
                    OUTPUT,
                    scale_base,
                    WEIGHT_SCALE,
                    lds,
                    a_row_base=block_m * fx.Int32(BLOCK_M),
                    b_row_base=fx.Int32(0),
                    col_base=block_n * fx.Int32(BLOCK_N),
                    m_bound=fx.Int32(npt),
                    n_bound=c_n,
                    group_idx=g_idx,
                    K=K,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    sa_stride=fx.Int32(npt),
                    Nb=Nb,
                    b_total_rows=fx.Int32(G_experts * N),
                    b_scale_groups=G_experts,
                    a_scale_row_major=True,
                    a_addr_mode=True,
                    layout="nn",
                )

    grid_size = num_dispatch_cu + worst_case_tiles * n_blocks
    return dispatch_grouped_gemm_fp8_bwd_nn_kernel, grid_size


@flyc.jit
def _compiled_fp8_bwd_nn(
    INPUT_TOKENS,
    EXPERT_SEND_DST_RANK,
    EXPERT_SEND_DST_ROW,
    EXPERT_SEND_COUNT,
    EXPERT_SEND_OFFSET,
    DISPATCHED_TOKEN_IDX,
    sym_buffer,
    WEIGHTS,
    WEIGHT_SCALE,
    OUTPUT,
    TILE_TO_GROUP,
    NUM_TILE_BLOCKS,
    c_n: int,
    DISP_PARITY,
    DISP_EXPECTED,
    out_features: fx.Constexpr[int],
    hidden_size: fx.Constexpr[int],
    num_max_pool_tokens: fx.Constexpr[int],
    BLOCK_M: fx.Constexpr[int],
    BLOCK_N: fx.Constexpr[int],
    num_comm: fx.Constexpr[int],
    G_experts: fx.Constexpr[int],
    GROUP_M: fx.Constexpr[int],
    num_ranks: fx.Constexpr[int],
    num_dispatch_cu: fx.Constexpr[int],
    num_experts: fx.Constexpr[int],
    num_max_tokens_per_rank: fx.Constexpr[int],
    num_topk: fx.Constexpr[int],
    dispatch_only: fx.Constexpr[bool] = False,
    stream: fx.Stream = None,
):
    _make_epoch_bump(int(num_ranks))(DISP_PARITY, DISP_EXPECTED).launch(
        grid=(1, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream
    )
    kernel, grid_size = _make_fp8_bwd_nn_kernel(
        out_features,
        hidden_size,
        num_max_pool_tokens,
        BLOCK_M,
        BLOCK_N,
        int(num_dispatch_cu),
        int(num_comm),
        int(G_experts),
        GROUP_M=int(GROUP_M),
        num_ranks=int(num_ranks),
        num_experts=int(num_experts),
        num_max_tokens_per_rank=int(num_max_tokens_per_rank),
        num_topk=int(num_topk),
    )
    kernel(
        INPUT_TOKENS,
        EXPERT_SEND_DST_RANK,
        EXPERT_SEND_DST_ROW,
        EXPERT_SEND_COUNT,
        EXPERT_SEND_OFFSET,
        DISPATCHED_TOKEN_IDX,
        sym_buffer,
        WEIGHTS,
        WEIGHT_SCALE,
        OUTPUT,
        TILE_TO_GROUP,
        NUM_TILE_BLOCKS,
        c_n,
        DISP_PARITY,
        DISP_EXPECTED,
        value_attrs=make_value_attrs(2, 0, "512,512"),
    ).launch(grid=(int(num_dispatch_cu) if bool(dispatch_only) else grid_size, 1, 1),
             block=(_BLOCK_THREADS, 1, 1), stream=stream)


def dispatch_grouped_gemm_fp8_bwd_nn_flydsl_kernel(
    dy, w2_fp8, w2_scale, group, handle,
    BM=256, BN=256, GROUP_M=4, num_dispatch_cu=32, dispatch_only=False,
):
    """L2-dgrad (nn) FUSED fp8 dispatch+GEMM. dy[T,H] bf16 (dispatched bf16 over XGMI, quantized
    row-wise 1x128 at the boundary), w2_fp8[G,H,I] E4M3 (=[G,K,N]), w2_scale[G,I//128,H//128]=[G,Nb,Kb]
    f32. `handle` from the forward dispatch prologue (same routing). Returns grad_swiglu[npt,I] bf16.
    Uses the active persistent symm (must be built has_scale=True, TOKEN_DTYPE bf16)."""
    symm = get_symm_buffer_for_mega_moe()   # active persistent symm
    sym_buffer = symm.get_sym_buffer()
    (esdr, esdrow, escount, esoff, dti_h, tile_to_expert, _npe, _npep, num_tile_blocks, *_rest) = handle
    num_comm = esdr.numel()
    G, Kw, N = w2_fp8.shape           # [G, H, I]
    hidden = dy.shape[1]
    assert Kw == hidden, f"w2 K={Kw} != dy H={hidden}"
    npt = int(symm.num_max_pool_tokens)
    out = torch.zeros((npt, N), dtype=torch.bfloat16, device=dy.device)  # zeros: GEMM may leave unwritten pool rows (empty/partial-expert capacity gaps); backward col_requant/tn read them, so must be finite 0

    dy_i32 = dy.contiguous().view(torch.int32).view(-1)
    weight_flat = w2_fp8.reshape(G * Kw, N).contiguous().view(torch.int8).view(-1)
    weight_scale_flat = w2_scale.contiguous().view(-1)

    _compiled_fp8_bwd_nn(
        dy_i32,
        esdr, esdrow, escount, esoff, dti_h,
        sym_buffer,
        weight_flat,
        weight_scale_flat,
        out,
        tile_to_expert,
        num_tile_blocks,
        N,
        symm._disp_parity,
        symm._disp_expected,
        out_features=int(N),
        hidden_size=int(hidden),
        num_max_pool_tokens=int(npt),
        BLOCK_M=int(BM),
        BLOCK_N=int(BN),
        num_comm=int(num_comm),
        G_experts=int(G),
        GROUP_M=int(GROUP_M),
        num_ranks=int(symm.world),
        num_dispatch_cu=int(num_dispatch_cu),
        num_experts=int(symm.num_experts),
        num_max_tokens_per_rank=int(symm.num_max_tokens_per_rank),
        num_topk=int(symm.num_topk),
        dispatch_only=bool(dispatch_only),
        stream=torch.cuda.current_stream(),
    )
    return out, symm, handle
