###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 backward dW1 (tn wgrad) FUSED dispatch+GEMM kernel (single launch, multi-card a2a).

ASYMMETRIC backward dispatch (same as the nn L2-dgrad kernel): the dispatched operand -- here the
forward saved_x -- crosses XGMI as **bf16** (dispatch_bf16_tile, the exact path validated at world=8
in the bf16 mega), and is quantized to fp8 only at the GEMM boundary. But tn wgrad differs from nn
in two structural ways the fusion must handle:

  1. VARIABLE-K: the contraction is over the per-expert runtime token count, so the GEMM role is the
     variable-K blockwise col-wise tn tile (gemm_fp8_blockwise_tn_grouped._tn_tile_setup, single-card
     validated 45.9 dB), NOT the fixed-K nn tile.
  2. COL-WISE boundary quant: A_scale is per-hidden-column, amax over 128 CONTRACTION tokens (not
     nn's per-row amax over 128 channels). Each GEMM-role block, after the dispatch-flag gate,
     col-quantizes its own BLOCK_M hidden-column slice of the bf16 saved_x pool over ALL of the
     expert's tokens into an fp8 scratch + col-scale (the col_requant recipe, intra-block).

  dW1:  C[e][H, 2I] = saved_x[M,H]^T @ grad_l1[M,2I]   (contract M = tokens; per expert e).
        A = saved_x (OUT_M=H), col-quant'd inline;  B = grad_l1 (OUT_N=2I), pre-quant'd col-wise
        by swiglu-bwd + col_requant (sub-step 3).

Because quant->GEMM is intra-block (same CU/L1) the quant->GEMM boundary has NO cross-block L1
staleness (the class of bug that breaks world=1 self-a2a), so NO third global flag/sync tier is
needed -- the only cross-block a2a is the bf16 saved_x dispatch, whose dispatch_flag gate is
identical to the validated bf16/nn path. Redundant col-quant across the N-tiles of one hidden
block (and across the 8 threads that share a col-slot) writes byte-identical fp8 -> correct.

SCRATCH: the inline-quant fp8 A + col-scale are written to plain torch scratch tensors (passed in),
not the symm l2/scale regions. They never cross XGMI (only the bf16 saved_x does), so a torch
scratch is functionally identical to symm reuse and avoids adding an addr-mode path to the shared
tn G2SLoader/ScaleAf32 -- a memory optimization (symm reuse + a_addr_mode) is left for later.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    create_buffer_resource_from_addr,
)
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_kernel import make_fp8_shared_storage
from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_tn_grouped import _tn_tile_setup, _wgrad_k_body
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_bf16_kernel import _make_epoch_bump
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
_VEC = 4


def _clampf(v):
    return fmath.clampf(v, fx.Float32(-_SAT), fx.Float32(_SAT))


@functools.lru_cache(maxsize=64)
def _make_fp8_bwd_tn_kernel(
    hidden_size,           # H  (saved_x feature = OUT_M = tn output rows)
    out_features,          # 2I (grad_l1 feature = OUT_N = tn output cols)
    num_max_pool_tokens,
    BLOCK_M,               # tiles OUT_M = H
    BLOCK_N,               # tiles OUT_N = 2I
    num_dispatch_cu,
    num_comm,
    G_experts,
    num_ranks=8,
    num_experts=0,
    num_max_tokens_per_rank=0,
    num_topk=0,
):
    H = hidden_size
    N = out_features
    npt = num_max_pool_tokens
    assert H % BLOCK_M == 0 and N % BLOCK_N == 0
    assert H % 128 == 0 and N % 128 == 0
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    assert npt % 128 == 0
    N_BLOCKS_M = H // BLOCK_M
    N_BLOCKS_N = N // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
    total_mb = npt // 128
    COL_SLOTS = BLOCK_M // _VEC            # threads that cover one hidden BLOCK_M (col-quant)
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)
    f32v = fx.T.VectorType.get([_VEC], fx.T.f32())
    IRI = fx.Int32.ir_type

    @flyc.kernel(known_block_size=[_BLOCK_THREADS, 1, 1])
    def dispatch_grouped_gemm_fp8_bwd_tn_kernel(
        INPUT_TOKENS: fx.Tensor,      # bf16 saved_x viewed as i32 (H/2 i32 per row)
        EXPERT_SEND_DST_RANK: fx.Tensor,
        EXPERT_SEND_DST_ROW: fx.Tensor,
        EXPERT_SEND_COUNT: fx.Tensor,
        EXPERT_SEND_OFFSET: fx.Tensor,
        DISPATCHED_TOKEN_IDX: fx.Tensor,
        sym_buffer: SymBuffer,
        A_FP8_SCRATCH: fx.Tensor,     # col-quant'd saved_x scratch [npt, H] (int8 flat)
        A_SCALE_SCRATCH: fx.Tensor,   # A col-scale scratch [total_mb, H] f32
        GRAD_L1_FP8: fx.Tensor,       # grad_l1 col-wise fp8 [npt, N] (int8 flat)
        GRAD_L1_SCALE: fx.Tensor,     # grad_l1 col-scale [total_mb, N] f32
        OUTPUT: fx.Tensor,            # dW1 [G*H, N] bf16
        GROUP_OFFS: fx.Tensor,        # [G+1] i32 cumulative 256-padded token offsets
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
            has_scale=True,
        )
        dispatch_flag_base = workspace.get_dispatch_flag_ptr()
        pool_bf16_base = workspace.get_dispatch_token_pool_ptr()     # bf16 saved_x pool

        disp_parity_res = create_buffer_resource(DISP_PARITY, max_size=True)
        disp_expected_res = create_buffer_resource(DISP_EXPECTED, max_size=True)
        disp_parity = cast(
            buffer_load(disp_parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64()), fx.T.i32()
        )
        NPB = npt // BLOCK_M
        bank_offset = disp_parity * fx.Int32(NPB)
        expected_dispatch_i64 = buffer_load(disp_expected_res, disp_parity, vec_width=1, dtype=fx.T.i64())

        input_resource = create_buffer_resource(INPUT_TOKENS, max_size=True)
        esr = create_buffer_resource(EXPERT_SEND_DST_RANK, max_size=True)
        edr = create_buffer_resource(EXPERT_SEND_DST_ROW, max_size=True)
        ecr = create_buffer_resource(EXPERT_SEND_COUNT, max_size=True)
        eor = create_buffer_resource(EXPERT_SEND_OFFSET, max_size=True)
        dti = create_buffer_resource(DISPATCHED_TOKEN_IDX, max_size=True)
        go_res = create_buffer_resource(GROUP_OFFS, max_size=True)

        if block_index < comm_block_count:
            # ---- Tier 1: bf16 saved_x dispatch push (identical to bf16/nn dispatch) ----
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
            pid = block_index - comm_block_count
            if pid < fx.Int32(G_experts * TILES_PER_GROUP):
                group_idx = pid // fx.Int32(TILES_PER_GROUP)
                local = pid % fx.Int32(TILES_PER_GROUP)
                block_m = local // fx.Int32(N_BLOCKS_N)   # hidden (OUT_M) block
                block_n = local % fx.Int32(N_BLOCKS_N)    # 2I (OUT_N) block
                m_start = buffer_load(go_res, group_idx, vec_width=1, dtype=fx.T.i32())
                m_end = buffer_load(go_res, group_idx + fx.Int32(1), vec_width=1, dtype=fx.T.i32())
                blk = bank_offset + group_idx

                # ---- Tier 2a: dispatch-flag gate (skip empty experts: their flag never signals) ----
                if thread_index == fx.Int32(0):
                    if m_start < m_end:
                        spin_start = read_clock()
                        signal = ld(dispatch_flag_base, blk, scope="sys", dtype=fx.T.i64())
                        while signal != expected_dispatch_i64:
                            fx.rocdl.s_sleep(fx.Int32(2))
                            if spin_timed_out(spin_start):
                                fx.printf(
                                    "MEGA fp8 bwd-tn dispatch gate timeout: expert={} signal={} expected={}\n",
                                    group_idx, signal, expected_dispatch_i64,
                                )
                                spin_start = read_clock()
                            signal = ld(dispatch_flag_base, blk, scope="sys", dtype=fx.T.i64())
                fx.gpu.barrier()

                # ---- Tier 2b: inline COL-wise 128x1 quant of THIS block's BLOCK_M hidden cols
                # over ALL the expert's tokens -> fp8 scratch + col-scale (col_requant recipe).
                # col_slot owns _VEC contiguous hidden cols; the 8 threads sharing a col_slot write
                # byte-identical values (deterministic redundancy, no guard needed).
                pool_res = create_buffer_resource_from_addr(
                    pool_bf16_base, num_records_bytes=npt * H * 2
                )
                q_res = create_buffer_resource(A_FP8_SCRATCH, max_size=True)
                s_res = create_buffer_resource(A_SCALE_SCRATCH, max_size=True)
                col_slot = thread_index % fx.Int32(COL_SLOTS)
                col0 = block_m * fx.Int32(BLOCK_M) + col_slot * fx.Int32(_VEC)
                mb_start = m_start // fx.Int32(128)
                mb_end = m_end // fx.Int32(128)
                z = fx.Int32(0)
                for mb in range(mb_start, mb_end):
                    row0 = mb * fx.Int32(128)
                    amax = fx.arith.constant_vector(1e-8, f32v)
                    for t in range_constexpr(128):
                        vv = fx.arith.extf(
                            f32v, buffer_load(pool_res, (row0 + fx.Int32(t)) * fx.Int32(H) + col0,
                                              vec_width=_VEC, dtype=fx.T.bf16())
                        )
                        amax = fx.arith.maximumf(amax, fmath.absf(vv))
                    scale = fx.arith.divf(amax, fx.arith.constant_vector(_SAT, f32v))
                    inv = fx.arith.divf(fx.arith.constant_vector(_SAT, f32v), amax)
                    sv = Vec(scale)
                    s_idx = mb * fx.Int32(H) + col0
                    buffer_store(sv[0], s_res, s_idx)
                    buffer_store(sv[1], s_res, s_idx + fx.Int32(1))
                    buffer_store(sv[2], s_res, s_idx + fx.Int32(2))
                    buffer_store(sv[3], s_res, s_idx + fx.Int32(3))
                    for t in range_constexpr(128):
                        row = row0 + fx.Int32(t)
                        vv = fx.arith.extf(
                            f32v, buffer_load(pool_res, row * fx.Int32(H) + col0,
                                              vec_width=_VEC, dtype=fx.T.bf16())
                        )
                        qf = Vec(fx.arith.mulf(vv, inv))
                        w = fx.Int32(rocdl.cvt_pk_fp8_f32(IRI, _clampf(qf[0]), _clampf(qf[1]), z, 0))
                        w = fx.Int32(rocdl.cvt_pk_fp8_f32(IRI, _clampf(qf[2]), _clampf(qf[3]), w, 1))
                        buffer_store(w, q_res, row * fx.Int32(H) + col0, offset_is_bytes=True)
                fx.gpu.barrier()

                # ---- Tier 3: variable-K col-wise tn wgrad reading the fp8 scratch (intra-block) ----
                tile = _tn_tile_setup(
                    A_FP8_SCRATCH, GRAD_L1_FP8, OUTPUT, A_SCALE_SCRATCH, GRAD_L1_SCALE, lds,
                    group_idx=group_idx, block_m=block_m, block_n=block_n,
                    m_start=m_start, m_end=m_end,
                    OUT_M=H, OUT_N=N, G=G_experts, total_mb=total_mb,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                )
                (k_iters, mb_start2, mfma, a_g2s, b_g2s, a_s2r, b_s2r, a0_lds, a1_lds, b0_lds, b1_lds,
                 A0_off, A1_off, B0_off, B1_off, AM, BNs, N_LDS_ROUNDS, sca, scb, base_row, base_col,
                 LDS_BLOCK_M, LDS_BLOCK_N, N_TILES_A, N_TILES_B,
                 acc00, acc01, acc10, acc11) = tile.loop_args()
                for k in range(k_iters):
                    _wgrad_k_body(
                        k, mb_start2 + k, mfma, a_g2s, b_g2s, a_s2r, b_s2r,
                        a0_lds, a1_lds, b0_lds, b1_lds, A0_off, A1_off, B0_off, B1_off, AM, BNs,
                        N_LDS_ROUNDS, sca, scb, base_row, base_col, LDS_BLOCK_M, LDS_BLOCK_N,
                        N_TILES_A, N_TILES_B, acc00, acc01, acc10, acc11,
                    )
                tile.store()

    grid_size = num_dispatch_cu + G_experts * TILES_PER_GROUP
    return dispatch_grouped_gemm_fp8_bwd_tn_kernel, grid_size


@flyc.jit
def _compiled_fp8_bwd_tn(
    INPUT_TOKENS,
    EXPERT_SEND_DST_RANK,
    EXPERT_SEND_DST_ROW,
    EXPERT_SEND_COUNT,
    EXPERT_SEND_OFFSET,
    DISPATCHED_TOKEN_IDX,
    sym_buffer,
    A_FP8_SCRATCH,
    A_SCALE_SCRATCH,
    GRAD_L1_FP8,
    GRAD_L1_SCALE,
    OUTPUT,
    GROUP_OFFS,
    DISP_PARITY,
    DISP_EXPECTED,
    hidden_size: fx.Constexpr[int],
    out_features: fx.Constexpr[int],
    num_max_pool_tokens: fx.Constexpr[int],
    BLOCK_M: fx.Constexpr[int],
    BLOCK_N: fx.Constexpr[int],
    num_comm: fx.Constexpr[int],
    G_experts: fx.Constexpr[int],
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
    kernel, grid_size = _make_fp8_bwd_tn_kernel(
        hidden_size,
        out_features,
        num_max_pool_tokens,
        BLOCK_M,
        BLOCK_N,
        int(num_dispatch_cu),
        int(num_comm),
        int(G_experts),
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
        A_FP8_SCRATCH,
        A_SCALE_SCRATCH,
        GRAD_L1_FP8,
        GRAD_L1_SCALE,
        OUTPUT,
        GROUP_OFFS,
        DISP_PARITY,
        DISP_EXPECTED,
        value_attrs=make_value_attrs(2, 0, "512,512"),
    ).launch(grid=(int(num_dispatch_cu) if bool(dispatch_only) else grid_size, 1, 1),
             block=(_BLOCK_THREADS, 1, 1), stream=stream)


def dispatch_grouped_gemm_fp8_bwd_tn_flydsl_kernel(
    saved_x, grad_l1_fp8, grad_l1_scale, group_offs, handle,
    BM=256, BN=256, num_dispatch_cu=32, dispatch_only=False,
):
    """dW1 (tn wgrad) FUSED fp8 dispatch+GEMM. saved_x[T,H] bf16 (dispatched bf16 over XGMI, col-quant'd
    128x1 at the boundary), grad_l1_fp8[npt,2I] E4M3 col-wise + grad_l1_scale[npt//128,2I] f32
    (pre-quant'd, from swiglu-bwd + col_requant). group_offs[G+1] i32 cumulative 256-padded per-expert
    offsets (from handle[7]). `handle` from the forward dispatch prologue (same routing). Returns
    dW1[G*H, 2I] bf16. Uses the active persistent symm (built has_scale=True, TOKEN_DTYPE bf16)."""
    symm = get_symm_buffer_for_mega_moe()
    sym_buffer = symm.get_sym_buffer()
    (esdr, esdrow, escount, esoff, dti_h, tile_to_expert, _npe, _npep, num_tile_blocks, *_rest) = handle
    num_comm = esdr.numel()
    H = saved_x.shape[1]
    npt = int(symm.num_max_pool_tokens)
    N = grad_l1_fp8.shape[1]
    G = int(group_offs.numel() - 1)
    assert npt % 128 == 0
    out = torch.empty((G * H, N), dtype=torch.bfloat16, device=saved_x.device)
    a_fp8_scratch = torch.zeros((npt, H), dtype=FP8_DTYPE, device=saved_x.device)
    a_scale_scratch = torch.zeros((npt // 128, H), dtype=torch.float32, device=saved_x.device)

    x_i32 = saved_x.contiguous().view(torch.int32).view(-1)
    _compiled_fp8_bwd_tn(
        x_i32,
        esdr, esdrow, escount, esoff, dti_h,
        sym_buffer,
        # keep [npt,*] 2D (not flat): at real config npt*H / npt*N exceed 2^31, and flydsl packs a
        # flat tensor's numel as int32 (struct.error). 2D packs per-dim (each < 2^31); byte layout
        # identical + kernel uses byte-offset addressing, so this is transparent.
        a_fp8_scratch.view(torch.int8),
        a_scale_scratch.view(-1),
        grad_l1_fp8.contiguous().view(torch.int8),
        grad_l1_scale.contiguous().view(-1),
        out,
        group_offs.to(torch.int32).contiguous(),
        symm._disp_parity,
        symm._disp_expected,
        hidden_size=int(H),
        out_features=int(N),
        num_max_pool_tokens=int(npt),
        BLOCK_M=int(BM),
        BLOCK_N=int(BN),
        num_comm=int(num_comm),
        G_experts=int(G),
        num_ranks=int(symm.world),
        num_dispatch_cu=int(num_dispatch_cu),
        num_experts=int(symm.num_experts),
        num_max_tokens_per_rank=int(symm.num_max_tokens_per_rank),
        num_topk=int(symm.num_topk),
        dispatch_only=bool(dispatch_only),
        stream=torch.cuda.current_stream(),
    )
    return out, symm, handle
