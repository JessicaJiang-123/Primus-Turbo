###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 128-blockwise (fp32 scale) variant of the mega dispatch+GEMM1 fused kernel.

Mirrors dispatch_grouped_gemm_bf16_kernel's nt path but: (1) tokens dispatched as fp8
(hidden*1B) + per-token 1x128 fp32 scales via dispatch_fp8_tile; (2) GEMM-role reuses the
validated gemm_fp8_blockwise_tile, reading A from the fp8 pool (raw device addr, whole view)
and A_scale from the new dispatch_scale region (natural [npt,Kb] -> ScaleAf32Row), with the
weight fp8 + [G,Nb,Kb] block scale pre-quantized on the host. Everything else (prologue, epoch
barrier, symm skeleton, dispatch flags) is the untouched bf16 skeleton. Forward/nt only."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith, const_expr
from flydsl.expr.buffer_ops import buffer_load, create_buffer_resource
from flydsl.expr.typing import AddressSpace, PointerType

from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_kernel import (
    gemm_fp8_blockwise_tile,
    make_fp8_shared_storage,
)
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_bf16_kernel import _make_epoch_bump
from primus_turbo.flydsl.mega.dispatch_prologue_kernel import (
    dispatch_prologue_flydsl_kernel,
)
from primus_turbo.flydsl.mega.ep_intranode import _BLOCK_THREADS, dispatch_fp8_tile
from primus_turbo.flydsl.mega.prims import cast, ld, read_clock, spin_timed_out
from primus_turbo.flydsl.mega.symm_buffer import (
    TOKEN_DTYPE,
    SymBuffer,
    Workspace,
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.flydsl.utils.gemm_helper import make_value_attrs

FP8_DTYPE = torch.float8_e4m3fn
# unified fp8-mega symm: token buffers stay bf16-sized (bf16 combine), dispatch tokens are packed
# fp8 into the (bf16-sized) dispatch pool, and has_scale adds the per-token 1x128 fp32 scale region.


def _whole_view(base_i64, elems, ir_ty):
    """Whole-region global view from a raw device i64 base (mirror make_bf16_fp16_tile_tensor,
    fp8/f32). gemm_fp8_blockwise_tile / ScaleAf32Row rebase off this via extract_base_index."""
    ptr_ty = PointerType.get(elem_ty=ir_ty, address_space=AddressSpace.Global, alignment=16)
    return fx.make_view(fx.inttoptr(ptr_ty, base_i64), fx.make_layout(elems, 1))


@functools.lru_cache(maxsize=64)
def _make_fp8_kernel(
    out_features,
    hidden_size,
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
    n_blocks = N // BLOCK_N
    worst_case_tiles = npt // BLOCK_M
    NPB = npt // BLOCK_M
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[_BLOCK_THREADS, 1, 1])
    def dispatch_grouped_gemm_fp8_kernel(
        INPUT_TOKENS: fx.Tensor,
        INPUT_SCALE: fx.Tensor,
        EXPERT_SEND_DST_RANK: fx.Tensor,
        EXPERT_SEND_DST_ROW: fx.Tensor,
        EXPERT_SEND_COUNT: fx.Tensor,
        EXPERT_SEND_OFFSET: fx.Tensor,
        DISPATCHED_TOKEN_IDX: fx.Tensor,
        sym_buffer: SymBuffer,
        WEIGHTS: fx.Tensor,
        WEIGHT_SCALE: fx.Tensor,
        OUTPUT: fx.Tensor,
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
            token_dtype=TOKEN_DTYPE,
            has_scale=True,
        )
        dispatch_flag_base = workspace.get_dispatch_flag_ptr()
        dispatch_token_pool_base = workspace.get_dispatch_token_pool_ptr()
        dispatch_scale_base = workspace.get_dispatch_scale_ptr()

        disp_parity_res = create_buffer_resource(DISP_PARITY, max_size=True)
        disp_expected_res = create_buffer_resource(DISP_EXPECTED, max_size=True)
        disp_parity = cast(
            buffer_load(disp_parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64()), fx.T.i32()
        )
        bank_offset = disp_parity * fx.Int32(NPB)
        expected_dispatch_i64 = buffer_load(disp_expected_res, disp_parity, vec_width=1, dtype=fx.T.i64())

        input_resource = create_buffer_resource(INPUT_TOKENS, max_size=True)
        input_scale_resource = create_buffer_resource(INPUT_SCALE, max_size=True)
        esr = create_buffer_resource(EXPERT_SEND_DST_RANK, max_size=True)
        edr = create_buffer_resource(EXPERT_SEND_DST_ROW, max_size=True)
        ecr = create_buffer_resource(EXPERT_SEND_COUNT, max_size=True)
        eor = create_buffer_resource(EXPERT_SEND_OFFSET, max_size=True)
        dti = create_buffer_resource(DISPATCHED_TOKEN_IDX, max_size=True)
        group_resource = create_buffer_resource(TILE_TO_GROUP, max_size=True)
        num_tile_blocks_resource = create_buffer_resource(NUM_TILE_BLOCKS, max_size=True)

        if block_index < comm_block_count:
            local_task_count = (
                fx.Int32(num_comm) - block_index + comm_block_count - fx.Int32(1)
            ) // comm_block_count
            for task_iteration in range(local_task_count):
                dispatch_fp8_tile(
                    sym_buffer,
                    workspace,
                    thread_index=thread_index,
                    hidden_size=hidden_size,
                    input_res=input_resource,
                    input_scale_res=input_scale_resource,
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
                if thread_index == fx.Int32(0):
                    spin_start = read_clock()
                    signal = ld(dispatch_flag_base, blk, scope="sys", dtype=fx.T.i64())
                    while signal != expected_dispatch_i64:
                        fx.rocdl.s_sleep(fx.Int32(2))
                        if spin_timed_out(spin_start):
                            fx.printf(
                                "MEGA fp8 dispatch GEMM gate timeout: expert={} signal={} expected={}\n",
                                g_idx,
                                signal,
                                expected_dispatch_i64,
                            )
                            spin_start = read_clock()
                        signal = ld(dispatch_flag_base, blk, scope="sys", dtype=fx.T.i64())
                fx.gpu.barrier()

                # A + A_scale come straight from the fp8 pool / dispatch_scale raw device addrs
                # (a_addr_mode -> build buffers from the i64 base, no backing tensor).
                gemm_fp8_blockwise_tile(
                    dispatch_token_pool_base,
                    WEIGHTS,
                    OUTPUT,
                    dispatch_scale_base,
                    WEIGHT_SCALE,
                    lds,
                    a_row_base=block_m * fx.Int32(BLOCK_M),
                    b_row_base=g_idx * fx.Int32(N) + block_n * fx.Int32(BLOCK_N),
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
                )

    grid_size = num_dispatch_cu + worst_case_tiles * n_blocks
    return dispatch_grouped_gemm_fp8_kernel, grid_size


@flyc.jit
def _compiled_fp8(
    INPUT_TOKENS,
    INPUT_SCALE,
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
    kernel, grid_size = _make_fp8_kernel(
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
        INPUT_SCALE,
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


def dispatch_grouped_gemm_fp8_flydsl_kernel(
    x_fp8, x_scale, w1_fp8, w1_scale, group, topk_idx, topk_weights,
    BM=256, BN=256, GROUP_M=4, num_dispatch_cu=32, dispatch_only=False,
):
    """x_fp8[T,H] E4M3, x_scale[T,H//128] fp32 (natural), w1_fp8[G,N,H] E4M3 (B_T per expert),
    w1_scale[G,N//128,H//128] fp32. Returns (l1_out[npt,N] bf16, symm, handle). world=1 = self-a2a."""
    experts_per_rank = w1_fp8.shape[0]
    num_tokens, hidden = x_fp8.shape
    num_topk = topk_idx.shape[-1]
    symm = get_symm_buffer_for_mega_moe(
        group,
        num_experts=experts_per_rank * group.size(),
        num_max_tokens_per_rank=num_tokens,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=w1_fp8.shape[1] // 2,
        has_scale=True,
    )
    sym_buffer = symm.get_sym_buffer()
    handle = dispatch_prologue_flydsl_kernel(
        topk_idx.to(torch.int64),
        topk_weights,
        sym_buffer=sym_buffer,
        num_tokens=num_tokens,
        num_topk=num_topk,
        num_experts=symm.num_experts,
        num_ranks=symm.world,
        rank=symm.rank,
        experts_per_rank=experts_per_rank,
        block_m=BM,
        num_max_pool_tokens=symm.num_max_pool_tokens,
        hidden=symm.hidden,
        num_max_tokens_per_rank=symm.num_max_tokens_per_rank,
        has_scale=True,
    )
    handle = tuple(handle) + (symm.pool_src_slot.clone(),)  # handle[12] = pool_src_slot (for combine)
    (esdr, esdrow, escount, esoff, dti_h, tile_to_expert, _npe, _npep, num_tile_blocks, *_rest) = handle
    num_comm = esdr.numel()
    G, N, Kw = w1_fp8.shape
    assert Kw == hidden
    npt = int(symm.num_max_pool_tokens)
    out = torch.zeros((npt, N), dtype=torch.bfloat16, device=x_fp8.device)  # zeros: GEMM may leave unwritten pool rows (empty/partial-expert capacity gaps); backward col_requant/tn read them, so must be finite 0

    x_i32 = x_fp8.contiguous().view(torch.int32).view(-1)       # hidden bytes -> hidden//4 i32/row
    x_scale_flat = x_scale.contiguous().view(-1)
    weight_flat = w1_fp8.reshape(G * N, Kw).contiguous().view(torch.int8).view(-1)
    weight_scale_flat = w1_scale.contiguous().view(-1)

    _compiled_fp8(
        x_i32,
        x_scale_flat,
        esdr,
        esdrow,
        escount,
        esoff,
        dti_h,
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
