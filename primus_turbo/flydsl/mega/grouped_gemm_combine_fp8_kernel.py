###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""fp8 128-blockwise variant of the mega combine+GEMM2 kernel (launch-3), nt/forward only.

Mirrors grouped_gemm_combine_bf16_kernel but the GEMM role runs GEMM2 (down-proj) as fp8
blockwise: A = swiglu-fp8 activation pool (plain tensor) + its 1x128 scale, B = w2 fp8 + block
scale, output BF16 written to the l2 token buffer. The combine role is the bf16
combine_bf16_tile UNCHANGED (bf16 a2a; no fp8, no combine scale region). Unified symm layout
(token_dtype=bf16 + has_scale) makes the l2/combine offsets match the dispatch+GEMM1 kernel."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.buffer_ops import buffer_load, buffer_store, create_buffer_resource, create_buffer_resource_from_addr

from primus_turbo.flydsl.gemm.gemm_fp8_blockwise_kernel import (
    gemm_fp8_blockwise_tile,
    make_fp8_shared_storage,
)
from primus_turbo.flydsl.mega.ep_intranode import combine_bf16_tile, topk_reduce_bf16_tile
from primus_turbo.flydsl.mega.prims import atomic_add, cast, l2_invalidate, ld, read_clock, spin_timed_out
from primus_turbo.flydsl.mega.symm_buffer import (
    TOKEN_DTYPE,
    SymBuffer,
    Workspace,
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.flydsl.utils.gemm_helper import make_bf16_fp16_tile_tensor, make_value_attrs

_WARP = 64
_BLOCK_THREADS = 512
_PVEC = 8
_NUM_WARPS = _BLOCK_THREADS // _WARP


def _make_grouped_gemm_combine_fp8(
    out_features,       # GEMM2 output width = model hidden
    hidden_size,        # GEMM2 contraction K = intermediate I
    num_max_pool_tokens,
    BLOCK_M,
    BLOCK_N,
    num_combine_cu,
    num_reduce_cu,
    num_combine_slots,
    topk,
    num_experts,
    rank,
    num_ranks=0,
    num_max_tokens_per_rank=0,
    apply_weights=False,
    with_gate=False,
    layout="nt",
):
    K = hidden_size
    assert out_features % BLOCK_N == 0
    assert num_max_pool_tokens % BLOCK_M == 0
    assert K % 128 == 0 and out_features % 128 == 0
    SharedStorage = make_fp8_shared_storage(BLOCK_M, BLOCK_N)
    n_blocks = out_features // BLOCK_N
    worst_case_tiles = num_max_pool_tokens // BLOCK_M
    comb_records = num_combine_slots * out_features * 2
    gate_records = num_combine_slots * 4
    gemm_base = num_combine_cu
    Nb = out_features // 128

    @flyc.kernel(known_block_size=[_BLOCK_THREADS, 1, 1])
    def grouped_gemm_combine_fp8_kernel(
        ACT: fx.Tensor,
        ACT_SCALE: fx.Tensor,
        WEIGHTS: fx.Tensor,
        WEIGHT_SCALE: fx.Tensor,
        TILE_TO_GROUP: fx.Tensor,
        NUM_TILE_BLOCKS: fx.Tensor,
        RECV_DST_RANK: fx.Tensor,
        RECV_START_ROW: fx.Tensor,
        RECV_COUNT: fx.Tensor,
        POOL_SRC_SLOT: fx.Tensor,
        OUTPUT: fx.Tensor,
        TOPK_INDICES: fx.Tensor,
        NUM_TOKENS_PER_RANK: fx.Tensor,
        TOPK_WEIGHTS: fx.Tensor,
        GRAD_GATE: fx.Tensor,
        D_TOPK_W: fx.Tensor,
        sym_buffer: SymBuffer,
        c_n: fx.Int32,
        COMBINE_PARITY: fx.Tensor,
        COMBINE_EXPECTED: fx.Tensor,
        REDUCE_EXPECTED: fx.Tensor,
    ):
        thread_index = fx.thread_idx.x
        block_index, _b, _c = fx.block_idx
        combine_cu = fx.Int32(num_combine_cu)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        # unified layout: token buffers bf16-sized + scale region (matches dispatch+GEMM1)
        workspace = Workspace(
            sym_buffer.get_base_ptr(),
            num_ranks,
            num_experts,
            num_max_tokens_per_rank,
            topk,
            out_features,
            token_dtype=TOKEN_DTYPE,
            has_scale=True,
        )
        combine_parity_res = create_buffer_resource(COMBINE_PARITY, max_size=True)
        combine_expected_res = create_buffer_resource(COMBINE_EXPECTED, max_size=True)
        reduce_expected_res = create_buffer_resource(REDUCE_EXPECTED, max_size=True)
        combine_parity = cast(
            buffer_load(combine_parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64()), fx.T.i32()
        )
        combine_bank = combine_parity * fx.Int32(worst_case_tiles)
        reduce_bank = combine_parity * fx.Int32(num_combine_slots)
        expected_combine_i64 = buffer_load(combine_expected_res, combine_parity, vec_width=1, dtype=fx.T.i64())
        expected_reduce_i64 = buffer_load(reduce_expected_res, combine_parity, vec_width=1, dtype=fx.T.i64())

        combine_flag_base = workspace.get_combine_flag_ptr()
        comb_base = workspace.get_combine_token_buffer_ptr()
        reduce_flag_base = workspace.get_reduce_flag_ptr()
        l2_token_buffer_base = workspace.get_l2_token_buffer_ptr()
        comb_local_res = create_buffer_resource_from_addr(comb_base, num_records_bytes=comb_records)
        recv_dst_rank_res = create_buffer_resource(RECV_DST_RANK, max_size=True)
        recv_start_row_res = create_buffer_resource(RECV_START_ROW, max_size=True)
        recv_count_res = create_buffer_resource(RECV_COUNT, max_size=True)
        origin_slot_res = create_buffer_resource(POOL_SRC_SLOT, max_size=True)
        group_resource = create_buffer_resource(TILE_TO_GROUP, max_size=True)
        num_tile_blocks_res = create_buffer_resource(NUM_TILE_BLOCKS, max_size=True)
        output_res = create_buffer_resource(OUTPUT, max_size=True)
        topk_indices_res = create_buffer_resource(TOPK_INDICES, max_size=True)
        num_tokens_res = create_buffer_resource(NUM_TOKENS_PER_RANK, max_size=True)
        topk_weights_res = create_buffer_resource(TOPK_WEIGHTS, max_size=True)
        real_tiles = buffer_load(num_tile_blocks_res, fx.Int32(0), vec_width=1, dtype=fx.T.i32())
        grad_gate_res = create_buffer_resource(GRAD_GATE, max_size=True) if with_gate else None
        gate_base = workspace.get_combine_gate_ptr() if with_gate else None
        gate_local_res = (
            create_buffer_resource_from_addr(gate_base, num_records_bytes=gate_records) if with_gate else None
        )
        d_topk_w_res = create_buffer_resource(D_TOPK_W, max_size=True) if with_gate else None

        if block_index < combine_cu:
            # combine role: UNCHANGED bf16 a2a (gate on GEMM2 tiles -> combine_bf16_tile push)
            seg_local = (fx.Int32(num_experts) - block_index + combine_cu - fx.Int32(1)) // combine_cu
            for seg_iter in range(seg_local):
                task_index = block_index + seg_iter * combine_cu
                seg_start = buffer_load(recv_start_row_res, task_index, vec_width=1, dtype=fx.T.i32())
                seg_count = buffer_load(recv_count_res, task_index, vec_width=1, dtype=fx.T.i32())
                if seg_count > fx.Int32(0):
                    t0 = seg_start // fx.Int32(BLOCK_M)
                    t1 = (seg_start + seg_count - fx.Int32(1)) // fx.Int32(BLOCK_M)
                    if thread_index == fx.Int32(0):
                        tile_cursor = t0
                        while tile_cursor <= t1:
                            spin_start = read_clock()
                            signal_count = ld(
                                combine_flag_base, combine_bank + tile_cursor, scope="agent", dtype=fx.T.i64()
                            )
                            while signal_count != expected_combine_i64:
                                fx.rocdl.s_sleep(fx.Int32(2))
                                if spin_timed_out(spin_start):
                                    fx.printf(
                                        "MEGA fp8 combine gate timeout: tile={} signal={} thr={}\n",
                                        tile_cursor, signal_count, expected_combine_i64,
                                    )
                                    spin_start = read_clock()
                                signal_count = ld(
                                    combine_flag_base, combine_bank + tile_cursor, scope="agent", dtype=fx.T.i64()
                                )
                            tile_cursor = tile_cursor + fx.Int32(1)
                    fx.gpu.barrier()
                    l2_invalidate()
                    combine_bf16_tile(
                        sym_buffer, workspace, thread_index=thread_index, task_index=task_index,
                        recv_dst_rank_res=recv_dst_rank_res, recv_start_row_res=recv_start_row_res,
                        recv_count_res=recv_count_res, origin_slot_res=origin_slot_res,
                        grad_gate_res=grad_gate_res, signal=True, epoch=expected_reduce_i64,
                        bank_offset=reduce_bank, with_gate=with_gate,
                    )
            fx.rocdl.s_waitcnt(0)
        else:
            gemm_tile_index = block_index - fx.Int32(gemm_base)
            block_m = gemm_tile_index // fx.Int32(n_blocks)
            block_n = gemm_tile_index % fx.Int32(n_blocks)
            if block_m < real_tiles:
                # GEMM2 role: fp8 blockwise, A = swiglu act pool + scale, C = l2 token buffer (bf16)
                group_index = buffer_load(group_resource, block_m, vec_width=1, dtype=fx.T.i32())
                C_l2 = make_bf16_fp16_tile_tensor(l2_token_buffer_base, 0, num_max_pool_tokens * out_features)
                gemm_fp8_blockwise_tile(
                    ACT, WEIGHTS, C_l2, ACT_SCALE, WEIGHT_SCALE, lds,
                    a_row_base=block_m * fx.Int32(BLOCK_M),
                    b_row_base=group_index * fx.Int32(out_features) + block_n * fx.Int32(BLOCK_N),
                    col_base=block_n * fx.Int32(BLOCK_N),
                    m_bound=fx.Int32(num_max_pool_tokens), n_bound=c_n, group_idx=group_index,
                    K=K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                    sa_stride=fx.Int32(num_max_pool_tokens), Nb=Nb,
                    b_total_rows=fx.Int32(num_experts * out_features), b_scale_groups=num_experts,
                    a_scale_row_major=True, c_cache_modifier=19, layout=layout,
                )
                fx.rocdl.s_waitcnt(0)
                fx.gpu.barrier()
                if thread_index == fx.Int32(0):
                    atomic_add(combine_flag_base, combine_bank + block_m, fx.Int64(1), scope="agent")
            else:
                empty_ordinal = gemm_tile_index - real_tiles * fx.Int32(n_blocks)
                if empty_ordinal < fx.Int32(num_reduce_cu):
                    n_empty = fx.Int32(worst_case_tiles) - real_tiles
                    reduce_stride = fx.Int32(num_reduce_cu)
                    align_count = (n_empty - empty_ordinal + reduce_stride - fx.Int32(1)) // reduce_stride
                    for align_iter in range(align_count):
                        empty_block_m = real_tiles + empty_ordinal + align_iter * reduce_stride
                        if thread_index == fx.Int32(0):
                            atomic_add(
                                combine_flag_base, combine_bank + empty_block_m, fx.Int64(n_blocks), scope="agent"
                            )
                    n_reduce_tiles = n_empty * fx.Int32(n_blocks)
                    active_reduce_blocks = fx.arith.select(
                        n_reduce_tiles < fx.Int32(num_reduce_cu), n_reduce_tiles, fx.Int32(num_reduce_cu)
                    )
                    topk_reduce_bf16_tile(
                        True, apply_weights, with_gate, thread_index, empty_ordinal,
                        active_reduce_blocks * fx.Int32(_NUM_WARPS), topk, out_features, num_experts, rank,
                        comb_local_res, output_res, topk_indices_res, num_tokens_res, reduce_flag_base,
                        reduce_bank, topk_weights_res, gate_local_res, d_topk_w_res, expected_reduce_i64,
                    )

    return grouped_gemm_combine_fp8_kernel


@functools.lru_cache(maxsize=4)
def _make_epoch_bump(add_combine, add_reduce):
    @flyc.kernel(known_block_size=[_BLOCK_THREADS, 1, 1])
    def epoch_bump_kernel(PARITY: fx.Tensor, COMBINE_EXP: fx.Tensor, REDUCE_EXP: fx.Tensor):
        if fx.thread_idx.x == fx.Int32(0):
            parity_res = create_buffer_resource(PARITY, max_size=True)
            combine_res = create_buffer_resource(COMBINE_EXP, max_size=True)
            reduce_res = create_buffer_resource(REDUCE_EXP, max_size=True)
            new_parity = buffer_load(parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64()) ^ fx.Int64(1)
            buffer_store(new_parity, parity_res, fx.Int32(0))
            idx = cast(new_parity, fx.T.i32())
            new_combine = buffer_load(combine_res, idx, vec_width=1, dtype=fx.T.i64()) + fx.Int64(add_combine)
            buffer_store(new_combine, combine_res, idx)
            new_reduce = buffer_load(reduce_res, idx, vec_width=1, dtype=fx.T.i64()) + fx.Int64(add_reduce)
            buffer_store(new_reduce, reduce_res, idx)

    return epoch_bump_kernel


@flyc.jit
def _compiled_grouped_gemm_combine_fp8(
    ACT, ACT_SCALE, WEIGHTS, WEIGHT_SCALE, TILE_TO_GROUP, NUM_TILE_BLOCKS,
    RECV_DST_RANK, RECV_START_ROW, RECV_COUNT, POOL_SRC_SLOT, OUTPUT, TOPK_INDICES,
    NUM_TOKENS_PER_RANK, TOPK_WEIGHTS, GRAD_GATE, D_TOPK_W, sym_buffer, c_n,
    COMBINE_PARITY, COMBINE_EXPECTED, REDUCE_EXPECTED,
    out_features: fx.Constexpr[int], hidden_size: fx.Constexpr[int],
    num_max_pool_tokens: fx.Constexpr[int], BLOCK_M: fx.Constexpr[int], BLOCK_N: fx.Constexpr[int],
    num_combine_slots: fx.Constexpr[int], topk: fx.Constexpr[int], num_experts: fx.Constexpr[int],
    rank: fx.Constexpr[int], num_ranks: fx.Constexpr[int], num_max_tokens_per_rank: fx.Constexpr[int],
    apply_weights: fx.Constexpr[bool], with_gate: fx.Constexpr[bool],
    num_combine_cu: fx.Constexpr[int] = 32, num_reduce_cu: fx.Constexpr[int] = 256,
    gemm_only: fx.Constexpr[bool] = False, waves: fx.Constexpr[int] = 2,
    layout_code: fx.Constexpr[int] = 0,
    stream: fx.Stream = None,
):
    kernel = _make_grouped_gemm_combine_fp8(
        out_features, hidden_size, num_max_pool_tokens, BLOCK_M, BLOCK_N,
        num_combine_cu, num_reduce_cu, num_combine_slots, topk, num_experts, rank,
        num_ranks, num_max_tokens_per_rank, apply_weights, with_gate,
        ("nt", "nn", "tn")[int(layout_code)],
    )
    n_blocks = out_features // BLOCK_N
    worst_case_tiles = num_max_pool_tokens // BLOCK_M
    grid_size = num_combine_cu + worst_case_tiles * n_blocks
    _make_epoch_bump(int(n_blocks), 1)(COMBINE_PARITY, COMBINE_EXPECTED, REDUCE_EXPECTED).launch(
        grid=(1, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream
    )
    kernel(
        ACT, ACT_SCALE, WEIGHTS, WEIGHT_SCALE, TILE_TO_GROUP, NUM_TILE_BLOCKS,
        RECV_DST_RANK, RECV_START_ROW, RECV_COUNT, POOL_SRC_SLOT, OUTPUT, TOPK_INDICES,
        NUM_TOKENS_PER_RANK, TOPK_WEIGHTS, GRAD_GATE, D_TOPK_W, sym_buffer, c_n,
        COMBINE_PARITY, COMBINE_EXPECTED, REDUCE_EXPECTED,
        value_attrs=make_value_attrs(waves, 0, "512,512"),
    ).launch(grid=(grid_size, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream)


def grouped_gemm_combine_fp8_flydsl_kernel(
    act_fp8, act_scale, w2_fp8, w2_scale, handle, *, topk_indices, topk_weights=None, grad_gate=None,
    BM=256, BN=256, num_combine_cu=32, layout="nt",
):
    """Forward (nt): act_fp8[npt,I] + act_scale[npt,I//128], w2_fp8[G,hidden,I] (B_T per expert,
    down-proj) + w2_scale[G,hidden//128,I//128] -> GEMM2 grad down-proj, combine push.
    Backward L1-dgrad (nn): act_fp8=grad_l1[npt,2I] (row-wise fp8, from swiglu-bwd) + scale[npt,2I//128],
    w2_fp8=w1[G,2I,hidden] (B[K=2I,N=hidden]) + w2_scale[G,hidden//128,2I//128] -> grad_x[npt,hidden]
    to l2, combine push -> dx. combine role is bf16-unchanged; grad_gate carries dtw. K(contraction)
    = act width (I for nt, 2I for nn). Returns (out[num_tokens,hidden], d_topk_w)."""
    assert act_fp8.dtype == torch.float8_e4m3fn
    assert layout in ("nt", "nn"), f"combine fp8 supports nt/nn, got {layout}"
    layout_code = {"nt": 0, "nn": 1}[layout]
    tile_to_expert, num_tile_blocks = handle[5], handle[8]
    recv_dst_rank, recv_start_row, recv_count, pool_src_slot = handle[9], handle[10], handle[11], handle[12]
    symm = get_symm_buffer_for_mega_moe()
    sym_buffer = symm.get_sym_buffer()
    npt, I = act_fp8.shape  # I = contraction width (down-proj I for nt, 2I for nn)
    if layout == "nt":
        G, hidden, Kw = w2_fp8.shape            # w2[G, hidden(out), I(K)]  B_T [N,K]
        assert Kw == I, f"w2 K={Kw} != act I={I}"
        weight_flat = w2_fp8.reshape(G * hidden, I).contiguous().view(torch.int8).view(-1)
    else:  # nn: w1[G, 2I(K), hidden(out)]  B [K,N]
        G, Kw, hidden = w2_fp8.shape
        assert Kw == I, f"w1 K={Kw} != act 2I={I}"
        weight_flat = w2_fp8.reshape(G * Kw, hidden).contiguous().view(torch.int8).view(-1)
    assert hidden == int(symm.hidden) and npt == int(symm.num_max_pool_tokens)
    out_features = hidden
    num_combine_slots = int(symm.num_combine_slots)
    topk = int(symm.num_topk)
    num_experts = int(symm.num_experts)
    apply_weights = topk_weights is not None
    with_gate = grad_gate is not None
    dummy = num_tile_blocks
    weight_scale_flat = w2_scale.contiguous().view(-1)
    num_tokens = int(symm.num_tokens)
    # zeros (not empty): the reduce writes only routed tokens/slots; unrouted rows (dropped tokens)
    # must be finite 0, else torch.empty garbage (inf/nan) poisons dx / d_topk_w and any SNR over them.
    output = torch.zeros(num_tokens, out_features, dtype=torch.bfloat16, device=act_fp8.device)
    d_topk_w = torch.zeros(num_combine_slots, dtype=torch.float32, device=act_fp8.device) if with_gate else None
    _compiled_grouped_gemm_combine_fp8(
        # keep act 2D (not flat): at real config npt*2I (nn dgrad) exceeds 2^31 and flydsl packs a
        # flat tensor's numel as int32 (struct.error). 2D packs per-dim; byte-offset addressing in
        # the tile is unchanged. nt/forward path (npt*I) is byte-identical either way.
        act_fp8.contiguous().view(torch.int8), act_scale.contiguous().view(-1),
        weight_flat, weight_scale_flat, tile_to_expert, num_tile_blocks,
        recv_dst_rank, recv_start_row, recv_count, pool_src_slot, output.view(-1),
        topk_indices.contiguous().view(-1), symm.num_tokens_per_rank,
        topk_weights.contiguous().view(-1) if apply_weights else dummy,
        grad_gate.contiguous().view(-1) if with_gate else dummy,
        d_topk_w if with_gate else dummy, sym_buffer, out_features,
        COMBINE_PARITY=symm._combine_parity, COMBINE_EXPECTED=symm._combine_expected,
        REDUCE_EXPECTED=symm._reduce_expected,
        out_features=int(out_features), hidden_size=int(I), num_max_pool_tokens=int(npt),
        BLOCK_M=int(BM), BLOCK_N=int(BN), num_combine_slots=int(num_combine_slots), topk=int(topk),
        num_experts=int(num_experts), rank=int(symm.rank), num_ranks=int(symm.world),
        num_max_tokens_per_rank=int(symm.num_max_tokens_per_rank),
        apply_weights=bool(apply_weights), with_gate=bool(with_gate),
        num_combine_cu=int(num_combine_cu), layout_code=int(layout_code),
        stream=torch.cuda.current_stream(),
    )
    return output, d_topk_w
