"""world>=2 FUSED fp8 backward dW1 (tn wgrad) validation via torchrun.

The fused kernel dispatches saved_x over XGMI as bf16 (validated path), col-quantizes 128x1 at the
GEMM boundary (intra-block), then runs the variable-K col-wise tn wgrad against a pre-quantized
col-wise grad_l1 -> dW1[G*H, 2I]. Reference is computed on the SAME dispatched bf16 pool (read back
from symm) per expert:
  - fp8 golden : Triton grouped_gemm_fp8 wgrad on (saved_x_block, grad_l1_block) -> expect ~45-46dB
  - bf16 sanity: eager saved_x_block^T @ grad_l1_block                            -> ~28dB floor (proves harness)
The dispatched saved_x pool is the tn CONTRACTION dim, so we zero the pool (padding rows contribute
0) before warmup; grad_l1 padding is then don't-care (x-padding=0 kills the product).
5x replay: SNR must be identical across replays (deterministic). world=1 is the known self-a2a
artifact and is skipped. GUARDRAILS: timeout-wrapped, single node.
"""
import os, sys, math
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch, torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
local = int(os.environ.get("LOCAL_RANK", rank))
torch.cuda.set_device(local); dev = torch.device("cuda", local)
dist.init_process_group("nccl"); group = dist.group.WORLD

from fp8_mega_golden import snr
from col_requant_fp8_kernel import col_requant_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.symm_buffer import get_symm_buffer_for_mega_moe
from primus_turbo.flydsl.mega.dispatch_prologue_kernel import dispatch_prologue_flydsl_kernel
from dispatch_grouped_gemm_fp8_bwd_tn_kernel import dispatch_grouped_gemm_fp8_bwd_tn_flydsl_kernel
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8

FP8 = torch.float8_e4m3fn
cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)


def tri_wgrad(g_real, a_real):
    """Triton fp8 wgrad db[N,Kf] = g_real[Me,N]^T @ a_real[Me,Kf] via grouped_gemm_fp8 autograd.
    Here g_real=saved_x[Me,H], a_real=grad_l1[Me,2I] -> db[H,2I] = saved_x^T @ grad_l1 = dW1."""
    Me, Kf = a_real.shape
    a = a_real.detach().clone().requires_grad_(True)
    b = (torch.zeros(1, g_real.shape[1], Kf, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
    gl = torch.tensor([Me], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, b, gl, trans_b=True, config=cfg)   # [Me, N]
    (db,) = torch.autograd.grad(out, [b], g_real)                # db[1,N,Kf]
    return db[0]                                                 # [N=H, Kf=2I]


def build_handle(topk_idx, topk_weights, symm, BM=256):
    sym_buffer = symm.get_sym_buffer()
    handle = dispatch_prologue_flydsl_kernel(
        topk_idx.to(torch.int64), topk_weights, sym_buffer=sym_buffer,
        num_tokens=topk_idx.shape[0], num_topk=topk_idx.shape[1], num_experts=symm.num_experts,
        num_ranks=symm.world, rank=symm.rank, experts_per_rank=symm.num_experts // symm.world,
        block_m=BM, num_max_pool_tokens=symm.num_max_pool_tokens, hidden=symm.hidden,
        num_max_tokens_per_rank=symm.num_max_tokens_per_rank, has_scale=True)
    return tuple(handle) + (symm.pool_src_slot.clone(),)


def run(hidden, inter, num_experts, num_topk, num_tokens, tag):
    H, I, G = hidden, inter, num_experts // world
    N = 2 * I                                            # grad_l1 feature dim (gate|up) = tn OUT_N
    g = torch.Generator(device=dev).manual_seed(4242 + rank)
    saved_x = (torch.randn(num_tokens, H, generator=g, device=dev) * 0.5).bfloat16()
    logits = torch.randn(num_tokens, num_experts, generator=g, device=dev)
    tw, ti = torch.topk(logits.softmax(-1), num_topk, dim=-1)
    ti = ti.to(torch.int64); tw = tw.to(torch.float32)

    symm = get_symm_buffer_for_mega_moe(
        group, num_experts=num_experts, num_max_tokens_per_rank=num_tokens, num_topk=num_topk,
        hidden=H, intermediate_hidden=I, has_scale=True)
    handle = build_handle(ti, tw, symm)
    torch.cuda.synchronize()
    npt = int(symm.num_max_pool_tokens)
    assert npt % 128 == 0, npt

    # group_offs (256-aligned per-expert cumulative offsets) from the pool's tile->expert layout.
    nblk = int(handle[8].item())
    te = handle[5][:nblk].tolist()
    counts = [0] * G
    for e in te:
        counts[e] += 1
    offs = [0]
    for gg in range(G):
        offs.append(offs[-1] + counts[gg] * 256)
    group_offs = torch.tensor(offs, dtype=torch.int32, device=dev)

    # grad_l1 in the pool row order (synthetic; padding is don't-care because x-padding=0).
    grad_l1 = (torch.randn(npt, N, generator=g, device=dev) * 0.5).bfloat16()
    gl1_fp8, gl1_scale = col_requant_fp8_flydsl_kernel(grad_l1)

    # zero the pool once: it is the tn contraction dim, so padding rows must be 0 (dispatch only
    # writes the real token rows; padding then stays 0 across replays -> deterministic + clean).
    symm.dispatch_token_pool.zero_()
    torch.cuda.synchronize()

    snrs_fp8 = []
    for rep in range(7):
        out, _, _ = dispatch_grouped_gemm_fp8_bwd_tn_flydsl_kernel(
            saved_x, gl1_fp8, gl1_scale, group_offs, handle)
        torch.cuda.synchronize()
        if rep < 2:
            continue  # warmup (epoch flags advance on persistent symm)
        pool = symm.dispatch_token_pool.clone()          # [npt,H] bf16 dispatched saved_x
        ref_fp8 = torch.zeros(G * H, N, device=dev, dtype=torch.float32)
        ref_bf16 = torch.zeros(G * H, N, device=dev, dtype=torch.float32)
        for gg in range(G):
            m0, m1 = offs[gg], offs[gg + 1]
            if m1 <= m0:
                continue
            x_blk = pool[m0:m1]                           # [mg,H] bf16 (padding zeroed)
            gl_blk = grad_l1[m0:m1]                       # [mg,N] bf16
            ref_fp8[gg * H:(gg + 1) * H] = tri_wgrad(x_blk, gl_blk).float()
            ref_bf16[gg * H:(gg + 1) * H] = x_blk.float().t() @ gl_blk.float()
        mine = out
        s_fp8 = snr(ref_fp8.bfloat16(), mine)
        s_sanity = snr(ref_bf16.bfloat16(), ref_fp8.bfloat16())
        snrs_fp8.append(s_fp8)
        t = torch.tensor([s_fp8, s_sanity], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        if rank == 0:
            print(f"[{tag} w{world} rep{rep}] fused-fp8 vs Triton-fp8 = {t[0].item():6.2f}dB | "
                  f"SANITY bf16 vs Triton-fp8 = {t[1].item():6.2f}dB "
                  f"(nblk={nblk} G={G} mine_norm={mine.float().norm():.1f})", flush=True)
    if rank == 0:
        cons = "CONSISTENT" if len(set(f"{x:.2f}" for x in snrs_fp8)) == 1 else "VARYING"
        print(f"[{tag} w{world}] 5x(reps2-6) fp8-SNR {[f'{x:.2f}' for x in snrs_fp8]} -> {cons}", flush=True)


for cfg_ in [(1024, 512, 8, 2, 256, "balanced"), (2048, 1024, 8, 2, 384, "dsv4ish")]:
    run(*cfg_[:5], cfg_[5])
if rank == 0:
    print("=== BWD-TN-FUSED DONE ===", flush=True)
dist.destroy_process_group()
