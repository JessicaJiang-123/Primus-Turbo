"""world>=2 FUSED fp8 backward L2-dgrad (nn) validation via torchrun.

The fused kernel dispatches dy over XGMI as bf16 (validated path), quantizes row-wise 1x128 at the
GEMM boundary (intra-block), then fp8 nn GEMM -> grad_swiglu[npt,I]. Reference is computed on the
SAME dispatched bf16 pool (read back from symm), per real tile-block:
  - fp8 golden : Triton grouped_gemm_fp8 nn on (pool_block, w2[expert])  -> expect ~45-50dB
  - bf16 sanity: eager pool_block.float() @ w2[expert].float()          -> expect ~28dB floor (proves harness)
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

from fp8_mega_golden import snr, quant_1x128_rowblock, quant_128x128_block
from primus_turbo.flydsl.mega.symm_buffer import get_symm_buffer_for_mega_moe
from primus_turbo.flydsl.mega.dispatch_prologue_kernel import dispatch_prologue_flydsl_kernel
from dispatch_grouped_gemm_fp8_bwd_nn_kernel import dispatch_grouped_gemm_fp8_bwd_nn_flydsl_kernel
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8

FP8 = torch.float8_e4m3fn
cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)


def _prequant_w2(w2):  # [G,H,I] -> fp8 [G,H,I], scale [G,I//128,H//128]=[G,Nb,Kb]
    G, H, I = w2.shape
    wf = torch.empty(G, H, I, dtype=FP8, device=w2.device)
    ws = torch.empty(G, I // 128, H // 128, dtype=torch.float32, device=w2.device)
    for g in range(G):
        q, s = quant_128x128_block(w2[g].float())   # q[H,I], s[H//128,I//128]=[Kb,Nb]
        wf[g] = q
        ws[g] = s.t().contiguous()                   # [Nb,Kb]
    return wf, ws


def tri_nn(g_mn, w_nk):  # [M,K] = g[M,N] @ w_nk[N,K] (fp8 blockwise via Triton nn dgrad)
    M, N = g_mn.shape; K = w_nk.shape[1]
    a = torch.zeros(M, K, device=dev, dtype=torch.bfloat16).detach().requires_grad_(True)
    bb = w_nk.reshape(1, N, K).detach().requires_grad_(True)
    gl = torch.tensor([M], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, bb, gl, trans_b=True, config=cfg)   # out[M,N] = a@bb^T
    (da,) = torch.autograd.grad(out, [a], g_mn)                   # da[M,K] = g @ w_nk
    return da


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
    g = torch.Generator(device=dev).manual_seed(4242 + rank)
    dy = (torch.randn(num_tokens, H, generator=g, device=dev) * 0.5).bfloat16()
    w2 = (torch.randn(G, H, I, generator=g, device=dev) * (0.5 / math.sqrt(I))).bfloat16()
    logits = torch.randn(num_tokens, num_experts, generator=g, device=dev)
    tw, ti = torch.topk(logits.softmax(-1), num_topk, dim=-1)
    ti = ti.to(torch.int64); tw = tw.to(torch.float32)

    symm = get_symm_buffer_for_mega_moe(
        group, num_experts=num_experts, num_max_tokens_per_rank=num_tokens, num_topk=num_topk,
        hidden=H, intermediate_hidden=I, has_scale=True)
    handle = build_handle(ti, tw, symm)
    w2f, w2s = _prequant_w2(w2)

    snrs_fp8, snrs_bf16 = [], []
    for rep in range(7):
        out, _, _ = dispatch_grouped_gemm_fp8_bwd_nn_flydsl_kernel(dy, w2f, w2s, group, handle)
        torch.cuda.synchronize()
        if rep < 2:
            continue  # warmup (epoch flags advance on persistent symm)
        pool = symm.dispatch_token_pool.clone()            # [npt,H] bf16 dispatched dy
        tile_to_expert = handle[5]; nblk = int(handle[8].item())
        rows = nblk * 256
        ref_fp8 = torch.zeros(rows, I, device=dev, dtype=torch.bfloat16)
        ref_bf16 = torch.zeros(rows, I, device=dev, dtype=torch.float32)
        te = tile_to_expert[:nblk].tolist()
        for b in range(nblk):
            e = te[b]
            a_blk = pool[b * 256:(b + 1) * 256]            # [256,H] bf16
            ref_fp8[b * 256:(b + 1) * 256] = tri_nn(a_blk, w2[e])
            ref_bf16[b * 256:(b + 1) * 256] = a_blk.float() @ w2[e].float()
        mine = out[:rows]
        s_fp8 = snr(ref_fp8, mine)
        s_bf16 = snr(ref_bf16.bfloat16(), mine)
        s_sanity = snr(ref_bf16.bfloat16(), ref_fp8)       # bf16 vs fp8-golden (harness sanity)
        snrs_fp8.append(s_fp8); snrs_bf16.append(s_sanity)
        t = torch.tensor([s_fp8, s_bf16, s_sanity], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        if rank == 0:
            print(f"[{tag} w{world} rep{rep}] fused-fp8 vs Triton-fp8 = {t[0].item():6.2f}dB | "
                  f"fused-fp8 vs bf16 = {t[1].item():6.2f}dB | SANITY bf16 vs Triton-fp8 = {t[2].item():6.2f}dB "
                  f"(nblk={nblk} mine_norm={mine.float().norm():.1f})", flush=True)
    if rank == 0:
        cons = "CONSISTENT" if len(set(f"{x:.2f}" for x in snrs_fp8)) == 1 else "VARYING"
        print(f"[{tag} w{world}] 5x(reps2-4) fp8-SNR {[f'{x:.2f}' for x in snrs_fp8]} -> {cons}", flush=True)


for cfg_ in [(1024, 512, 8, 2, 256, "balanced"), (2048, 1024, 8, 2, 384, "dsv4ish")]:
    run(*cfg_[:5], cfg_[5])
if rank == 0:
    print("=== BWD-NN-FUSED DONE ===", flush=True)
dist.destroy_process_group()
