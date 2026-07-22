"""Sub-step 2 split-verify: combine-nn fp8 (L1-dgrad). Run the combine+GEMM(nn) kernel; split-read
the l2 buffer (nn GEMM output grad_x[npt,H]) vs eager fp8 nn GEMM (grad_l1 @ w1) per expert.
The combine role's cross-rank push is the known world=1 self-a2a artifact (NOT read here); only
the nn GEMM role (reading the real l2 buffer + scale region) is validated single-card."""
import os, sys
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch, torch.distributed as dist
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29611")
os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
torch.cuda.set_device(0); dist.init_process_group(backend="nccl", rank=0, world_size=1)
group = dist.group.WORLD
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager_nn, snr
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_kernel import dispatch_grouped_gemm_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.grouped_gemm_combine_fp8_kernel import grouped_gemm_combine_fp8_flydsl_kernel
FP8 = torch.float8_e4m3fn
hidden = 1024; inter = 512; num_experts = 8; num_topk = 2; num_tokens = 128
epr = num_experts; N1 = 2 * inter; dev = "cuda"
torch.manual_seed(0)
x = torch.randn(num_tokens, hidden, device=dev) * 0.1
w1_fwd = torch.randn(epr, N1, hidden, device=dev) * (2 / hidden**0.5)  # for dispatch handle only
logits = torch.randn(num_tokens, num_experts, device=dev)
tw, ti = torch.topk(logits.softmax(-1), num_topk, dim=-1); ti = ti.to(torch.int64); tw = tw.to(torch.float32)
qx, sx = quant_1x128_rowblock(x)
w1f_fwd = torch.empty(epr, N1, hidden, dtype=FP8, device=dev); w1s_fwd = torch.empty(epr, N1 // 128, hidden // 128, device=dev)
for g in range(epr):
    q, s = quant_128x128_block(w1_fwd[g]); w1f_fwd[g] = q; w1s_fwd[g] = s
# PHASE 1: dispatch to get handle + symm (fp8 forward dispatch; we reuse only the handle/symm)
_, symm, handle = dispatch_grouped_gemm_fp8_flydsl_kernel(qx, sx, w1f_fwd, w1s_fwd, group, ti, tw, dispatch_only=True)
torch.cuda.synchronize()
npt = int(symm.num_max_pool_tokens); nb = int(handle[8].item()); R = nb * 256; t2e = handle[5].cpu()[:nb]

# backward L1-dgrad operands: grad_l1[npt,2I] (row-wise fp8), w1[G,2I,H] (B[K=2I,N=H])
grad_l1 = (torch.randn(npt, N1, device=dev) * 2.0).bfloat16()
gl_fp8, gl_scale = quant_1x128_rowblock(grad_l1.float())          # [npt,2I], [npt,2I//128]
w1_bwd = torch.randn(epr, N1, hidden, device=dev) * (0.5 / N1**0.5)  # [G,2I,H] = B[K,N]
w1f = torch.empty(epr, N1, hidden, dtype=FP8, device=dev)
w1s_ker = torch.empty(epr, hidden // 128, N1 // 128, device=dev)   # kernel wants [G,Nb=Hb,Kb=2Ib]
w1s_eag = torch.empty(epr, N1 // 128, hidden // 128, device=dev)   # eager_nn wants [Kb,Nb]
for g in range(epr):
    q, s = quant_128x128_block(w1_bwd[g])   # w1[2I,H]=[K,N] -> scale [Kb=2Ib, Nb=Hb]
    w1f[g] = q; w1s_eag[g] = s; w1s_ker[g] = s.t().contiguous()

# PHASE 2: combine + nn GEMM (writes grad_x -> l2; combined output = world=1 artifact, ignored)
out, _ = grouped_gemm_combine_fp8_flydsl_kernel(
    gl_fp8, gl_scale, w1f, w1s_ker, handle, topk_indices=ti, topk_weights=tw, layout="nn")
torch.cuda.synchronize()
l2 = symm.l2_token_buffer.view(npt, hidden)[:R]
ye = torch.zeros(R, hidden, dtype=torch.bfloat16, device=dev)
for b in range(nb):
    e = int(t2e[b].item())
    ye[b*256:(b+1)*256] = gemm_fp8_blockwise_eager_nn(
        gl_fp8[b*256:(b+1)*256], gl_scale[b*256:(b+1)*256], w1f[e], w1s_eag[e])
s = snr(ye, l2); ok = "PASS" if s >= 40 else "FAIL"
print(f"[combine-nn] L1-dgrad nn GEMM (l2 split-read) vs eager fp8 nn = {s:6.2f}dB [{ok}]  out={tuple(out.shape)}")
print("=== COMBINE-NN DONE ===")
dist.destroy_process_group()
