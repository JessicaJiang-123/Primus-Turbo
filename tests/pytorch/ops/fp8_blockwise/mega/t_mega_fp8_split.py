"""SPLIT-launch: fp8 dispatch-ONLY (clean, no fused GEMM) -> sync -> proven addr-GEMM on the
symm pool. If ~73dB, the fp8 pipeline (dispatch + GEMM) is validated; only the world=1 FUSION
is stale (same as bf16). Kernel boundary provides the L1 flush the fused path lacks."""
import os, sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, torch.distributed as dist
os.environ.setdefault("MASTER_ADDR","127.0.0.1"); os.environ.setdefault("MASTER_PORT","29597")
os.environ.setdefault("RANK","0"); os.environ.setdefault("WORLD_SIZE","1")
torch.cuda.set_device(0); dist.init_process_group(backend="nccl", rank=0, world_size=1)
group=dist.group.WORLD
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager, snr
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_kernel import dispatch_grouped_gemm_fp8_flydsl_kernel
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_grouped_addr_kernel
FP8=torch.float8_e4m3fn
hidden=1024; inter=512; num_experts=8; num_topk=2; num_tokens=128
epr=num_experts; N=2*inter; Kb=hidden//128; Nb=N//128
torch.manual_seed(0); dev="cuda"
x=(torch.randn(num_tokens,hidden,device=dev)*0.1); w1=(torch.randn(epr,N,hidden,device=dev)*(2/hidden**0.5))
logits=torch.randn(num_tokens,num_experts,device=dev)
tw,ti=torch.topk(logits.softmax(-1),num_topk,dim=-1); ti=ti.to(torch.int64); tw=tw.to(torch.float32)
qx,sx=quant_1x128_rowblock(x)
w1f=torch.empty(epr,N,hidden,dtype=FP8,device=dev); w1s=torch.empty(epr,Nb,Kb,device=dev)
for g in range(epr):
    q,s=quant_128x128_block(w1[g]); w1f[g]=q; w1s[g]=s
# PHASE 1: dispatch only (clean launch)
_,symm,handle=dispatch_grouped_gemm_fp8_flydsl_kernel(qx,sx,w1f,w1s,group,ti,tw,dispatch_only=True)
torch.cuda.synchronize()
npt=int(symm.num_max_pool_tokens); nb=int(handle[8].item()); R=nb*256; t2e=handle[5].cpu()[:nb]
# unified symm: bf16-sized pool holds fp8 packed at fp8-stride in the first npt*hidden bytes
pool_i8=symm.dispatch_token_pool.view(torch.int8).reshape(-1)
pool=pool_i8[:npt*hidden].view(FP8).reshape(npt,hidden)[:R]
psc=symm.dispatch_scale.view(npt,Kb)[:R]
# eager-from-pool
ye=torch.zeros(R,N,dtype=torch.bfloat16,device=dev)
for b in range(nb):
    e=int(t2e[b].item()); ye[b*256:(b+1)*256]=gemm_fp8_blockwise_eager(pool[b*256:(b+1)*256],psc[b*256:(b+1)*256],w1f[e],w1s[e])
# PHASE 2: GEMM on the dispatched pool (separate launch = kernel-boundary fence)
go=torch.arange(0,(nb+1)*256,256,dtype=torch.int32,device=dev)
Bstack=torch.stack([w1f[int(t2e[b].item())] for b in range(nb)])
Sstack=torch.stack([w1s[int(t2e[b].item())] for b in range(nb)])
yk=gemm_fp8_blockwise_grouped_addr_kernel(pool.contiguous(),psc.contiguous(),Bstack,Sstack,go,m_bound_val=R)
print("SPLIT fp8 (dispatch-only + separate GEMM) vs eager-from-pool = %.2f dB"%snr(ye,yk))
print("=== SPLIT DONE ===")
dist.destroy_process_group()
