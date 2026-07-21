"""launch-3 validate: run combine+GEMM2 fp8 kernel; split-read the l2 buffer (GEMM2 output)
vs eager fp8 GEMM2 on the act pool -> validates the GEMM2 role. (Combined output is the known
world=1 fused artifact.) Kernel must compile + run without fault."""
import os, sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, torch.distributed as dist
os.environ.setdefault("MASTER_ADDR","127.0.0.1"); os.environ.setdefault("MASTER_PORT","29598")
os.environ.setdefault("RANK","0"); os.environ.setdefault("WORLD_SIZE","1")
torch.cuda.set_device(0); dist.init_process_group(backend="nccl", rank=0, world_size=1)
group=dist.group.WORLD
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager, snr
from primus_turbo.flydsl.mega.dispatch_grouped_gemm_fp8_kernel import dispatch_grouped_gemm_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.swiglu_fp8_kernel import swiglu_fp8_flydsl_kernel
from primus_turbo.flydsl.mega.grouped_gemm_combine_fp8_kernel import grouped_gemm_combine_fp8_flydsl_kernel
FP8=torch.float8_e4m3fn
hidden=1024; inter=512; num_experts=8; num_topk=2; num_tokens=128
epr=num_experts; N1=2*inter; I=inter; Kb1=hidden//128; Nb1=N1//128
Kb2=I//128; Nb2=hidden//128
torch.manual_seed(0); dev="cuda"
x=(torch.randn(num_tokens,hidden,device=dev)*0.1); w1=(torch.randn(epr,N1,hidden,device=dev)*(2/hidden**0.5))
w2=(torch.randn(epr,hidden,I,device=dev)/(I**0.5))*2
logits=torch.randn(num_tokens,num_experts,device=dev)
tw,ti=torch.topk(logits.softmax(-1),num_topk,dim=-1); ti=ti.to(torch.int64); tw=tw.to(torch.float32)
qx,sx=quant_1x128_rowblock(x)
w1f=torch.empty(epr,N1,hidden,dtype=FP8,device=dev); w1s=torch.empty(epr,Nb1,Kb1,device=dev)
for g in range(epr):
    q,s=quant_128x128_block(w1[g]); w1f[g]=q; w1s[g]=s
w2f=torch.empty(epr,hidden,I,dtype=FP8,device=dev); w2s=torch.empty(epr,Nb2,Kb2,device=dev)
for g in range(epr):
    q,s=quant_128x128_block(w2[g]); w2f[g]=q; w2s[g]=s
# PHASE 1: dispatch (get handle + symm structure)
_,symm,handle=dispatch_grouped_gemm_fp8_flydsl_kernel(qx,sx,w1f,w1s,group,ti,tw,dispatch_only=True)
torch.cuda.synchronize()
npt=int(symm.num_max_pool_tokens); nb=int(handle[8].item()); R=nb*256; t2e=handle[5].cpu()[:nb]
# build a known act pool: random l1 -> swiglu-fp8
l1=(torch.randn(npt,N1,device=dev)*3).bfloat16()
nbtiles=torch.tensor([npt//256],dtype=torch.int32,device=dev)
act_fp8,act_scale=swiglu_fp8_flydsl_kernel(l1,nbtiles)
# PHASE 2: combine+GEMM2 fp8 (writes GEMM2 -> l2, combine pushes; output is world=1 artifact)
out,_=grouped_gemm_combine_fp8_flydsl_kernel(act_fp8,act_scale,w2f,w2s,handle,topk_indices=ti,topk_weights=tw)
torch.cuda.synchronize()
# split-read l2 (GEMM2 output, bf16 [npt, hidden]) and compare to eager fp8 GEMM2 on the act pool
l2=symm.l2_token_buffer.view(npt,hidden)[:R]
apool=act_fp8[:R]; apsc=act_scale[:R]
ye=torch.zeros(R,hidden,dtype=torch.bfloat16,device=dev)
for b in range(nb):
    e=int(t2e[b].item()); ye[b*256:(b+1)*256]=gemm_fp8_blockwise_eager(apool[b*256:(b+1)*256],apsc[b*256:(b+1)*256],w2f[e],w2s[e])
s=snr(ye,l2); ok="PASS" if s>=40 else "FAIL"
print(f"[combine+GEMM2] GEMM2 (l2 split-read) vs eager fp8 = {s:6.2f}dB [{ok}]  out={tuple(out.shape)}")
print("=== COMBINE+GEMM2 DONE ===")
dist.destroy_process_group()
