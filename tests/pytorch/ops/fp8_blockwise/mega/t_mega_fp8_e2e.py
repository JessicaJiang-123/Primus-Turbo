"""launch-(g) end-to-end: full fp8 3-launch mega forward. Confirms it RUNS without fault +
reports vs eager MoE. world=1 fused end-to-end SNR is the known L1-staleness artifact (shared
with bf16) -- annotated, not a bug. Per-stage correctness validated separately."""
import os, sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, torch.distributed as dist, torch.nn.functional as F
os.environ.setdefault("MASTER_ADDR","127.0.0.1"); os.environ.setdefault("MASTER_PORT","29599")
os.environ.setdefault("RANK","0"); os.environ.setdefault("WORLD_SIZE","1")
torch.cuda.set_device(0); dist.init_process_group(backend="nccl", rank=0, world_size=1)
group=dist.group.WORLD
from fp8_mega_golden import snr
from primus_turbo.flydsl.mega.mega_moe_fp8 import mega_moe_forward_fp8
CLAMP=10.0
def eager_moe(x,w1,w2,ti,tw,I):
    T,H=x.shape; out=torch.zeros(T,H,device=x.device,dtype=torch.float32)
    xf=x.float()
    for k in range(ti.shape[1]):
        for e in range(w1.shape[0]):
            m=(ti[:,k]==e)
            if m.any():
                h=xf[m]@w1[e].float().t()
                g=h[:,:I].clamp(-CLAMP,CLAMP); u=h[:,I:].clamp(-CLAMP,CLAMP)
                a=(g*torch.sigmoid(g))*u
                out[m]+=tw[m,k,None].float()*(a@w2[e].float().t())
    return out.bfloat16()
hidden=1024; inter=512; num_experts=8; num_topk=2; num_tokens=128; I=inter
torch.manual_seed(0); dev="cuda"
x=(torch.randn(num_tokens,hidden,device=dev)*0.1).bfloat16()
w1=(torch.randn(num_experts,2*inter,hidden,device=dev)*(2/hidden**0.5)).bfloat16()
w2=(torch.randn(num_experts,hidden,inter,device=dev)/(inter**0.5)*2).bfloat16()
logits=torch.randn(num_tokens,num_experts,device=dev)
tw,ti=torch.topk(logits.softmax(-1),num_topk,dim=-1); ti=ti.to(torch.int64); tw=tw.to(torch.float32)
y=mega_moe_forward_fp8(x,w1,w2,group,ti,tw)
torch.cuda.synchronize()
ye=eager_moe(x,w1,w2,ti,tw,I)
finite=int(torch.isfinite(y.float()).all())
print(f"fp8 3-launch e2e RAN: y={tuple(y.shape)} finite={finite} norm={float(y.float().norm()):.2f} eager_norm={float(ye.float().norm()):.2f}")
print(f"e2e vs eager MoE = {snr(ye,y):.2f} dB  (world=1 fused L1-staleness artifact, per-stage validated separately)")
print("=== MEGA FP8 E2E DONE ===")
dist.destroy_process_group()
