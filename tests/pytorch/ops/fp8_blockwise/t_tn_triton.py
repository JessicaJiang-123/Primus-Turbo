"""Stage 1b: tn (wgrad) fp8 blockwise tile vs Triton grouped_gemm_fp8 wgrad (db), the independent
near-exact fp8 golden. Both col-wise quantize the same bf16 inputs -> expect 40-60dB.
db[e] = grad_out[e]^T @ a[e] (contraction over tokens). My tn: A=grad_out[e], B=a[e], K=tokens."""
import sys, math
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace"):
    if p not in sys.path: sys.path.insert(0,p)
import torch
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from fp8_mega_golden import quant_col_128, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_tn_flydsl_kernel
dev="cuda"; torch.manual_seed(0)
cfg=Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)

def run(group_toks, N, Kf, tag):
    Bn=len(group_toks); totalM=sum(group_toks)
    a=(torch.randn(totalM,Kf,device=dev,dtype=torch.bfloat16)*0.5).detach().requires_grad_(True)
    b=(torch.randn(Bn,N,Kf,device=dev,dtype=torch.bfloat16)*0.5).detach().requires_grad_(True)  # trans_b=True
    gl=torch.tensor(group_toks,dtype=torch.int64,device=dev)
    out=grouped_gemm_fp8(a,b,gl,trans_b=True,config=cfg)   # [totalM,N]
    g=(torch.randn_like(out)*0.5)
    da,db=torch.autograd.grad(out,[a,b],g)                 # db[e]=[N,Kf] wgrad(tn)
    # my tn per group: A=g[e] [Me,N], B=a[e] [Me,Kf], contraction Me -> C=[N,Kf]
    off=0; worst=99.0
    for e,Me in enumerate(group_toks):
        ge=g[off:off+Me].contiguous()        # [Me,N] = grad_out slice
        ae=a.detach()[off:off+Me].contiguous()  # [Me,Kf]
        qA,sA=quant_col_128(ge); qB,sB=quant_col_128(ae)
        y=gemm_fp8_blockwise_tn_flydsl_kernel(qA,sA,qB,sB)  # [N,Kf]
        s=snr(db[e].float(), y)
        worst=min(worst,s)
        off+=Me
    print(f"{tag}: groups={group_toks} N={N} Kf={Kf} -> tn vs Triton wgrad (worst group) = {worst:6.2f}dB  {'PASS' if worst>=40 else 'FAIL'}")
    return worst>=40

ok=True
ok&=run([256], 512, 1024, "single")
ok&=run([512], 1024, 2048, "single")
ok&=run([256,256], 512, 1024, "2grp-even")
ok&=run([384,128,256], 768, 512, "3grp-uneven")
ok&=run([640], 256, 512, "single-tail")   # 640 tokens (not mult 128 per-block boundaries fine)
print("=== ALL PASS ===" if ok else "=== SOME FAIL ===")
