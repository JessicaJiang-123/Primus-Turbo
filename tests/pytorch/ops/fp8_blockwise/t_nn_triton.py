"""Independent golden: validate nn tile vs Triton grouped_gemm_fp8 dgrad (both fp8 blockwise).
dgrad: da[M,K] = g[M,N] @ b[N,K] (nn, contraction over N). Feed same bf16 g,b to both; expect
40-60dB (near-exact). Also vs bf16 ref (~28dB fp8 floor)."""
import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, math
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_nn_flydsl_kernel
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8
cfg=Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)
def test(M,N,K,seed=0):
    torch.manual_seed(seed); dev="cuda"
    g=(torch.randn(M,N,device=dev,dtype=torch.bfloat16)*0.5)                       # grad_out
    b=(torch.randn(1,N,K,device=dev,dtype=torch.bfloat16)*(0.5/math.sqrt(K)))      # weight [1,N,K]
    # Triton dgrad via autograd: out[M,N]=a@b^T (nt), da[M,K]=g@b (nn)
    a=(torch.randn(M,K,device=dev,dtype=torch.bfloat16)*0.5).detach().requires_grad_(True)
    bb=b.detach().requires_grad_(True)
    gl=torch.tensor([M],dtype=torch.int64,device=dev)
    out=grouped_gemm_fp8(a,bb,gl,trans_b=True,config=cfg)
    da,=torch.autograd.grad(out,[a],g)                                             # [M,K] Triton nn golden
    # my nn tile: C[M,K] = g[M,N] @ b[N,K]  (contraction N)
    bnk=b[0]                                                                        # [N,K]
    qg,sg=quant_1x128_rowblock(g.float())                                          # [M,Nb]
    qb,sb=quant_128x128_block(bnk.float())                                         # qb[N,K], sb[N//128,K//128]
    y=gemm_fp8_blockwise_nn_flydsl_kernel(qg,sg.t().contiguous(),qb,sb.t().contiguous())  # [M,K]
    dar=(g.float()@bnk.float()).bfloat16()                                          # bf16 dgrad ref
    s_tri=snr(da,y); s_bf=snr(dar,y); ok="PASS" if s_tri>=40 else "FAIL"
    print(f"[nn-dgrad {M}x{N}x{K}] vs Triton-dgrad={s_tri:6.2f}dB [{ok}] | vs bf16={s_bf:6.2f}dB")
    return s_tri>=40
cases=[(256,512,1024),(256,2048,1024),(512,1024,512),(384,512,256),(256,2048,7168)]
allok=all(test(*c) for c in cases)
print("=== NN-vs-TRITON ALL PASS ===" if allok else "=== SOME FAIL ===")
