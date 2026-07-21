import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, math
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_grouped_flydsl_kernel
FP8=torch.float8_e4m3fn
def test(tokens_per, K, N, seed=0):
    torch.manual_seed(seed); dev="cuda"; G=len(tokens_per)
    go=torch.zeros(G+1,dtype=torch.int32,device=dev)
    go[1:]=torch.tensor(tokens_per,dtype=torch.int32,device=dev).cumsum(0)
    total_M=int(go[-1].item()); Nb=(N+127)//128; Kb=(K+127)//128
    A=(torch.randn(total_M,K,device=dev)/math.sqrt(K))*2
    Bw=(torch.randn(G,N,K,device=dev)/math.sqrt(K))*2
    qA,sA=quant_1x128_rowblock(A)   # sA[total_M,Kb]
    qB=torch.empty(G,N,K,dtype=FP8,device=dev); sB=torch.empty(G,Nb,Kb,device=dev)
    for g in range(G):
        q,s=quant_128x128_block(Bw[g]); qB[g]=q; sB[g]=s
    y_e=torch.empty(total_M,N,dtype=torch.bfloat16,device=dev)
    for g in range(G):
        a,b=int(go[g].item()),int(go[g+1].item())
        if b>a: y_e[a:b]=gemm_fp8_blockwise_eager(qA[a:b],sA[a:b],qB[g],sB[g])
    y=gemm_fp8_blockwise_grouped_flydsl_kernel(qA,sA.t().contiguous(),qB,sB,go)
    g_snr=snr(y_e,y); ok="PASS" if g_snr>=40 else "FAIL"
    print(f"grouped G={G} tok={tokens_per} K={K} N={N}: vs eager-golden={g_snr:6.2f}dB [{ok}] | y.norm={y.float().norm():.2f} e.norm={y_e.float().norm():.2f}")
    return g_snr>=40
cases=[([256,256],2048,512),([200,300,100],2048,512),([512],4096,1024),([128,384,256,100],1024,256)]
allok=all(test(*c) for c in cases)
print("=== GROUPED ALL PASS ===" if allok else "=== SOME FAIL ===")
