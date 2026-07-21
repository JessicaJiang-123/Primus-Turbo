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
    total_M=max(total_M,1)
    A=(torch.randn(total_M,K,device=dev)/math.sqrt(K))*2
    Bw=(torch.randn(G,N,K,device=dev)/math.sqrt(K))*2
    qA,sA=quant_1x128_rowblock(A)
    qB=torch.empty(G,N,K,dtype=FP8,device=dev); sB=torch.empty(G,Nb,Kb,device=dev)
    for g in range(G):
        q,s=quant_128x128_block(Bw[g]); qB[g]=q; sB[g]=s
    y_e=torch.zeros(total_M,N,dtype=torch.bfloat16,device=dev)
    for g in range(G):
        a,b=int(go[g].item()),int(go[g+1].item())
        if b>a: y_e[a:b]=gemm_fp8_blockwise_eager(qA[a:b],sA[a:b],qB[g],sB[g])
    y=gemm_fp8_blockwise_grouped_flydsl_kernel(qA,sA.t().contiguous(),qB,sB,go)
    # only compare rows that belong to a real (non-empty) expert
    g_snr=snr(y_e,y); ok="PASS" if g_snr>=40 else "FAIL"
    print(f"G={G:2} tok={str(tokens_per):32} K={K:5} N={N:4}: eager={g_snr:6.2f}dB [{ok}]")
    return g_snr>=40
cases=[
    ([0,256,256],2048,512),               # leading empty expert
    ([256,0,256],2048,512),               # middle empty expert
    ([256,256,0],2048,512),               # trailing empty expert
    ([0,0,512],2048,512),                 # two empty experts
    ([300,1,199,256,44],2048,512),        # imbalanced incl 1-token expert
    ([100,120,140,90,160,70,180,50],4096,256),  # 8 experts imbalanced (DSv4-ish)
    ([13,251,7,100],1024,256),            # tiny + non-aligned
    ([1024,1024],7168,2048),              # large DSv4-like K/N
]
allok=all(test(*c) for c in cases)
print("=== EDGE ALL PASS ===" if allok else "=== SOME FAIL ===")
