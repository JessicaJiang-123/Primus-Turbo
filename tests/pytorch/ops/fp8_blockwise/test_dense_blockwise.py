import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, math
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_flydsl_kernel
def test(M,K,N,seed=0):
    torch.manual_seed(seed); dev="cuda"
    A=(torch.randn(M,K,device=dev)/math.sqrt(K))*2
    B=(torch.randn(N,K,device=dev)/math.sqrt(K))*2
    qA,sA=quant_1x128_rowblock(A); qB,sB=quant_128x128_block(B)
    y_e=gemm_fp8_blockwise_eager(qA,sA,qB,sB)
    ref=(A.bfloat16().float()@B.bfloat16().float().t()).bfloat16()
    y=gemm_fp8_blockwise_flydsl_kernel(qA,sA.t().contiguous(),qB,sB)
    g=snr(y_e,y); b=snr(ref,y)
    ok="PASS" if g>=40 else "FAIL"
    print(f"[{M:4}x{K:5}x{N:4}] vs eager-golden={g:6.2f}dB [{ok}] | vs bf16={b:6.2f}dB")
    return g>=40
cases=[(256,2048,1024),(256,7168,2048),(512,4096,512),(384,2048,384),(128,1024,256),(640,2048,768),(256,2048,1024,7)]
allok=all(test(*c) for c in cases)
print("=== ALL PASS ===" if allok else "=== SOME FAIL ===")
