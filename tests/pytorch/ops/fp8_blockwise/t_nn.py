"""Validate the nn layout variant of gemm_fp8_blockwise_tile: C[M,N]=A[M,K]@B[K,N].
vs eager fp8 nn golden (same quant scheme) -> expect near-bit-exact (>=40dB)."""
import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch, math
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager_nn, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_nn_flydsl_kernel
def test(M,K,N,seed=0):
    torch.manual_seed(seed); dev="cuda"
    A=(torch.randn(M,K,device=dev)/math.sqrt(K))*2
    Bkn=(torch.randn(K,N,device=dev)/math.sqrt(K))*2          # B is [K,N] for nn
    ref=(A.bfloat16().float()@Bkn.bfloat16().float()).bfloat16()
    qA,sA=quant_1x128_rowblock(A)                            # qA[M,K], sA[M,Kb]
    qBkn,sBkn=quant_128x128_block(Bkn)                        # qBkn[K,N], sBkn[Kb,Nb]
    y_e=gemm_fp8_blockwise_eager_nn(qA,sA,qBkn,sBkn)
    # kernel wants A_scale [Kb,M] (transposed), B_scale [Nb,Kb] (transposed of [Kb,Nb])
    y=gemm_fp8_blockwise_nn_flydsl_kernel(qA,sA.t().contiguous(),qBkn,sBkn.t().contiguous())
    g=snr(y_e,y); b=snr(ref,y); ok="PASS" if g>=40 else "FAIL"
    print(f"[nn {M:4}x{K:5}x{N:4}] vs eager-fp8-nn={g:6.2f}dB [{ok}] | vs bf16={b:6.2f}dB")
    return g>=40
cases=[(256,2048,1024),(256,7168,2048),(512,4096,512),(384,2048,512),(128,1024,256),(640,2048,768),(256,2048,1024,7)]
allok=all(test(*c) for c in cases)
print("=== NN ALL PASS ===" if allok else "=== SOME FAIL ===")
