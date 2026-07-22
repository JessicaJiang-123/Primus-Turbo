"""Stage 1b: dense tn (wgrad) fp8 blockwise tile vs eager fp8 tn golden.
C[M,N] = A[K,M]^T @ B[K,N], both col-wise quantized (Triton wgrad recipe). Expect kernel==eager
~72dB (near bit-exact), and ~28dB vs bf16 (the fp8 col-wise quant floor)."""
import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace"):
    if p not in sys.path: sys.path.insert(0,p)
import torch
from fp8_mega_golden import quant_col_128, gemm_fp8_blockwise_eager_tn, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_tn_flydsl_kernel
dev="cuda"; torch.manual_seed(0)
import math
# (K=contraction/tokens, M=out rows, N=out cols). Include K-tail (not mult 128) + partial tiles.
shapes=[(512,256,512),(1024,512,1024),(2048,256,2048),(768,384,768),(640,256,512),(500,256,512)]
allpass=True
for (K,M,N) in shapes:
    A=(torch.randn(K,M,device=dev)/math.sqrt(K))*2   # [K,M] bf16-range
    B=(torch.randn(K,N,device=dev)/math.sqrt(K))*2   # [K,N]
    Ab=A.bfloat16(); Bb=B.bfloat16()
    ref=(Ab.float().t()@Bb.float()).bfloat16()       # bf16 wgrad golden
    qA,sA=quant_col_128(Ab); qB,sB=quant_col_128(Bb)
    y=gemm_fp8_blockwise_tn_flydsl_kernel(qA,sA,qB,sB)
    eg=gemm_fp8_blockwise_eager_tn(qA,sA,qB,sB)
    s_e=snr(eg,y); s_b=snr(ref,y)
    ok = s_e>=40.0
    allpass &= ok
    print(f"[K={K} M={M} N={N}] tn vs eager-fp8 = {s_e:6.2f}dB | tn vs bf16 = {s_b:6.2f}dB  {'PASS' if ok else 'FAIL'}")
print("=== ALL PASS ===" if allpass else "=== SOME FAIL ===")
