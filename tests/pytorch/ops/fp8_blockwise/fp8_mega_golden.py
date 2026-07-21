"""Eager fp8 128-blockwise (fp32 scale) GEMM golden + noise-floor derivation.
Establishes: (1) a correct reference for the FlyDSL kernel test, (2) the SNR
floor of 128-block fp8 vs bf16 -> the pass threshold the kernel must meet.
NT: A[M,K], B_T[N,K] (=B[K,N]^T), out[M,N]. A: 1x128 per-token scale. B: 128x128 block."""
import torch, math

FP8=torch.float8_e4m3fn
FP8_MAX=448.0

def quant_1x128_rowblock(x):  # x[M,K] -> fp8, scale[M, K//128] fp32 (per-token per-128chan)
    M,K=x.shape; assert K%128==0
    xb=x.reshape(M,K//128,128).float()
    amax=xb.abs().amax(dim=-1,keepdim=True).clamp(min=1e-8)      # [M,K//128,1]
    scale=(amax/FP8_MAX)                                          # dequant multiplier
    q=(xb/scale).clamp(-FP8_MAX,FP8_MAX).to(FP8)
    return q.reshape(M,K).contiguous(), scale.squeeze(-1).contiguous()  # scale[M,K//128]

def quant_128x128_block(w):  # w[N,K] -> fp8, scale[N//128, K//128] fp32 (128x128 block)
    N,K=w.shape; assert N%128==0 and K%128==0
    wb=w.reshape(N//128,128,K//128,128).float()
    amax=wb.abs().amax(dim=(1,3),keepdim=True).clamp(min=1e-8)    # [N//128,1,K//128,1]
    scale=(amax/FP8_MAX)
    q=(wb/scale).clamp(-FP8_MAX,FP8_MAX).to(FP8)
    return q.reshape(N,K).contiguous(), scale.reshape(N//128,K//128).contiguous()

def gemm_fp8_blockwise_eager(qA,sA,qB,sB):  # promotion reference (per-128-K block, fp32)
    M,K=qA.shape; N=qB.shape[0]; Kb=K//128
    acc=torch.zeros(M,N,dtype=torch.float32,device=qA.device)
    for kb in range(Kb):
        a=qA[:,kb*128:(kb+1)*128].float()          # [M,128]
        b=qB[:,kb*128:(kb+1)*128].float()          # [N,128]
        part=a@b.t()                                # [M,N] un-scaled fp8 partial
        saa=sA[:,kb][:,None]                        # [M,1]
        sbb=sB[:,kb].repeat_interleave(128)[None,:] # [1,N] (each 128-col block shares scale)
        acc+=part*(saa*sbb)                         # promotion: fp32 partial * sa*sb
    return acc.to(torch.bfloat16)

def snr(ref,act):
    ref=ref.float();act=act.float();p=(ref**2).mean();n=((ref-act)**2).mean()
    return 99.0 if n==0 else float(10*torch.log10(p/(n+1e-30)))

torch.manual_seed(0); dev="cuda"
print("=== fp8 128-blockwise(fp32 scale) GEMM: noise floor vs bf16 ===")
for (M,K,N) in [(512,2048,1024),(256,7168,2048),(128,4096,512),(384,1024,256)]:
    A=(torch.randn(M,K,device=dev)/math.sqrt(K))*2
    B=(torch.randn(N,K,device=dev)/math.sqrt(K))*2
    ref=(A.bfloat16().float()@B.bfloat16().float().t()).bfloat16()   # bf16 matmul golden
    qA,sA=quant_1x128_rowblock(A); qB,sB=quant_128x128_block(B)
    y=gemm_fp8_blockwise_eager(qA,sA,qB,sB)
    # sanity: dequant round-trip error of the quant itself
    dqA=(qA.reshape(M,K//128,128).float()*sA[:,:,None]).reshape(M,K)
    print(f"[{M}x{K}x{N}] fp8-blockwise vs bf16 SNR = {snr(ref,y):6.2f} dB | A-quant round-trip SNR = {snr(A,dqA):6.2f} dB")
