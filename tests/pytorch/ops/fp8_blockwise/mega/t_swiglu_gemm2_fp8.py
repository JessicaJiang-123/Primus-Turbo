"""launch-2 -> launch-3 handoff: swiglu-fp8 output ([M,I] fp8 + [M,I//128] scale) feeds the
grouped fp8 GEMM2 (down proj). Validate composed kernel(swiglu->GEMM2) vs eager fp8 >=40dB.
This exercises the exact scale layout GEMM2's ScaleAf32Row (row-major) consumes."""
import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, gemm_fp8_blockwise_eager, snr
from primus_turbo.flydsl.mega.swiglu_fp8_kernel import swiglu_fp8_flydsl_kernel
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_grouped_flydsl_kernel
FP8=torch.float8_e4m3fn; CLAMP=10.0
def eager_swiglu(l1,I):
    g=l1[:,:I].float().clamp(-CLAMP,CLAMP); u=l1[:,I:].float().clamp(-CLAMP,CLAMP)
    return (g*torch.sigmoid(g))*u
def test(tokens_per,I,hidden,seed=0):
    torch.manual_seed(seed); dev="cuda"; G=len(tokens_per); B=256
    total_M=G*B                                    # padded pool: each expert one 256-block
    go=torch.arange(0,(G+1)*B,B,dtype=torch.int32,device=dev)
    Nb=hidden//128; Kb=I//128
    l1=torch.zeros(total_M,2*I,device=dev)
    for e in range(G):
        l1[e*B:e*B+tokens_per[e]]=torch.randn(tokens_per[e],2*I,device=dev)*3
    l1=l1.bfloat16()
    w2=(torch.randn(G,hidden,I,device=dev)/(I**0.5))*2
    w2f=torch.empty(G,hidden,I,dtype=FP8,device=dev); w2s=torch.empty(G,Nb,Kb,device=dev)
    for e in range(G):
        q,s=quant_128x128_block(w2[e]); w2f[e]=q; w2s[e]=s
    # kernel: swiglu-fp8 -> grouped fp8 GEMM2
    nb=torch.tensor([total_M//256],dtype=torch.int32,device=dev)
    afp8,asc=swiglu_fp8_flydsl_kernel(l1,nb)
    y=gemm_fp8_blockwise_grouped_flydsl_kernel(afp8,asc.contiguous(),w2f,w2s,go,a_scale_row_major=True)
    # eager: swiglu f32 -> quant -> eager fp8 GEMM per expert
    act=eager_swiglu(l1,I); qa,sa=quant_1x128_rowblock(act)
    ye=torch.zeros(total_M,hidden,dtype=torch.bfloat16,device=dev)
    for e in range(G):
        a,b=e*B,(e+1)*B
        ye[a:b]=gemm_fp8_blockwise_eager(qa[a:b],sa[a:b],w2f[e],w2s[e])
    s=snr(ye,y); ok="PASS" if s>=40 else "FAIL"
    print(f"tok={str(tokens_per):18} I={I} hid={hidden}: swiglu->GEMM2 vs eager fp8 = {s:6.2f}dB [{ok}]")
    return s>=40
cases=[([256,256],512,1024),([100,200],512,1024),([200,50,256],2048,512),([256,256,256,256],1024,2048)]
allok=all(test(*c) for c in cases)
print("=== SWIGLU->GEMM2 ALL PASS ===" if allok else "=== SOME FAIL ===")
