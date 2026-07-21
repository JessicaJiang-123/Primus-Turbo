"""launch-2 validate: random l1_out -> swiglu-fp8 kernel vs eager (clamp gate/up +-10,
silu(clamp gate)*clamp up [*weight], then 1x128 fp8 quant). dequant(kernel) vs eager act >=40dB."""
import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo","/workspace","/workspace/fp8_mega_work"):
    if p not in sys.path: sys.path.insert(0,p)
import torch
from fp8_mega_golden import quant_1x128_rowblock, snr
from primus_turbo.flydsl.mega.swiglu_fp8_kernel import swiglu_fp8_flydsl_kernel
CLAMP=10.0
def eager_swiglu(l1, I, w=None):
    gate=l1[:, :I].float().clamp(-CLAMP,CLAMP); up=l1[:, I:].float().clamp(-CLAMP,CLAMP)
    act=(gate*torch.sigmoid(gate))*up
    if w is not None: act=act*w[:,None]
    return act
def test(M, I, with_w=False, seed=0):
    torch.manual_seed(seed); dev="cuda"
    l1=(torch.randn(M,2*I,device=dev)*3).bfloat16()   # *3 to exercise the +-10 clamp
    w=(torch.rand(M,device=dev).float()+0.2) if with_w else None
    nb=torch.tensor([M//256],dtype=torch.int32,device=dev)
    act_e=eager_swiglu(l1,I,w)                                  # eager activation (f32, matches kernel)
    qe,se=quant_1x128_rowblock(act_e)                           # eager fp8 + scale (quant f32 act)
    afp8,asc=swiglu_fp8_flydsl_kernel(l1,nb,scale=(w if with_w else None))
    dqk=(afp8.reshape(M,I//128,128).float()*asc[:,:,None]).reshape(M,I)
    dqe=(qe.reshape(M,I//128,128).float()*se[:,:,None]).reshape(M,I)
    s_vs_eq=snr(dqe,dqk)          # kernel-fp8 vs eager-fp8 (same f32 act) -> correctness (>=40)
    s_vs_act=snr(act_e,dqk)       # dequant vs raw act -> 1x128 fp8 quant floor (informational)
    ok="PASS" if s_vs_eq>=40 else "FAIL"
    print(f"M={M} I={I} w={with_w}: kernel-fp8 vs eager-fp8={s_vs_eq:6.2f}dB [{ok}] | quant-floor vs act={s_vs_act:6.2f}dB")
    return s_vs_eq>=40
cases=[(256,512,False),(512,512,False),(256,2048,False),(256,512,True),(768,1024,True),(256,4096,False)]
allok=all(test(*c) for c in cases)
print("=== SWIGLU-FP8 ALL PASS ===" if allok else "=== SOME FAIL ===")
