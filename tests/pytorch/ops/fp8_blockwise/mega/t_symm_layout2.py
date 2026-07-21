import sys
for p in ("/tmp/flydsl024","/workspace/Primus-Turbo"):
    if p not in sys.path: sys.path.insert(0,p)
import torch
from primus_turbo.flydsl.mega.symm_buffer import Workspace, align, BLOCK_M
kw=dict(num_ranks=8,num_experts=256,num_max_tokens_per_rank=8192,num_topk=8,hidden=7168)
wbf=Workspace(0,token_dtype=torch.bfloat16,has_scale=False,**kw)
wf8=Workspace(0,token_dtype=torch.bfloat16,has_scale=True,**kw)   # fp8 mega: bf16 dtype + scale
npt=wbf.num_max_pool_tokens
# bf16 path byte-identical
orig_l2=wbf.get_dispatch_token_pool_ptr()+align(npt*7168*2,BLOCK_M)
assert wbf._dispatch_scale_bytes()==0 and wbf.get_l2_token_buffer_ptr()==orig_l2, "bf16 changed!"
print(f"bf16 byte-identical OK: end={wbf.get_end_ptr()}")
# fp8: l2 is BF16-sized (npt*hidden*2) so bf16 combine fits; scale region present
exp_scale=align(npt*(7168//128)*4,BLOCK_M)
assert wf8._dispatch_scale_bytes()==exp_scale
l2_size=wf8.get_combine_token_buffer_ptr()-wf8.get_l2_token_buffer_ptr()
assert l2_size==align(npt*7168*2,BLOCK_M), f"l2 not bf16-sized: {l2_size} vs {align(npt*7168*2,BLOCK_M)}"
# scale sits between pool and l2
assert wf8.get_l2_token_buffer_ptr()==wf8.get_dispatch_scale_ptr()+exp_scale
print(f"fp8 unified OK: l2 bf16-sized={l2_size} scale={exp_scale} ({exp_scale//1024//1024}MB) end={wf8.get_end_ptr()}")
print("=== SYMM LAYOUT2 PASS ===")
