"""Single-card verify of the col-wise 128x1 re-quant pass (sub-step 3).
(1) kernel col-quant vs torch quant_col_128 (dequant SNR, should be ~99 = bit-exact scheme).
(2) feed kernel col-quant grad_l1 into the tn (dW1) tile vs Triton grouped_gemm_fp8 golden."""
import sys, math
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from fp8_mega_golden import quant_col_128, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_tn_flydsl_kernel
from col_requant_fp8_kernel import col_requant_fp8_flydsl_kernel

dev = "cuda"
cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)


def deq_col(q, s):  # q[M,F] fp8, s[Mb,F] -> bf16 dequant (col-wise, per-128-token block)
    M, F = q.shape; Mb = s.shape[0]
    out = q.float().view(Mb, 128, F) * s[:, None, :]
    return out.view(M, F)


def tri_wgrad(g_mn, a_mk):
    M, N = g_mn.shape; K = a_mk.shape[1]
    a = a_mk.detach().requires_grad_(True)
    b = (torch.randn(1, N, K, device=dev, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    gl = torch.tensor([M], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, b, gl, trans_b=True, config=cfg)
    (db,) = torch.autograd.grad(out, [b], g_mn)
    return db[0]


def run(M, F, H, seed=0):
    torch.manual_seed(seed)
    print(f"\n=== M={M} F(2I)={F} H={H} ===")
    grad_l1 = torch.randn(M, F, device=dev, dtype=torch.bfloat16) * 2.0
    saved_x = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.5

    # (1) kernel col-quant vs torch quant_col_128
    qk, sk = col_requant_fp8_flydsl_kernel(grad_l1)
    qt, st = quant_col_128(grad_l1.float())  # [M,F] fp8, [Mb,F] f32
    d_k = deq_col(qk, sk); d_t = deq_col(qt.to(qk.dtype) if qt.dtype != qk.dtype else qt, st)
    print(f"  col-quant kernel vs torch quant_col_128 (dequant) = {snr(d_t, d_k):6.2f} dB")

    # (2) dW1 tn: [F,H] = grad_l1[M,F]^T @ saved_x[M,H]. grad_l1 col-quant via KERNEL,
    # saved_x col-quant via torch (isolates the kernel's grad_l1 col-quant arithmetic).
    qx, sx = quant_col_128(saved_x.float())
    dW1_mine = gemm_fp8_blockwise_tn_flydsl_kernel(qk, sk, qx, sx)      # kernel grad_l1 + torch saved_x
    dW1_tri = tri_wgrad(grad_l1, saved_x)
    print(f"  dW1(tn) kernel-colquant grad_l1 vs Triton = {snr(dW1_tri, dW1_mine):6.2f} dB")
    return snr(d_t, d_k), snr(dW1_tri, dW1_mine)


ok = True
for (M, F, H) in [(256, 2048, 1024), (512, 2048, 1024), (256, 1024, 512), (768, 4096, 1024)]:
    a, b = run(M, F, H)
    ok &= (a >= 40 and b >= 40)
print("\n=== COL-REQUANT " + ("ALL PASS ===" if ok else "SOME FAIL ==="))
