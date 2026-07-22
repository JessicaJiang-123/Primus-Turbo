"""Single-card verify of the ROW-wise 1x128 boundary quant (nn-dispatch of dy).
(1) kernel vs torch quant_1x128_rowblock (dequant SNR). (2) feed kernel-quant dy into the
nn (L2-dgrad) tile vs Triton grouped_gemm_fp8 golden."""
import sys, math
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from fp8_mega_golden import quant_1x128_rowblock, quant_128x128_block, snr
from gemm_fp8_blockwise_kernel import gemm_fp8_blockwise_nn_flydsl_kernel
from quant_row_fp8_kernel import quant_row_fp8_flydsl_kernel

dev = "cuda"
cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)


def deq_row(q, s):  # q[M,K] fp8, s[M,Kb] -> bf16 dequant
    M, K = q.shape; Kb = s.shape[1]
    return (q.float().view(M, Kb, 128) * s[:, :, None]).view(M, K)


def tri_dgrad(g, w_nk):  # da[M,K]=g[M,N]@w[N,K]
    M, N = g.shape; K = w_nk.shape[1]
    a = (torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    bb = w_nk.reshape(1, N, K).detach().requires_grad_(True)
    gl = torch.tensor([M], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, bb, gl, trans_b=True, config=cfg)
    (da,) = torch.autograd.grad(out, [a], g)
    return da


def run(M, H, I, seed=0):
    torch.manual_seed(seed)
    print(f"\n=== M={M} H(contract)={H} I(out)={I} ===")
    dy = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.5      # dispatched grad, bf16 pool
    w2 = torch.randn(H, I, device=dev, dtype=torch.bfloat16) * (0.5 / math.sqrt(I))

    qk, sk = quant_row_fp8_flydsl_kernel(dy)
    qt, st = quant_1x128_rowblock(dy.float())
    print(f"  row-quant kernel vs torch quant_1x128 (dequant) = {snr(deq_row(qt, st), deq_row(qk, sk)):6.2f} dB")

    # nn: grad_inter[M,I] = dy[M,H] @ w2[H,I] (contract H). dy row-wise (KERNEL), w2 128x128.
    # tile: nn(a[M,K=H], a_scale[Kb,M], b[K=H,N=I], b_scale[Nb,Kb]) -> [M,I]  (mirror chain my_nn)
    qw, sw = quant_128x128_block(w2.float())             # qw[H,I], sw[Hb,Ib]
    gi_mine = gemm_fp8_blockwise_nn_flydsl_kernel(qk, sk.t().contiguous(), qw, sw.t().contiguous())
    gi_tri = tri_dgrad(dy, w2)
    print(f"  L2-dgrad(nn) kernel-rowquant dy vs Triton = {snr(gi_tri, gi_mine):6.2f} dB")
    return snr(deq_row(qt, st), deq_row(qk, sk)), snr(gi_tri, gi_mine)


ok = True
for (M, H, I) in [(256, 2048, 1024), (512, 1024, 512), (256, 4096, 1024), (768, 2048, 2048)]:
    a, b = run(M, H, I)
    ok &= (a >= 40 and b >= 40)
print("\n=== ROW-QUANT " + ("ALL PASS ===" if ok else "SOME FAIL ==="))
