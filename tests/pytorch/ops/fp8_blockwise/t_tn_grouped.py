"""Single-card GROUPED variable-K blockwise tn wgrad vs Triton grouped_gemm_fp8 wgrad.
Builds a 256-padded (zeroed) m-grouped pool, col-wise-128 quantizes both operands, runs the
new grouped variable-K blockwise tn kernel, and compares each expert's C[g]=A_g^T@B_g to the
Triton fp8 wgrad on that expert's REAL tokens. Expect ~45-50 dB (two independent fp8 impls).
Covers 256-aligned + partial-tail (real not 128-multiple) per-expert token counts (the crux)."""
import sys, math
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from fp8_mega_golden import quant_col_128, snr
from gemm_fp8_blockwise_tn_grouped import gemm_fp8_blockwise_tn_grouped_flydsl_kernel

dev = "cuda"
torch.manual_seed(0)
cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)


def tri_wgrad(g_real, a_real):
    """Triton fp8 wgrad db[N,Kf] = g_real[Me,N]^T @ a_real[Me,Kf] via grouped_gemm_fp8 autograd."""
    Me, Kf = a_real.shape
    a = a_real.detach().clone().requires_grad_(True)
    b = (torch.zeros(1, g_real.shape[1], Kf, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
    gl = torch.tensor([Me], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, b, gl, trans_b=True, config=cfg)   # [Me, N]
    (db,) = torch.autograd.grad(out, [b], g_real)                # db[1,N,Kf]
    return db[0]                                                 # [N, Kf]


def run(real_toks, N, Kf, tag):
    G = len(real_toks)
    pad = [((m + 255) // 256) * 256 for m in real_toks]
    offs = [0]
    for p in pad:
        offs.append(offs[-1] + p)
    total_M = offs[-1]
    OUT_M, OUT_N = N, Kf

    A = torch.zeros(total_M, OUT_M, device=dev, dtype=torch.bfloat16)   # grad_out (stacked, padded)
    B = torch.zeros(total_M, OUT_N, device=dev, dtype=torch.bfloat16)   # act (stacked, padded)
    reals = []
    for e, (m, o) in enumerate(zip(real_toks, offs[:-1])):
        ge = (torch.randn(m, OUT_M, device=dev, dtype=torch.bfloat16) * 0.5)
        ae = (torch.randn(m, OUT_N, device=dev, dtype=torch.bfloat16) * 0.5)
        A[o:o + m] = ge
        B[o:o + m] = ae
        reals.append((ge, ae))

    qA, sA = quant_col_128(A)   # qA[total_M,OUT_M] E4M3, sA[total_M//128, OUT_M] f32
    qB, sB = quant_col_128(B)
    group_offs = torch.tensor(offs, dtype=torch.int32, device=dev)

    C = gemm_fp8_blockwise_tn_grouped_flydsl_kernel(qA, sA, qB, sB, group_offs, OUT_M, OUT_N, G)

    worst = 99.0
    for e, (ge, ae) in enumerate(reals):
        ref = tri_wgrad(ge, ae).float()          # [N, Kf]
        mine = C[e * OUT_M:(e + 1) * OUT_M]       # [N, Kf]
        s = snr(ref, mine)
        worst = min(worst, s)
    ok = worst >= 40
    print(f"{tag}: real={real_toks} pad={pad} N={N} Kf={Kf} -> grouped-tn vs Triton (worst) = "
          f"{worst:6.2f}dB  {'PASS' if ok else 'FAIL'}  (mine_norm={C.float().norm():.1f})", flush=True)
    return ok


ok = True
ok &= run([256, 512], 512, 512, "2grp-aligned")
ok &= run([256], 512, 512, "single-aligned")
ok &= run([200, 300, 100], 512, 512, "3grp-partial-tail")   # real not 128-mult -> variable-K tail
ok &= run([384, 128, 256], 512, 2048, "3grp-dsv4ish-Kf2048")
ok &= run([640], 256 * 2, 256, "single-640-tail")
print("=== ALL PASS ===" if ok else "=== SOME FAIL ===", flush=True)
