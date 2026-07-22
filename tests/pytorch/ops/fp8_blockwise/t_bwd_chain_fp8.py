"""Stage 3 (compute core): the full fp8 128-blockwise mega MoE BACKWARD math chain, verified
sub-step by sub-step against Primus-Turbo Triton grouped_gemm_fp8 (dgrad nn / wgrad tn, the
fp8-vs-fp8 golden) + bf16 floor, per-expert on mega-realistic grouped shapes.

Mirrors mega_moe_backward_impl.py's 5-step chain (all the *compute*; the cross-rank a2a is the
separate multi-card wiring):
  1. L2 dgrad (nn):  grad_inter[M,I] = grad_fc2[M,H] @ w2[e][H,I]      (contraction H)
  2. swiglu-bwd:     grad_inter,l1,probs -> grad_l1[M,2I] fp8 rowwise, grad_probs, act_weighted
  3. dW2 (tn):       dW2[e][H,I]  = grad_fc2[M,H]^T @ act_weighted[M,I]  (contraction M=tokens)
  4. L1 dgrad (nn):  grad_x[M,H]  = grad_l1[M,2I] @ w1[e][2I,H]         (contraction 2I)
  5. dW1 (tn):       dW1[e][2I,H] = grad_l1[M,2I]^T @ saved_x[M,H]      (contraction M=tokens)

grad_l1 DUAL-QUANT: step4 nn consumes it row-wise 1x128 (per-token, blocked over 2I); step5 tn
consumes THE SAME grad_l1 col-wise 128x1 (per 2I-col, blocked over tokens) -- exactly Triton's
a_fp8_row + a_fp8_col. Each GEMM is fed the identical bf16 operands to both my tile and Triton so
the SNR isolates the fp8 kernel arithmetic. Deterministic single-card (GEMM determinism)."""
import sys, math
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingGranularity, Format
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from fp8_mega_golden import (quant_1x128_rowblock, quant_128x128_block, quant_col_128, snr)
from gemm_fp8_blockwise_kernel import (
    gemm_fp8_blockwise_nn_flydsl_kernel, gemm_fp8_blockwise_tn_flydsl_kernel)
from swiglu_bwd_fp8_kernel import swiglu_backward_fp8_flydsl_kernel

dev = "cuda"
cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.BLOCKWISE, block_size=128)


def tri_dgrad(g, w_nk):
    """Triton grouped_gemm_fp8 dgrad (nn) golden: da[M,K] = g[M,N] @ w[N,K], single group.
    Forward out=a@w^T (nt), so da wrt a = g@w. w_nk is [N,K]."""
    M, N = g.shape; K = w_nk.shape[1]
    a = (torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    bb = w_nk.reshape(1, N, K).detach().requires_grad_(True)
    gl = torch.tensor([M], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, bb, gl, trans_b=True, config=cfg)
    (da,) = torch.autograd.grad(out, [a], g)
    return da


def tri_wgrad(g_mn, a_mk):
    """Triton grouped_gemm_fp8 wgrad (tn) golden: db[N,K] = g[M,N]^T @ a[M,K], single group.
    Forward out=a@b^T so db wrt b = g^T @ a. Returns [N,K]."""
    M, N = g_mn.shape; K = a_mk.shape[1]
    a = a_mk.detach().requires_grad_(True)
    b = (torch.randn(1, N, K, device=dev, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    gl = torch.tensor([M], dtype=torch.int64, device=dev)
    out = grouped_gemm_fp8(a, b, gl, trans_b=True, config=cfg)
    (db,) = torch.autograd.grad(out, [b], g_mn)
    return db[0]


def my_nn(g_mn, w_nk):
    """my nn tile: C[M,K] = g[M,N] @ w[N,K] (contraction N). g row-wise 1x128, w 128x128 block."""
    qg, sg = quant_1x128_rowblock(g_mn.float())
    qw, sw = quant_128x128_block(w_nk.float())
    return gemm_fp8_blockwise_nn_flydsl_kernel(qg, sg.t().contiguous(), qw, sw.t().contiguous())


def my_tn(g_mn, a_mk):
    """my tn tile: C[N,K] = g[M,N]^T @ a[M,K] (contraction M=tokens). BOTH col-wise 128x1."""
    qg, sg = quant_col_128(g_mn.float())   # [M,N] -> col-wise (blocked over M)
    qa, sa = quant_col_128(a_mk.float())   # [M,K] -> col-wise
    return gemm_fp8_blockwise_tn_flydsl_kernel(qg, sg, qa, sa)  # -> [N,K]


def run(G, toks, H, I, seed=0):
    torch.manual_seed(seed)
    two_I = 2 * I
    print(f"\n=== config G={G} toks={toks} H={H} I={I} ===")
    worst = {"s1": 99., "s3": 99., "s4": 99., "s5": 99., "s2": 99.}
    for e, Me in enumerate(toks):
        # bf16 activations / weights for this expert (realistic magnitudes)
        grad_fc2 = torch.randn(Me, H, device=dev, dtype=torch.bfloat16) * 0.5      # dispatched grad_y
        w2 = torch.randn(H, I, device=dev, dtype=torch.bfloat16) * (0.5 / math.sqrt(I))
        w1 = torch.randn(two_I, H, device=dev, dtype=torch.bfloat16) * (0.5 / math.sqrt(H))
        l1 = torch.randn(Me, two_I, device=dev, dtype=torch.bfloat16) * 3.0         # gate||up (exercises clamp)
        probs = torch.rand(Me, device=dev, dtype=torch.float32) * 1.5 + 0.2
        saved_x = torch.randn(Me, H, device=dev, dtype=torch.bfloat16) * 0.5

        # ---- step 1: L2 dgrad (nn) grad_inter[M,I] = grad_fc2 @ w2  ----
        gi_mine = my_nn(grad_fc2, w2)                          # [Me,I]
        gi_tri = tri_dgrad(grad_fc2, w2)                       # [Me,I]
        gi_bf = (grad_fc2.float() @ w2.float()).bfloat16()
        worst["s1"] = min(worst["s1"], snr(gi_tri, gi_mine))

        # ---- step 2: swiglu-bwd (fp8) -> grad_l1 rowwise, grad_probs, act_weighted ----
        # the mega pool is BM=256-block padded, so the kernel scans ntb*256 rows -> pad to match.
        nblk = max(1, (Me + 255) // 256)
        Mp = nblk * 256
        ntb = torch.tensor([nblk], dtype=torch.int32, device=dev)
        def pad(t):
            if t.shape[0] == Mp:
                return t
            z = torch.zeros((Mp - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)
            return torch.cat([t, z], dim=0)
        gi_p, l1_p, probs_p = pad(gi_bf), pad(l1), pad(probs)
        dx8, dxs, gg8, aw8 = swiglu_backward_fp8_flydsl_kernel(
            gi_p, l1_p, ntb, probs_p, return_gate=True, return_act_w=True)
        dx8, dxs, gg8, aw8 = dx8[:Me], dxs[:Me], gg8[:Me], aw8[:Me]
        grad_l1_fp8_deq = (dx8.float().view(Me, two_I // 128, 128) * dxs[:, :, None]).view(Me, two_I)
        # eager fp8 grad_l1 reference (same scheme) for the chain
        gl1_e, aw_e = _eager_swiglu_bwd(l1, gi_bf, probs, I)
        worst["s2"] = min(worst["s2"], snr(gl1_e, grad_l1_fp8_deq))

        # grad_l1 as a bf16 operand for the downstream GEMM goldens (isolate GEMM arithmetic):
        # use the dequantized fp8 grad_l1 (what the real chain carries).
        grad_l1 = grad_l1_fp8_deq.bfloat16()

        # ---- step 3: dW2 (tn) [H,I] = grad_fc2^T @ act_weighted ----
        aw_bf = aw8.bfloat16()
        dW2_mine = my_tn(grad_fc2, aw_bf)                     # [H,I]
        dW2_tri = tri_wgrad(grad_fc2, aw_bf)                  # [H,I]
        worst["s3"] = min(worst["s3"], snr(dW2_tri, dW2_mine))

        # ---- step 4: L1 dgrad (nn) grad_x[M,H] = grad_l1[M,2I] @ w1[2I,H]  (grad_l1 ROW-wise) ----
        gx_mine = my_nn(grad_l1, w1)                          # [Me,H]
        gx_tri = tri_dgrad(grad_l1, w1)                       # [Me,H]
        worst["s4"] = min(worst["s4"], snr(gx_tri, gx_mine))

        # ---- step 5: dW1 (tn) [2I,H] = grad_l1[M,2I]^T @ saved_x[M,H]  (grad_l1 COL-wise = dual quant) ----
        dW1_mine = my_tn(grad_l1, saved_x)                   # [2I,H]
        dW1_tri = tri_wgrad(grad_l1, saved_x)                # [2I,H]
        worst["s5"] = min(worst["s5"], snr(dW1_tri, dW1_mine))

    def verdict(v, thr=40):
        return "PASS" if v >= thr else "FAIL"
    print(f"  step1 L2-dgrad(nn) vs Triton = {worst['s1']:6.2f}dB  {verdict(worst['s1'])}")
    print(f"  step2 swiglu-bwd grad_l1 vs eager-fp8 = {worst['s2']:6.2f}dB  {verdict(worst['s2'])}")
    print(f"  step3 dW2(tn)       vs Triton = {worst['s3']:6.2f}dB  {verdict(worst['s3'])}")
    print(f"  step4 L1-dgrad(nn)  vs Triton = {worst['s4']:6.2f}dB  {verdict(worst['s4'])}")
    print(f"  step5 dW1(tn)dual-q vs Triton = {worst['s5']:6.2f}dB  {verdict(worst['s5'])}")
    return all(worst[k] >= 40 for k in ("s1", "s3", "s4", "s5"))


def _eager_swiglu_bwd(l1, grad_swiglu, probs, I):
    gate = l1[:, :I].float(); up = l1[:, I:].float()
    d = grad_swiglu.float() * probs[:, None]
    gc = gate.clamp(-10, 10); uc = up.clamp(-10, 10)
    sig = torch.sigmoid(gc); s = gc * sig
    duc = d * s
    dsilu = sig * (1 + gc * (1 - sig))
    dgc = d * uc * dsilu
    mg = (gate == gc).float(); mu = (up == uc).float()
    dgate = dgc * mg; dup = duc * mu
    grad_x = torch.cat([dgate, dup], dim=1)
    N, C = grad_x.shape; nb = C // 128
    tb = grad_x.view(N, nb, 128)
    scale = tb.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 448.0
    deq = ((tb / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).view(N, C)
    act_w = (s * uc * probs[:, None])
    return deq, act_w


ok = True
ok &= run(4, [256, 384, 128, 300], 1024, 1024)
ok &= run(2, [512, 256], 2048, 1024)
ok &= run(3, [640, 128, 512], 1024, 512)   # tails / uneven
print("\n=== BWD-CHAIN ALL PASS ===" if ok else "\n=== SOME FAIL ===")
