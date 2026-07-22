"""Step-1 verification: swiglu_backward_fp8's zero-cost bf16 grad_l1 dual carry.
Confirms (a) the emitted bf16 grad_l1 == trunc_bf16(true f32 dgate||dup) [~bf16 floor], and
(b) col_requant fed the DIRECT bf16 grad_l1 matches torch col-wise 128x1 quant of the true
grad_l1 -- i.e. the tn dW1 input is correct (and cleaner than the fp8 round-trip path)."""
import sys, math
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from fp8_mega_golden import quant_col_128, snr
from swiglu_bwd_fp8_kernel import swiglu_backward_fp8_flydsl_kernel

dev = "cuda"


def _eager_grad_l1(l1, grad_swiglu, probs, I):
    """True f32 grad_l1 = dgate||dup (pre-quant), matching the kernel math exactly."""
    gate = l1[:, :I].float(); up = l1[:, I:].float()
    d = grad_swiglu.float() * probs[:, None]
    gc = gate.clamp(-10, 10); uc = up.clamp(-10, 10)
    sig = torch.sigmoid(gc); s = gc * sig
    duc = d * s
    dsilu = sig * (1 + gc * (1 - sig))
    dgc = d * uc * dsilu
    mg = (gate == gc).float(); mu = (up == uc).float()
    return torch.cat([dgc * mg, duc * mu], dim=1)


def run(Me, H, I, seed=0):
    torch.manual_seed(seed)
    two_I = 2 * I
    grad_swiglu = torch.randn(Me, I, device=dev, dtype=torch.bfloat16) * 0.5
    l1 = torch.randn(Me, two_I, device=dev, dtype=torch.bfloat16) * 3.0  # exercises the +-10 clamp
    probs = torch.rand(Me, device=dev, dtype=torch.float32) * 1.5 + 0.2

    nblk = max(1, (Me + 255) // 256); Mp = nblk * 256
    ntb = torch.tensor([nblk], dtype=torch.int32, device=dev)
    def pad(t):
        if t.shape[0] == Mp: return t
        z = torch.zeros((Mp - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)
        return torch.cat([t, z], dim=0)
    gi_p, l1_p, probs_p = pad(grad_swiglu), pad(l1), pad(probs)

    dx8, dxs, gg8, aw8, gl1_bf = swiglu_backward_fp8_flydsl_kernel(
        gi_p, l1_p, ntb, probs_p, return_gate=True, return_act_w=True, return_grad_l1_bf16=True)
    gl1_bf = gl1_bf[:Me]

    gl1_true = _eager_grad_l1(l1, grad_swiglu, probs, I)                  # f32 reference
    # (a) emitted bf16 vs true f32
    s_bf = snr(gl1_true, gl1_bf.float())
    # cross-check the emitted bf16 IS the same values as the fp8-carry dequant (same dgate/dup)
    deq = (dx8[:Me].float().view(Me, two_I // 128, 128) * dxs[:Me][:, :, None]).view(Me, two_I)
    s_consistency = snr(gl1_bf.float(), deq)  # bf16 vs fp8-deq of the SAME quantity

    # (b) col_requant(bf16 grad_l1) vs torch col-wise 128x1 of the true grad_l1
    from col_requant_fp8_kernel import col_requant_fp8_flydsl_kernel
    q, sc = col_requant_fp8_flydsl_kernel(pad(gl1_bf))          # pad rows to 128 mult
    Mb = Mp // 128
    q_deq = (q.float().view(Mb, 128, two_I) * sc.view(Mb, 1, two_I)).view(Mp, two_I)[:Me]
    s_requant = snr(gl1_true, q_deq)  # includes one fp8 col-quant floor (~33dB expected)
    # rigorous: kernel col_requant vs torch quant_col_128 on the IDENTICAL bf16 tensor (isolates
    # kernel arithmetic -> should hit the ~49dB sub-step-3 number, proving the bf16 carry is consumed right)
    gl1_bf_p = pad(gl1_bf)
    tq, tsc = quant_col_128(gl1_bf_p)
    tq_deq = (tq.float().view(Mb, 128, two_I) * tsc.view(Mb, 1, two_I)).view(Mp, two_I)[:Me]
    s_arith = snr(tq_deq, q_deq)
    print(f"cfg Me={Me} H={H} I={I}: bf16-vs-f32={s_bf:6.2f}dB  bf16==fp8deq={s_consistency:6.2f}dB  "
          f"col_requant(bf16)-vs-true={s_requant:6.2f}dB  col_requant-arith(vs-torch)={s_arith:6.2f}dB")
    return s_bf, s_arith


ok = True
for (Me, H, I, sd) in [(256, 1024, 1024, 0), (300, 2048, 1024, 1), (640, 1024, 512, 2), (128, 1024, 512, 3)]:
    s_bf, s_arith = run(Me, H, I, sd)
    ok &= (s_bf >= 45 and s_arith >= 44)
print("\n=== STEP1 bf16 grad_l1 emit: PASS ===" if ok else "\n=== STEP1: CHECK THRESHOLDS ===")
