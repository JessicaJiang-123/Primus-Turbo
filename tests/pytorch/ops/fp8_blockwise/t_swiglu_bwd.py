"""Stage 2 validation: fp8 swiglu_backward vs (1) bf16 flydsl kernel, (2) eager fp8, (3) autograd."""
import sys
for p in ("/tmp/flydsl024", "/workspace/Primus-Turbo", "/workspace", "/workspace/fp8_mega_work"):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from primus_turbo.flydsl.mega.swiglu_kernel import swiglu_backward_flydsl_kernel
from swiglu_bwd_fp8_kernel import swiglu_backward_fp8_flydsl_kernel

dev = "cuda"


def snr(ref, act):
    ref = ref.float(); act = act.float()
    p = (ref ** 2).mean(); n = ((ref - act) ** 2).mean()
    return 99.0 if n == 0 else float(10 * torch.log10(p / (n + 1e-30)))


def eager_fp8(l1_out, grad_swiglu, probs, I):
    gate = l1_out[:, :I].float(); up = l1_out[:, I:].float()
    d = grad_swiglu.float() * probs[:, None]
    d_raw = grad_swiglu.float()
    gc = gate.clamp(-10, 10); uc = up.clamp(-10, 10)
    sig = torch.sigmoid(gc); s = gc * sig
    duc = d * s
    dsilu = sig * (1 + gc * (1 - sig))
    dgc = d * uc * dsilu
    mg = (gate == gc).float(); mu = (up == uc).float()
    dgate = dgc * mg; dup = duc * mu
    grad_x = torch.cat([dgate, dup], dim=1)
    grad_probs = (d_raw * s * uc).sum(dim=1)
    act_w = (s * uc * probs[:, None]).bfloat16()
    # quantize grad_x 1x128
    N, C = grad_x.shape; nb = C // 128
    tb = grad_x.view(N, nb, 128)
    amax = tb.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 448.0
    deq = ((tb / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).view(N, C)
    return grad_x, deq, grad_probs, act_w


def autograd_ref(l1_out, grad_swiglu, probs, I):
    xr = l1_out.float().clone().requires_grad_(True)
    pr = probs.float().clone().requires_grad_(True)
    gate = xr[:, :I].clamp(-10, 10); up = xr[:, I:].clamp(-10, 10)
    out = (torch.sigmoid(gate) * gate) * up * pr[:, None]
    out.backward(grad_swiglu.float())
    return xr.grad, pr.grad


def dequant(dx_fp8, dx_scale):
    N, C = dx_fp8.shape; nb = dx_scale.shape[1]
    return (dx_fp8.float().view(N, nb, 128) * dx_scale[:, :, None]).view(N, C)


def run(N, I, bf16_ok, seed=0):
    torch.manual_seed(seed)
    l1_out = (torch.randn(N, 2 * I, device=dev, dtype=torch.bfloat16) * 3.0)  # some values exceed +-10 -> exercise clamp
    grad_swiglu = (torch.randn(N, I, device=dev, dtype=torch.bfloat16) * 0.5)
    probs = (torch.rand(N, device=dev, dtype=torch.float32) * 1.5 + 0.2)
    ntb = torch.tensor([N // 256], dtype=torch.int32, device=dev)

    dx8, dxs, gg8, aw8 = swiglu_backward_fp8_flydsl_kernel(
        grad_swiglu, l1_out, ntb, probs, return_gate=True, return_act_w=True)
    dx8_deq = dequant(dx8, dxs)

    gx_e, deq_e, gp_e, aw_e = eager_fp8(l1_out, grad_swiglu, probs, I)
    gx_ag, gp_ag = autograd_ref(l1_out, grad_swiglu, probs, I)

    r = {
        "gl1_vs_eagerfp8": snr(deq_e, dx8_deq),
        "gl1_vs_autograd": snr(gx_ag, dx8_deq),
        "gprobs_vs_eagerfp8": snr(gp_e, gg8),
        "gprobs_vs_autograd": snr(gp_ag, gg8),
        "actw_vs_eagerfp8": snr(aw_e, aw8),
    }
    if bf16_ok:  # bf16 flydsl ref only on no-tail shapes (it has a latent OOB-load fault on tail)
        dx_bf, gg_bf, aw_bf = swiglu_backward_flydsl_kernel(
            grad_swiglu, l1_out, ntb, scale=probs, return_gate=True, return_act_w=True)
        r["gl1_vs_bf16kernel"] = snr(dx_bf, dx8_deq)
        r["gprobs_vs_bf16kernel"] = snr(gg_bf, gg8)
        r["actw_vs_bf16kernel"] = snr(aw_bf, aw8)
    return r


# bf16_ok=True only where I % cols_per_block(2048) == 0 (no tail -> bf16 ref safe).
SHAPES = [(256, 2048, True), (512, 2048, True), (256, 4096, True),
          (256, 256, False), (512, 1024, False), (768, 1536, False), (256, 2560, False), (512, 2688, False)]
print("shape            | gl1:bf16k eagerfp8 autograd | gprobs:bf16k eagerfp8 autograd | actw:bf16k eagerfp8")
allpass = True
for (N, I, bf16_ok) in SHAPES:
    r = run(N, I, bf16_ok)
    # gate = near-exact vs same-scheme eager-fp8 (kernel correctness); vs bf16/autograd is the
    # fp8-1x128 quant floor (~32 dB, like fwd's 28.6) -> informational, sanity >= 28.
    ok = (r["gl1_vs_eagerfp8"] >= 40 and r["gl1_vs_autograd"] >= 28 and
          r["gprobs_vs_eagerfp8"] >= 55 and r["gprobs_vs_autograd"] >= 55 and r["actw_vs_eagerfp8"] >= 55)
    if bf16_ok:
        ok = ok and r["gl1_vs_bf16kernel"] >= 28 and r["gprobs_vs_bf16kernel"] >= 55 and r["actw_vs_bf16kernel"] >= 55
    allpass = allpass and ok
    bk = lambda k: r.get(k, float('nan'))
    print(f"N={N:<4} I={I:<5}{'(nt)' if bf16_ok else '(tl)'}| "
          f"{bk('gl1_vs_bf16kernel'):8.2f} {r['gl1_vs_eagerfp8']:8.2f} {r['gl1_vs_autograd']:8.2f} | "
          f"{bk('gprobs_vs_bf16kernel'):8.2f} {r['gprobs_vs_eagerfp8']:8.2f} {r['gprobs_vs_autograd']:8.2f} | "
          f"{bk('actw_vs_bf16kernel'):8.2f} {r['actw_vs_eagerfp8']:8.2f}  {'PASS' if ok else 'FAIL'}")
print("=== ALL PASS ===" if allpass else "=== SOME FAIL ===")
