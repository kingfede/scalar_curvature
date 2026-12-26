"""Run the three experiments and write data/*.npz; then draw figures/.

    python scripts/run_all.py              # everything (about 15 min on 2 CPU cores)
    python scripts/run_all.py --only A|B|C
    python scripts/run_all.py --quick      # smaller grids, a few minutes
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scalpol import evolution as EV  # noqa: E402
from scalpol import geometry as G  # noqa: E402
from scalpol import polarization as P  # noqa: E402

DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


# ------------------------------------------------------------------ A: Theorem B
def part_A(quick):
    N = 64 if quick else 128
    T = G.Torus(N)
    g = G.riemannian_example(T)
    rng = np.random.default_rng(1)
    x0 = (2.0, 1.0)
    out = {"x0": np.array(x0)}
    t0 = time.time()
    proj = P.KernelProjector(g, log=lambda s: print("A:", s, flush=True))
    print(f"A: projector assembled and factorized in {time.time() - t0:.0f} s", flush=True)
    shells = [(k, 1.4 * k) for k in (4, 5.6, 7.8, 11, 15.4, 21.5, 30, 42)] if not quick else \
        [(k, 1.4 * k) for k in (4, 5.6, 7.8, 11, 15.4, 21.5)]
    # (i) generic rough data: three independent components
    u0 = P.rough_tensor(T, 1.3, rng)
    u, _ = proj(u0)
    out["residual"] = np.array(np.abs(g.Rprime(u)).max() / np.abs(g.Rprime(u0)).max())
    print(f"A: |R'u| / |R'u0| = {float(out['residual']):.2e}", flush=True)
    for name, field in (("sol", u), ("raw", u0)):
        pol = P.polarization(g, field, x0, sigma=0.5, shells=shells)
        for k_, v in pol.items():
            out[f"{name}_{k_}"] = np.asarray(v)
    # (ii) sharpness: rough data along one fixed tensor direction
    t_dir = np.array([0.3, 1.0, -0.6])   # (h11, h12, h22)
    u1 = P.rough_tensor(T, 1.3, rng, direction=t_dir)
    v1, _ = proj(u1)
    pol = P.polarization(g, v1, x0, sigma=0.5, shells=shells)
    for k_, v in pol.items():
        out[f"line_{k_}"] = np.asarray(v)
    i0, j0 = int(round(x0[0] / (2 * math.pi / N))), int(round(x0[1] / (2 * math.pi / N)))
    y = P.hs_cholesky(g.g[:, :, i0, j0]) @ t_dir
    out["line_dir"] = y / np.linalg.norm(y)
    out["u0_h12"], out["u_h12"] = u0[0, 1], u[0, 1]
    np.savez(DATA / "partA.npz", **out)


# ------------------------------------------------------------------ B: conformal waves
def part_B(quick):
    N1, N2 = (1152, 256) if quick else (2304, 512)
    T = G.Torus(N1, N2)
    gL, gR = G.lorentzian_example(T), G.riemannian_example(T)
    CL = gL.reduction_coefficients(gL.g)
    CR = gR.reduction_coefficients(gR.g)
    a, alpha = math.pi, 0.6
    w0 = EV.singular_profile(T.x2, a, alpha)
    xs, W = EV.evolve_x1(T, CL, w0, np.zeros_like(w0))
    curves = EV.null_curves(G.lorentzian_components, a, xs[-1], n=1500)
    # residuals of the SAME w in both signatures: R'(g)(w g) with x1-derivatives by
    # fourth-order differences on the stored rows (spacing h) and x2-derivatives spectral
    h = xs[1] - xs[0]
    k = T.k2

    def dx2(F, o):
        return np.real(np.fft.ifft((1j * k) ** o * np.fft.fft(F, axis=-1), axis=-1))

    i = np.arange(2, len(xs) - 2)
    w_1 = (-W[i + 2] + 8 * W[i + 1] - 8 * W[i - 1] + W[i - 2]) / (12 * h)
    w_11 = (-W[i + 2] + 16 * W[i + 1] - 30 * W[i] + 16 * W[i - 1] - W[i - 2]) / (12 * h ** 2)
    w_12 = dx2(w_1, 1)
    w_2, w_22 = dx2(W[i], 1), dx2(W[i], 2)
    rows = (2 * i) % N1

    def residual(Cf):
        return (Cf["a11"][rows] * w_11 + Cf["a12"][rows] * w_12 + Cf["a22"][rows] * w_22
                + Cf["b1"][rows] * w_1 + Cf["b2"][rows] * w_2 + Cf["c0"][rows] * W[i])

    resL, resR = residual(CL), residual(CR)
    # local regularity of w along one front (before the two fronts meet again)
    expo = []
    for j in range(0, len(xs), 24):
        if xs[j] > 2.6:
            break
        x_front = np.interp(xs[j], curves[0][:, 0], curves[0][:, 1]) % (2 * math.pi)
        expo.append((xs[j], EV.local_exponent(T.x2, W[j], x_front)))
    np.savez(DATA / "partB.npz", xs=xs, x2=T.x2, W=W[::2].astype(np.float32), xs_store=xs[::2],
             resL=resL[::2].astype(np.float32), resR=resR[::2].astype(np.float32), xs_res=xs[i][::2],
             curve_p=curves[0], curve_m=curves[1], expo=np.array(expo), alpha=alpha, a=a)
    print(f"B: max |R'(g_L)(w g_L)| = {np.abs(resL).max():.3g}, max |R'(g_R)(w g_R)| = {np.abs(resR).max():.3g}",
          flush=True)


# ------------------------------------------------------------------ C: Theorem 13.5
def part_C(quick):
    # x1 step small enough that c = 2 stays well inside the RK4 stability region
    N1, N2 = (2304, 256) if quick else (4608, 512)
    T = G.Torus(N1, N2)
    a, alpha = math.pi, 0.6
    out = {"x2": T.x2, "a": a, "alpha": alpha}
    cases = [("riem", 0.5), ("riem", 1.0), ("riem", 2.0), ("lor", 1.0)]
    for sig, c in cases:
        g = G.riemannian_example(T) if sig == "riem" else G.lorentzian_example(T)
        C = g.reduction_coefficients(EV.E_c(T, c))
        w0 = EV.singular_profile(T.x2, a, alpha)
        xs, W = EV.evolve_x1(T, C, w0, np.zeros_like(w0))
        hp = EV.highpass(W, T.k2, N2 // 8)
        # distance of the singular support from the straight lines x2 = a +- c x1
        err = []
        for j in range(0, len(xs), 8):
            row = np.abs(hp[j])
            lines = [(a + sgn * c * xs[j]) % (2 * math.pi) for sgn in (+1, -1)]
            gap = abs(((lines[0] - lines[1]) + math.pi) % (2 * math.pi) - math.pi)
            if gap < 0.6:
                continue   # the two fronts overlap: the peak cannot be attributed
            for pred in lines:
                dist = np.abs(((T.x2 - pred) + math.pi) % (2 * math.pi) - math.pi)
                near = dist < 0.25
                if near.any() and dist.min() < 0.5:
                    jj = np.argmax(np.where(near, row, -1))
                    err.append(abs(((T.x2[jj] - pred) + math.pi) % (2 * math.pi) - math.pi))
        expo = []
        for j in range(0, len(xs), max(1, len(xs) // 48)):
            pred = (a + c * xs[j]) % (2 * math.pi)
            other = (a - c * xs[j]) % (2 * math.pi)
            if xs[j] > 0.05 and abs(((pred - other) + math.pi) % (2 * math.pi) - math.pi) < 0.8:
                continue   # the two fronts are too close to each other
            expo.append((xs[j], EV.local_exponent(T.x2, W[j], pred)))
        key = f"{sig}_c{c:g}"
        out[key + "_W"] = W[::2].astype(np.float32)
        out[key + "_xs"] = xs[::2]
        out[key + "_err"] = np.array(err)
        out[key + "_expo"] = np.array(expo)
        print(f"C {key}: max distance from straight rays {np.max(err):.4f} "
              f"(grid step {2 * math.pi / N2:.4f}), exponent {np.median(np.array(expo)[:, 1]):.2f}", flush=True)
    out["dx2"] = 2 * math.pi / N2
    np.savez(DATA / "partC.npz", **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["A", "B", "C"])
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    for name, fn in (("A", part_A), ("B", part_B), ("C", part_C)):
        if a.only in (None, name):
            fn(a.quick)
    if not a.no_figures:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import make_figures  # noqa: E402
        make_figures.main()
