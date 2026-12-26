"""Draw figures/ from data/ (see run_all.py)."""
from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SCALPOL_DATA", ROOT / "data"))
FIG = Path(os.environ.get("SCALPOL_FIGURES", ROOT / "figures"))
FIG.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
C1, C2, C3, CG = "#1565c0", "#c62828", "#2e7d32", "#6a1b9a"


def letter(ax, s, dx=-0.18, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def piticks(ax, axis="both"):
    t = [0, math.pi, 2 * math.pi]
    lab = ["0", "π", "2π"]
    if axis in ("x", "both"):
        ax.set_xticks(t)
        ax.set_xticklabels(lab)
    if axis in ("y", "both"):
        ax.set_yticks(t)
        ax.set_yticklabels(lab)


# ------------------------------------------------------------------ A
def fig_A():
    p = DATA / "partA.npz"
    if not p.exists():
        return
    d = np.load(p)
    fig = plt.figure(figsize=(7.2, 5.6))
    # (a) 3D picture in a Hilbert-Schmidt orthonormal frame at x0
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    gv = d["sol_g"]
    e = d["sol_e"]
    vec = d["sol_vec"][:, -1, :, 2]                       # least singular direction, highest shell
    vec = vec * np.sign(np.sum(vec * e, 1))[:, None]
    ax.plot(*np.vstack([e, e[:1]]).T, color="0.3", lw=1.2, label="e(ξ), as ξ turns (theory)")
    ax.scatter(*vec.T, color=C2, s=10, label="least singular direction (measured)")
    ax.quiver(0, 0, 0, *gv, color=CG, lw=2, arrow_length_ratio=0.15)
    ax.text(*(1.12 * gv), "g", color=CG, fontsize=10, fontweight="bold")
    # the plane e(xi)^perp for one direction, with the measured singular ellipse
    it = len(d["sol_theta"]) // 6
    en = e[it]
    b1 = np.cross(en, [0.3, 0.5, 0.8]); b1 /= np.linalg.norm(b1)
    b2 = np.cross(en, b1)
    s_, t_ = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    P = s_[..., None] * b1 + t_[..., None] * b2
    ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], alpha=0.15, color=C1)
    lam = d["sol_lam"][it, -1]
    V = d["sol_vec"][it, -1]
    ang = np.linspace(0, 2 * math.pi, 100)
    ell = (np.sqrt(lam[0] / lam[0]) * np.cos(ang)[:, None] * V[:, 0] + np.sqrt(lam[1] / lam[0]) * np.sin(ang)[:, None] * V[:, 1])
    ax.plot(*ell.T, color=C1, lw=1.5, label="singular ellipse at one ξ (measured)")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title("Singular directions of a solution\n(symmetric 2-tensors at x₀)", pad=2)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.02), fontsize=6.5)
    ax.text2D(-0.12, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # (b) lambda3/lambda1 against |xi|
    ax = fig.add_subplot(2, 2, 2)
    k = d["sol_k"]
    ok = np.all(d["sol_lam"][:, :, 0] > 0, axis=0)   # shells with enough Fourier modes in every sector
    for name, cl, lab in (("raw", "0.5", "rough tensor u₀ (not a solution)"), ("sol", C2, "solution: R'(g)u = 0")):
        r = d[f"{name}_lam"][:, ok, 2] / d[f"{name}_lam"][:, ok, 0]
        ax.loglog(k[ok], np.median(r, 0), "o-", color=cl, ms=3.5, lw=1.3, label=lab)
        ax.fill_between(k[ok], np.percentile(r, 10, 0), np.percentile(r, 90, 0), color=cl, alpha=0.18, lw=0)
    ax.set_xticks([10, 20, 50])
    ax.set_xticklabels(["10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("|ξ|")
    ax.set_ylabel("smallest / largest eigenvalue")
    ax.set_title("The e(ξ) component is suppressed")
    ax.legend(loc="lower left")
    letter(ax, "b")

    # (c) angle between least singular direction and e(theta)
    ax = fig.add_subplot(2, 2, 3)
    th = d["sol_theta"]
    for js, cl in ((2, "#90caf9"), (4, "#42a5f5"), (-1, C1)):
        v = d["sol_vec"][:, js, :, 2]
        cosang = np.abs(np.sum(v * e, 1))
        ax.plot(np.degrees(th), np.degrees(np.arccos(np.clip(cosang, 0, 1))), color=cl, lw=1.3,
                label=f"|ξ| ≈ {k[js]:.0f}")
    gang = np.degrees(np.arccos(np.abs(e @ gv)))
    ax.axhline(np.median(gang), color=CG, lw=0.9, ls="--")
    ax.text(5, np.median(gang) + 2, "angle between e(ξ) and g: 45°, so g is never in e(ξ)^⊥", color=CG, fontsize=6.5)
    ax.set_ylim(0, 60)
    ax.set_xlabel("direction of ξ (degrees)")
    ax.set_ylabel("angle to e(ξ) (degrees)")
    ax.set_title("Least singular direction → e(ξ)")
    ax.legend(loc="upper right", ncol=3)
    letter(ax, "c")

    # (d) sharpness: data along one direction give a single line in e^perp
    ax = fig.add_subplot(2, 2, 4)
    if "line_lam" in d.files:
        lam = d["line_lam"][:, -1]
        v1 = d["line_vec"][:, -1, :, 0]
        t = d["line_dir"]
        pred = t[None, :] - (e @ t)[:, None] * e
        pred /= np.linalg.norm(pred, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(v1 * pred, 1)), 0, 1)))
        ax.semilogy(np.degrees(th), lam[:, 1] / lam[:, 0], color=C3, lw=1.3, label="2nd / 1st eigenvalue")
        ax2 = ax.twinx()
        ax2.plot(np.degrees(th), ang, color="0.4", lw=1.0, ls="--", label="angle to predicted line (right)")
        ax2.set_ylim(0, 30)
        ax2.set_ylabel("degrees")
        ax2.spines["top"].set_visible(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right")
    ax.set_xlabel("direction of ξ (degrees)")
    ax.set_title("Sharpness: one line of e(ξ)^⊥ is realized")
    letter(ax, "d")
    fig.subplots_adjust(hspace=0.55, wspace=0.45)
    fig.savefig(FIG / "theorem_B_confinement.png")
    plt.close(fig)


# ------------------------------------------------------------------ B
def fig_B():
    p = DATA / "partB.npz"
    if not p.exists():
        return
    d = np.load(p)
    x2, xs, W = d["x2"], d["xs_store"], d["W"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.imshow(W, origin="lower", aspect="auto", extent=[0, 2 * math.pi, xs[0], xs[-1]], cmap="RdBu_r")
    for cv in (d["curve_p"], d["curve_m"]):
        ax.plot(cv[:, 1] % (2 * math.pi), cv[:, 0], ",", color="k", alpha=0.6)
    ax.set_xlabel("x₂ (space)")
    ax.set_ylabel("x₁ (time)")
    ax.set_title("w, Lorentzian g\n(dots: null curves)")
    piticks(ax)
    letter(ax, "a", -0.3)
    vmax = float(np.percentile(np.abs(d["resR"]), 99.5))
    for j, (key, ttl) in enumerate((("resL", "|R'(g)(w g)|, Lorentzian g"), ("resR", "same w, Riemannian g"))):
        ax = axs[j + 1]
        im = ax.imshow(np.abs(d[key]) + 1e-6, origin="lower", aspect="auto",
                       extent=[0, 2 * math.pi, d["xs_res"][0], d["xs_res"][-1]], cmap="magma",
                       norm=LogNorm(vmin=vmax * 1e-5, vmax=vmax))
        ax.set_xlabel("x₂")
        ax.set_title(ttl)
        piticks(ax)
        if j == 0:
            ax.set_ylabel("x₁")
        else:
            ax.set_yticklabels([])
        letter(ax, "bc"[j], -0.12)
    fig.colorbar(im, ax=axs[1:], fraction=0.04, pad=0.02, label="|R'(g)(w g)|")
    fig.savefig(FIG / "conformal_waves.png")
    plt.close(fig)


# ------------------------------------------------------------------ C
def fig_C():
    p = DATA / "partC.npz"
    if not p.exists():
        return
    d = np.load(p)
    x2, a = d["x2"], float(d["a"])
    cases = [("riem_c0.5", "Riemannian g, c = 0.5"), ("riem_c1", "Riemannian g, c = 1"),
             ("riem_c2", "Riemannian g, c = 2"), ("lor_c1", "Lorentzian g, c = 1")]
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.55, wspace=0.12)
    for j, (key, ttl) in enumerate(cases):
        ax = fig.add_subplot(gs[0, j])
        W, xs = d[key + "_W"], d[key + "_xs"]
        c = float(key.split("_c")[1])
        ax.imshow(W, origin="lower", aspect="auto", extent=[0, 2 * math.pi, xs[0], xs[-1]], cmap="RdBu_r")
        for sgn in (+1, -1):
            xx = (a + sgn * c * xs) % (2 * math.pi)
            ax.plot(xx, xs, ",", color="k", alpha=0.5)
        ax.set_title(ttl, fontsize=8)
        ax.set_xlabel("x₂")
        piticks(ax)
        if j == 0:
            ax.set_ylabel("x₁")
            letter(ax, "a", -0.45)
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(gs[1, :2])
    dx = float(d["dx2"])
    errs = [d[k + "_err"] / dx for k, _ in cases]
    ax.boxplot(errs, tick_labels=[t.replace(" g, ", "\n") for _, t in cases], showfliers=True,
               flierprops=dict(markersize=2))
    ax.axhline(1, color="0.6", lw=0.8, ls=":")
    ax.set_ylabel("distance from the line\n(grid steps in x₂)")
    ax.set_title("Singular support vs x₂ = a ± c x₁")
    ax.tick_params(axis="x", labelsize=6.5)
    letter(ax, "b", -0.2)
    ax = fig.add_subplot(gs[1, 2:])
    cols = (C1, C2, C3, CG)
    for (k, ttl), cl in zip(cases, cols):
        ex = d[k + "_expo"]
        ax.plot(ex[:, 0], ex[:, 1], "o-", ms=3, lw=1.0, color=cl, label=ttl)
    ax.axhline(float(d["alpha"]), color="0.4", lw=0.8, ls="--")
    ax.text(0.1, float(d["alpha"]) + 0.3, "dashed: initial |x₂ − a|^0.6", fontsize=7, color="0.4")
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("x₁")
    ax.set_ylabel("local Hölder exponent")
    ax.set_title("Same strength all along the ray")
    ax.legend(loc="lower center", fontsize=6, ncol=2)
    letter(ax, "c", -0.2)
    fig.savefig(FIG / "theorem_13_5_rays.png")
    plt.close(fig)


def gif_C():
    p = DATA / "partC.npz"
    if not p.exists():
        return
    from PIL import Image
    d = np.load(p)
    W, xs, x2 = d["riem_c1_W"], d["riem_c1_xs"], d["x2"]
    frames = []
    for j in range(0, len(xs), max(1, len(xs) // 60)):
        fig, ax = plt.subplots(figsize=(4.4, 2.6), dpi=150)
        ax.plot(x2, W[j], color=C1, lw=1.2)
        for sgn in (+1, -1):
            ax.axvline((float(d["a"]) + sgn * xs[j]) % (2 * math.pi), color=C2, lw=0.8, ls="--")
        ax.set_ylim(W.min() - 0.1, W.max() + 0.1)
        ax.set_xlabel("x₂")
        ax.set_ylabel("w")
        piticks(ax, "x")
        ax.set_title(f"u = w·(1, 0, −c²), Riemannian g, c = 1:   x₁ = {xs[j]:.2f}", fontsize=8)
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.2, top=0.88)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(FIG / "rays.gif", save_all=True, append_images=frames[1:] + [frames[-1]] * 5, duration=110, loop=0)


def main():
    fig_A()
    fig_B()
    fig_C()
    gif_C()


if __name__ == "__main__":
    main()
