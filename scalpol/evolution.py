"""Parts B and C: scalar reductions of R'(g) and their propagation.

For a fixed symmetric tensor field E, u = w E solves R'(g) u = f exactly when the
scalar w solves the second-order equation

    L_E w = a11 w_11 + a12 w_12 + a22 w_22 + b1 w_1 + b2 w_2 + c0 w = f

(coefficients from Metric2D.reduction_coefficients). Two choices of E matter:

* E = g (conformal perturbations, Corollaries 9.1 and 10.2): L_g w = -Delta_g w - R w,
  elliptic for a Riemannian g, a wave operator for a Lorentzian one;
* E = E_c with coordinates (h11, h12, h22) = (-c^2, 0, 1), i.e. the polarization
  (u1, u2, u3) = (h22, h12, h11) = (1, 0, -c^2) of Theorem 13.5: then u2 = 0 and
  u1 + u3/c^2 = 0, and the principal symbol of L is -(xi_1^2 - c^2 xi_2^2)/det g,
  in ANY signature: a real principal type operator with straight null bicharacteristics
  x2 -/+ c x1 = const.

When a11 does not vanish, L w = f is solved as an evolution in x1 (x2 periodic),
pseudo-spectral in x2, classical RK4 in x1.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import Torus


def E_c(T: Torus, c):
    """Constant tensor field with (h11, h12, h22) = (-c^2, 0, 1)."""
    E = np.zeros((2, 2) + T.N)
    E[0, 0] = -c ** 2
    E[1, 1] = 1.0
    return E


def singular_profile(x2, a, alpha):
    """Periodic profile, smooth except at x2 = a, where it behaves like |x2 - a|^alpha."""
    return np.abs(np.sin((x2 - a) / 2)) ** alpha


def evolve_x1(T: Torus, C, w0, v0, f=None, filt=True, store_every=1):
    """Solve L w = f for x1 in [0, L1), given w and w_1 at x1 = 0.

    The coefficient fields live on the full Torus grid; RK4 steps of h = 2 L1/N1
    use rows 2n (start), 2n+1 (half step), 2n+2 (end). Returns (x1 values, w rows)."""
    N1, N2 = T.N
    h = 2 * T.L[0] / N1
    k = T.k2
    kmax = np.abs(k).max()
    sig = np.exp(-36.0 * (np.abs(k) / kmax) ** 36) if filt else 1.0

    def d(fun, order):
        return np.real(np.fft.ifft((1j * k) ** order * np.fft.fft(fun)))

    def rhs(row, w, v):
        r = row % N1
        a11, a12, a22 = C["a11"][r], C["a12"][r], C["a22"][r]
        b1, b2, c0 = C["b1"][r], C["b2"][r], C["c0"][r]
        src = 0.0 if f is None else f[r]
        wv = v
        vv = -(a12 * d(v, 1) + a22 * d(w, 2) + b1 * v + b2 * d(w, 1) + c0 * w - src) / a11
        return wv, vv

    w, v = w0.copy(), v0.copy()
    xs, rows = [0.0], [w.copy()]
    n_steps = N1 // 2
    for n in range(n_steps):
        r0 = 2 * n
        k1w, k1v = rhs(r0, w, v)
        k2w, k2v = rhs(r0 + 1, w + 0.5 * h * k1w, v + 0.5 * h * k1v)
        k3w, k3v = rhs(r0 + 1, w + 0.5 * h * k2w, v + 0.5 * h * k2v)
        k4w, k4v = rhs(r0 + 2, w + h * k3w, v + h * k3v)
        w = w + h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if filt:
            w = np.real(np.fft.ifft(sig * np.fft.fft(w)))
            v = np.real(np.fft.ifft(sig * np.fft.fft(v)))
        if (n + 1) % store_every == 0:
            xs.append((n + 1) * h)
            rows.append(w.copy())
    return np.array(xs), np.array(rows)


def highpass(rows, k2, kc):
    """Part of each row with |k| > kc: concentrates where the row is singular."""
    F = np.fft.fft(rows, axis=-1)
    return np.real(np.fft.ifft(F * (np.abs(k2) > kc), axis=-1))


def track_peaks(x2, hp, n_peaks=2, min_sep=0.4):
    """x2 positions of the n largest local maxima of |hp| on each row."""
    out = []
    for row in np.abs(hp):
        idx = np.argsort(row)[::-1]
        chosen = []
        for i in idx:
            if all(min(abs(x2[i] - x2[j]), 2 * math.pi - abs(x2[i] - x2[j])) > min_sep for j in chosen):
                chosen.append(i)
            if len(chosen) == n_peaks:
                break
        out.append(sorted(x2[chosen]))
    return np.array(out)


def null_curves(components, x2_start, x1_end, n=2000):
    """The two null curves dx2/dx1 = s_pm(x) through (0, x2_start) of a Lorentzian
    metric given by components(x1, x2) -> (g11, g12, g22); s solves
    g11 + 2 g12 s + g22 s^2 = 0. RK4 in x1."""
    curves = []
    for sgn in (+1, -1):
        def slope(a, b):
            g11, g12, g22 = components(a, b)
            return (-g12 + sgn * math.sqrt(g12 ** 2 - g11 * g22)) / g22

        x1, x2 = 0.0, x2_start
        h = x1_end / n
        pts = [(x1, x2)]
        for _ in range(n):
            s1 = slope(x1, x2)
            s2 = slope(x1 + h / 2, x2 + h / 2 * s1)
            s3 = slope(x1 + h / 2, x2 + h / 2 * s2)
            s4 = slope(x1 + h, x2 + h * s3)
            x2 = x2 + h / 6 * (s1 + 2 * s2 + 2 * s3 + s4)
            x1 = x1 + h
            pts.append((x1, x2))
        curves.append(np.array(pts))
    return curves


def local_exponent(x2, row, center, width=0.35, kmin=8, kmax=None):
    """Local regularity at `center`: slope of log|windowed FFT| vs log k, which is
    about -(1 + alpha) for a |x - center|^alpha singularity."""
    d = (x2 - center + math.pi) % (2 * math.pi) - math.pi
    win = np.exp(-d ** 2 / (2 * width ** 2))
    F = np.abs(np.fft.rfft(win * row))
    k = np.arange(len(F))
    kmax = kmax or len(F) // 3
    sel = (k >= kmin) & (k <= kmax)
    # average over octave bins to remove oscillations
    edges = np.geomspace(kmin, kmax, 9)
    kc, Fc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (k >= a) & (k < b)
        if s.any():
            kc.append(np.sqrt(a * b))
            Fc.append(np.sqrt(np.mean(F[s] ** 2)))
    slope = np.polyfit(np.log(kc), np.log(Fc), 1)[0]
    return -slope - 1.0
