"""Part A: Theorem B (Riemannian background, linearized scalar curvature).

* rough symmetric 2-tensors with a power-law spectrum (singular everywhere);
* projection onto exact solutions of R'(g) u = 0:  u = u0 - R'(g)* phi with
  R'(g) R'(g)* phi = R'(g) u0  (a fourth-order elliptic equation, Section 9),
  solved directly (KernelProjector);
* measurement of the polarization at a point x0: windowed Fourier transform of
  u near x0, and, for each direction of xi and frequency shell, the 3x3 Hermitian
  matrix sum y y* of the tensor coefficients y in a Hilbert-Schmidt orthonormal
  frame at x0. Its eigenvectors are the directions in which u is singular there.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import Metric2D, Torus

SYM = ((0, 0), (0, 1), (1, 1))   # coordinates (h11, h12, h22)


def rough_scalar(T: Torus, p, rng):
    """Random real field with |F(k)| ~ |k|^{-p} (H^s exactly for s < p - 1 in 2D)."""
    k = np.sqrt(T.K1 ** 2 + T.K2 ** 2)
    amp = np.where(k > 0, np.maximum(k, 1.0) ** (-p), 0.0)
    F = amp * (rng.normal(size=T.N) + 1j * rng.normal(size=T.N))
    f = np.real(np.fft.ifft2(F))
    return f / f.std()


def rough_tensor(T: Torus, p, rng, direction=None):
    """Three independent rough components, or one rough scalar times a constant
    tensor `direction` = (h11, h12, h22)."""
    u = np.zeros((2, 2) + T.N)
    if direction is None:
        comps = [rough_scalar(T, p, rng) for _ in range(3)]
    else:
        s = rough_scalar(T, p, rng)
        comps = [direction[i] * s for i in range(3)]
    for (i, j), c in zip(SYM, comps):
        u[i, j] = c
        u[j, i] = c
    return u


def hs_cholesky(gx):
    """y = C h maps coordinates h = (h11, h12, h22) at a point to a Hilbert-Schmidt
    orthonormal frame (Riemannian g): HS(h, h') = (C h).(C h')."""
    gi = np.linalg.inv(gx)
    basis = [np.array([[1.0, 0], [0, 0]]), np.array([[0, 1.0], [1.0, 0]]), np.array([[0, 0], [0, 1.0]])]
    Gm = np.array([[np.einsum("ia,jb,ij,ab", gi, gi, a, b) for b in basis] for a in basis])
    Lc = np.linalg.cholesky(Gm)  # Gm = L L^T
    return Lc.T


def tensor_coords(t):
    return np.array([t[0, 0], t[0, 1], t[1, 1]])


def e_tensor(gx, xi):
    """e(rho) = xi (x) xi - |xi|_g^2 g, the principal symbol of -R'(g)* (Section 9)."""
    gi = np.linalg.inv(gx)
    n2 = xi @ gi @ xi
    return np.outer(xi, xi) - n2 * gx


def polarization(g: Metric2D, u, x0, sigma=0.45, n_dirs=36, shells=None):
    """Polarization matrices of u at x0.

    Returns a dict with, for each direction theta in [0, pi) and frequency shell,
    the eigenvalues (descending) and eigenvectors of M = sum y y* (y in the HS frame),
    and the predicted direction e(theta) in the same frame."""
    T = g.T
    i0 = int(round(x0[0] / (T.L[0] / T.N[0]))) % T.N[0]
    j0 = int(round(x0[1] / (T.L[1] / T.N[1]))) % T.N[1]
    gx = g.g[:, :, i0, j0]
    C = hs_cholesky(gx)
    # periodic Gaussian window centred at x0
    d1 = (T.X1 - T.x1[i0] + math.pi) % (2 * math.pi) - math.pi
    d2 = (T.X2 - T.x2[j0] + math.pi) % (2 * math.pi) - math.pi
    win = np.exp(-(d1 ** 2 + d2 ** 2) / (2 * sigma ** 2))
    Y = np.stack([np.fft.fft2(win * u[i, j]) for (i, j) in SYM])  # (3, N1, N2) coords h11, h12, h22
    Y = np.einsum("ab,bxy->axy", C, Y)                            # HS-orthonormal coordinates
    kk = np.sqrt(T.K1 ** 2 + T.K2 ** 2)
    ang = np.mod(np.arctan2(T.K2, T.K1), math.pi)                 # xi and -xi give the same e(xi)
    if shells is None:
        shells = [(k, 1.4 * k) for k in (6, 8.4, 11.8, 16.5, 23, 32, 45, 63, 88)]
    thetas = (np.arange(n_dirs) + 0.5) * math.pi / n_dirs
    out = {"theta": thetas, "shells": np.array(shells), "lam": [], "vec": [], "e": [], "g": None}
    for th in thetas:
        dth = math.pi / n_dirs / 2
        sector = np.abs(((ang - th + math.pi / 2) % math.pi) - math.pi / 2) <= dth
        xi = np.array([math.cos(th), math.sin(th)])
        e = C @ tensor_coords(e_tensor(gx, xi))
        out["e"].append(e / np.linalg.norm(e))
        lam_t, vec_t = [], []
        for (ka, kb) in shells:
            sel = sector & (kk >= ka) & (kk < kb)
            y = Y[:, sel]
            M = (y @ y.conj().T).real   # u real: the imaginary part cancels between xi and -xi
            w, v = np.linalg.eigh(M)
            lam_t.append(w[::-1])
            vec_t.append(v[:, ::-1])
        out["lam"].append(lam_t)
        out["vec"].append(vec_t)
    gvec = C @ tensor_coords(gx)
    out["g"] = gvec / np.linalg.norm(gvec)
    out["lam"] = np.array(out["lam"])      # (n_dirs, n_shells, 3)
    out["vec"] = np.array(out["vec"])      # (n_dirs, n_shells, 3, 3), columns = eigenvectors
    out["e"] = np.array(out["e"])
    out["k"] = np.sqrt(np.array(shells)[:, 0] * np.array(shells)[:, 1])
    return out


class KernelProjector:
    """Exact projection onto solutions of R'(g) u = 0 on a small grid: the matrix of
    R'(g) R'(g)* is assembled column by column and LU-factorized once, then
    u = u0 - R'(g)* phi with R'(g) R'(g)* phi = R'(g) u0 for any number of u0.
    (Iterative solvers converge poorly for this fourth-order, variable-coefficient
    operator; a direct solve is exact to rounding on grids up to about 128 x 128.)"""

    def __init__(self, g: Metric2D, log=None):
        import scipy.linalg as sla
        T = g.T
        n = T.N[0] * T.N[1]
        A = np.empty((n, n))
        e = np.zeros(n)
        for j in range(n):
            e[j] = 1.0
            A[:, j] = g.Rprime(g.Rprime_adj(e.reshape(T.N))).ravel()
            e[j] = 0.0
            if log and j % 2000 == 0:
                log(f"assembling column {j}/{n}")
        self.lu = sla.lu_factor(A, overwrite_a=True, check_finite=False)
        self.g = g
        self._sla = sla

    def __call__(self, u0):
        g = self.g
        rhs = g.Rprime(u0).ravel()
        phi = self._sla.lu_solve(self.lu, rhs, check_finite=False).reshape(g.T.N)
        return u0 - g.Rprime_adj(phi), phi
