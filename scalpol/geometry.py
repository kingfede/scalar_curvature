"""Two-dimensional metrics on the torus [0, 2 pi)^2 and the linearized scalar
curvature, computed pseudo-spectrally.

Conventions follow F. Ferri, "Geometric radiation", Section 9:

    R'(g) u   = div div u - Delta_g tr_g u - <Ric(g), u>_HS,
    R'(g)* phi = Hess phi - (Delta_g phi) g - phi Ric(g),

with Delta_g = g^{ij} nabla_i nabla_j (so Delta_g = -|xi|^2 at the symbol level),
<u, v>_HS = g^{ia} g^{jb} u_ij v_ab, and in dimension two Ric(g) = R(g) g / 2.
Everything is signature-agnostic: g may be Riemannian or Lorentzian.

Symmetric 2-tensors are arrays of shape (2, 2, N1, N2); index 0 is x1, 1 is x2.
"""
from __future__ import annotations

import math

import numpy as np


class Torus:
    def __init__(self, N1, N2=None, L1=2 * math.pi, L2=2 * math.pi):
        N2 = N1 if N2 is None else N2
        self.N = (N1, N2)
        self.L = (L1, L2)
        self.x1 = np.arange(N1) * L1 / N1
        self.x2 = np.arange(N2) * L2 / N2
        self.X1, self.X2 = np.meshgrid(self.x1, self.x2, indexing="ij")
        self.k1 = 2 * math.pi * np.fft.fftfreq(N1, d=L1 / N1)
        self.k2 = 2 * math.pi * np.fft.fftfreq(N2, d=L2 / N2)
        self.K1, self.K2 = np.meshgrid(self.k1, self.k2, indexing="ij")

    def d(self, f, axis):
        """Spectral derivative along axis 0 (x1) or 1 (x2) of the last two dims."""
        F = np.fft.fft2(f)
        K = self.K1 if axis == 0 else self.K2
        return np.real(np.fft.ifft2(1j * K * F)) if np.isrealobj(f) else np.fft.ifft2(1j * K * F)

    def grad(self, f):
        F = np.fft.fft2(f)
        out = [np.fft.ifft2(1j * K * F) for K in (self.K1, self.K2)]
        return [o.real for o in out] if np.isrealobj(f) else out


class Metric2D:
    """A smooth metric g_ij(x) on a Torus, given by arrays (g11, g12, g22)."""

    def __init__(self, torus: Torus, g11, g12, g22):
        self.T = torus
        self.g = np.array([[g11, g12], [g12, g22]], dtype=float)
        self.det = g11 * g22 - g12 ** 2
        if np.any(self.det == 0):
            raise ValueError("degenerate metric")
        self.ginv = np.array([[g22, -g12], [-g12, g11]]) / self.det
        self.sqrt = np.sqrt(np.abs(self.det))
        self.signature = "riemannian" if np.all(self.det > 0) and np.all(g11 > 0) else (
            "lorentzian" if np.all(self.det < 0) else "mixed")
        # dg[k, i, j] = d_k g_ij
        self.dg = np.array([[[torus.d(self.g[i, j], k) for j in range(2)] for i in range(2)] for k in range(2)])
        # Gamma[k, i, j] = Gamma^k_ij = 1/2 g^{kl} (d_i g_lj + d_j g_li - d_l g_ij)
        G = np.zeros((2, 2, 2) + torus.N)
        for k in range(2):
            for i in range(2):
                for j in range(2):
                    G[k, i, j] = 0.5 * sum(self.ginv[k, l] * (self.dg[i, l, j] + self.dg[j, l, i] - self.dg[l, i, j])
                                           for l in range(2))
        self.Gamma = G
        self.R = self._scalar_curvature()

    # ------------------------------------------------------------------ curvature
    def _scalar_curvature(self):
        T, G, gi = self.T, self.Gamma, self.ginv
        dG = np.array([[[[T.d(G[k, i, j], m) for j in range(2)] for i in range(2)] for k in range(2)] for m in range(2)])
        # Ric_ij = d_k G^k_ij - d_j G^k_ik + G^k_kl G^l_ij - G^k_jl G^l_ik
        Ric = np.zeros((2, 2) + T.N)
        for i in range(2):
            for j in range(2):
                s = 0.0
                for k in range(2):
                    s = s + dG[k, k, i, j] - dG[j, k, i, k]
                    for l in range(2):
                        s = s + G[k, k, l] * G[l, i, j] - G[k, j, l] * G[l, i, k]
                Ric[i, j] = s
        self.Ric = Ric
        return sum(gi[i, j] * Ric[i, j] for i in range(2) for j in range(2))

    # ------------------------------------------------------------------ algebra
    def trace(self, u):
        return sum(self.ginv[i, j] * u[i, j] for i in range(2) for j in range(2))

    def hs(self, u, v):
        gi = self.ginv
        return sum(gi[i, a] * gi[j, b] * u[i, j] * v[a, b]
                   for i in range(2) for j in range(2) for a in range(2) for b in range(2))

    def integrate(self, f):
        T = self.T
        return float(np.sum(f * self.sqrt)) * (T.L[0] / T.N[0]) * (T.L[1] / T.N[1])

    # ------------------------------------------------------------------ operators
    def laplacian(self, f):
        """Delta_g f = |g|^{-1/2} d_i (|g|^{1/2} g^{ij} d_j f) (the wave operator if Lorentzian)."""
        T = self.T
        df = T.grad(f)
        flux = [self.sqrt * (self.ginv[i, 0] * df[0] + self.ginv[i, 1] * df[1]) for i in range(2)]
        return (T.d(flux[0], 0) + T.d(flux[1], 1)) / self.sqrt

    def divdiv(self, u):
        """nabla^i nabla^j u_ij."""
        T, G, gi = self.T, self.Gamma, self.ginv
        du = np.array([[[T.d(u[i, j], k) for j in range(2)] for i in range(2)] for k in range(2)])
        # nabla_k u_ij
        nu = np.zeros_like(du)
        for k in range(2):
            for i in range(2):
                for j in range(2):
                    nu[k, i, j] = du[k, i, j] - sum(G[l, k, i] * u[l, j] + G[l, k, j] * u[i, l] for l in range(2))
        v = [sum(gi[i, k] * nu[k, i, j] for i in range(2) for k in range(2)) for j in range(2)]  # (div u)_j
        flux = [self.sqrt * (gi[i, 0] * v[0] + gi[i, 1] * v[1]) for i in range(2)]
        return (T.d(flux[0], 0) + T.d(flux[1], 1)) / self.sqrt

    def Rprime(self, u):
        """Linearized scalar curvature R'(g) u."""
        tr = self.trace(u)
        return self.divdiv(u) - self.laplacian(tr) - 0.5 * self.R * tr

    def Rprime_adj(self, phi):
        """Formal adjoint R'(g)* phi = Hess phi - (Delta_g phi) g - phi Ric(g)."""
        T, G = self.T, self.Gamma
        dphi = T.grad(phi)
        H = np.zeros((2, 2) + T.N)
        for i in range(2):
            for j in range(2):
                H[i, j] = T.d(dphi[j], i) - sum(G[k, i, j] * dphi[k] for k in range(2))
        lap = self.laplacian(phi)
        return H - (lap + 0.5 * self.R * phi)[None, None] * self.g

    def lie_derivative(self, X):
        """(L_X g)_ij = X^k d_k g_ij + g_kj d_i X^k + g_ik d_j X^k for a vector field X = (X1, X2)."""
        T = self.T
        dX = [[T.d(X[k], i) for i in range(2)] for k in range(2)]  # dX[k][i] = d_i X^k
        out = np.zeros((2, 2) + T.N)
        for i in range(2):
            for j in range(2):
                out[i, j] = sum(X[k] * self.dg[k, i, j] + self.g[k, j] * dX[k][i] + self.g[i, k] * dX[k][j]
                                for k in range(2))
        return out

    # ------------------------------------------------------------------ scalar reductions
    def reduction_coefficients(self, E):
        """For a fixed symmetric tensor field E, the scalar operator
            L w = R'(g)(w E) = a11 w_11 + a12 w_12 + a22 w_22 + b1 w_1 + b2 w_2 + c0 w
        Its coefficient fields are recovered exactly by applying R'(g)(. E) to six
        periodic probes exp(i k.x), k in {(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)}."""
        T = self.T
        ks = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]
        rows, rhs = [], []
        for k1, k2 in ks:
            ph = np.exp(1j * (k1 * T.X1 + k2 * T.X2))
            Lph = self._Rprime_complex(ph[None, None] * E) / ph
            rows.append([-(k1 ** 2), -(k1 * k2), -(k2 ** 2), 1j * k1, 1j * k2, 1.0])
            rhs.append(Lph)
        A = np.array(rows, dtype=complex)
        b = np.stack(rhs)  # (6, N1, N2)
        sol = np.linalg.solve(A, b.reshape(6, -1)).reshape((6,) + T.N)
        names = ("a11", "a12", "a22", "b1", "b2", "c0")
        return {n: sol[i].real for i, n in enumerate(names)}

    def _Rprime_complex(self, u):
        return self.Rprime(u.real) + 1j * self.Rprime(u.imag)


def apply_reduction(T: Torus, C, w):
    """Apply L w with the coefficient fields of reduction_coefficients (periodic w)."""
    W = np.fft.fft2(w)
    d = lambda K: np.real(np.fft.ifft2(K * W))  # noqa: E731
    return (C["a11"] * d(-T.K1 ** 2) + C["a12"] * d(-T.K1 * T.K2) + C["a22"] * d(-T.K2 ** 2)
            + C["b1"] * d(1j * T.K1) + C["b2"] * d(1j * T.K2) + C["c0"] * w)


# ------------------------------------------------------------------ example metrics
def riemannian_components(x1, x2, eps=1.0):
    """(g11, g12, g22) of a smooth, genuinely curved Riemannian metric on the torus."""
    g11 = 1.0 + 0.30 * eps * np.sin(x1) * np.cos(x2)
    g12 = 0.20 * eps * np.sin(x1 + x2)
    g22 = 1.0 + 0.25 * eps * np.cos(x1) + 0.15 * eps * np.sin(2 * x2)
    return g11, g12, g22


def lorentzian_components(x1, x2, eps=1.0):
    """The same metric with the sign of g11 flipped: Lorentzian, x1 timelike."""
    g11, g12, g22 = riemannian_components(x1, x2, eps)
    return -g11, g12, g22


def riemannian_example(T: Torus, eps=1.0):
    return Metric2D(T, *riemannian_components(T.X1, T.X2, eps))


def lorentzian_example(T: Torus, eps=1.0):
    return Metric2D(T, *lorentzian_components(T.X1, T.X2, eps))


def hs_frame(g_at_point):
    """Matrix P (3x3) mapping coordinates (h11, h12, h22) of a symmetric tensor at a
    point to coordinates in an orthonormal (or pseudo-orthonormal) basis of the
    Hilbert-Schmidt product there, together with the Gram matrix."""
    gi = np.linalg.inv(g_at_point)
    basis = [np.array([[1.0, 0], [0, 0]]), np.array([[0, 1.0], [1.0, 0]]), np.array([[0, 0], [0, 1.0]])]
    Gm = np.array([[np.einsum("ia,jb,ij,ab", gi, gi, a, b) for b in basis] for a in basis])
    return Gm, basis
