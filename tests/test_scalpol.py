"""Quick checks: python -m pytest -q"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scalpol import evolution as EV  # noqa: E402
from scalpol import geometry as G  # noqa: E402
from scalpol import polarization as P  # noqa: E402


def smooth_field(T, rng, kmax=3):
    f = np.zeros(T.N)
    for a in range(-kmax, kmax + 1):
        for b in range(-kmax, kmax + 1):
            f += rng.normal() / (1 + a * a + b * b) * np.cos(a * T.X1 + b * T.X2 + rng.uniform(0, 2 * np.pi))
    return f


def smooth_tensor(T, rng):
    a, b, c = (smooth_field(T, rng) for _ in range(3))
    return np.array([[a, b], [b, c]])


def test_scalar_curvature_conformally_flat():
    """g = exp(2 phi) delta has R = -2 exp(-2 phi) Delta phi."""
    T = G.Torus(48)
    phi = 0.3 * np.sin(T.X1) + 0.2 * np.cos(T.X1 + T.X2)
    g = G.Metric2D(T, np.exp(2 * phi), np.zeros(T.N), np.exp(2 * phi))
    lap = T.d(T.d(phi, 0), 0) + T.d(T.d(phi, 1), 1)
    assert np.abs(g.R + 2 * np.exp(-2 * phi) * lap).max() < 1e-10


def rel(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def test_identities_both_signatures():
    T = G.Torus(64)
    rng = np.random.default_rng(0)
    for g in (G.riemannian_example(T), G.lorentzian_example(T)):
        u, phi, w = smooth_tensor(T, rng), smooth_field(T, rng), smooth_field(T, rng)
        X = [smooth_field(T, rng), smooth_field(T, rng)]
        # formal adjoint
        lhs = g.integrate(g.Rprime(u) * phi)
        rhs = g.integrate(g.hs(u, g.Rprime_adj(phi)))
        assert abs(lhs - rhs) < 1e-10 * abs(lhs)
        # conformal direction: R'(g)(w g) = -Delta_g w - R w  (n = 2)
        assert rel(g.Rprime(w[None, None] * g.g), -g.laplacian(w) - g.R * w) < 1e-9
        # diffeomorphism invariance: R'(g)(L_X g) = X(R)
        XR = X[0] * T.d(g.R, 0) + X[1] * T.d(g.R, 1)
        assert rel(g.Rprime(g.lie_derivative(X)), XR) < 1e-9


def test_reduction_coefficients_and_principal_symbol():
    """For E_c the principal symbol is -(xi1^2 - c^2 xi2^2)/det g in both signatures."""
    T = G.Torus(64)
    rng = np.random.default_rng(1)
    w = smooth_field(T, rng)
    for g in (G.riemannian_example(T), G.lorentzian_example(T)):
        for c in (0.5, 1.7):
            E = EV.E_c(T, c)
            C = g.reduction_coefficients(E)
            assert rel(G.apply_reduction(T, C, w), g.Rprime(w[None, None] * E)) < 1e-9
            assert rel(C["a11"], -1 / g.det) < 1e-9
            assert rel(C["a22"], c ** 2 / g.det) < 1e-9
            assert np.abs(C["a12"]).max() < 1e-8


def test_projection_gives_exact_solution():
    T = G.Torus(32)
    g = G.riemannian_example(T)
    u0 = P.rough_tensor(T, 1.5, np.random.default_rng(2))
    u, phi = P.KernelProjector(g)(u0)
    assert np.abs(g.Rprime(u)).max() < 1e-8 * np.abs(g.Rprime(u0)).max()


def test_e_tensor_geometry():
    """<e, g>_HS = -(n-1)|xi|^2 and |e|^2 = (n-1)|xi|^4 (n = 2): g is never in e^perp."""
    gx = np.array([[1.3, 0.2], [0.2, 0.8]])
    gi = np.linalg.inv(gx)
    for th in np.linspace(0, math.pi, 7):
        xi = np.array([math.cos(th), math.sin(th)])
        e = P.e_tensor(gx, xi)
        n2 = xi @ gi @ xi
        hs = lambda a, b: np.einsum("ia,jb,ij,ab", gi, gi, a, b)  # noqa: E731
        assert abs(hs(e, gx) + n2) < 1e-12
        assert abs(hs(e, e) - n2 ** 2) < 1e-12


def test_straight_rays_for_E_c():
    """Theorem 13.5: the singularity of w (u = w E_c) moves along x2 = a +- c x1,
    whatever the (curved) metric."""
    T = G.Torus(512, 128)
    g = G.riemannian_example(T)
    c, a = 1.0, math.pi
    C = g.reduction_coefficients(EV.E_c(T, c))
    w0 = EV.singular_profile(T.x2, a, 0.6)
    xs, W = EV.evolve_x1(T, C, w0, np.zeros_like(w0))
    i = np.argmin(np.abs(xs - 1.0))
    pk = EV.track_peaks(T.x2, EV.highpass(W, T.k2, 20), 2)[i]
    pred = sorted([(a - c * xs[i]) % (2 * math.pi), (a + c * xs[i]) % (2 * math.pi)])
    assert np.abs(np.array(pk) - np.array(pred)).max() < 3 * (2 * math.pi / 128)
