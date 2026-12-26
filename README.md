# Where can a metric perturbation be singular? The linearized scalar curvature, simulated

Numerical experiments for the scalar-curvature results of

> F. Ferri, [*Geometric radiation: polarization of singularities for the linearized Ricci and scalar curvature equations*](https://github.com/kingfede/geomrad) (preprint)

in dimension two, for Riemannian and Lorentzian background metrics.

![Theorem 13.5](figures/rays.gif)

*A solution of $R'(g)u = 0$ on a curved **Riemannian** torus, of the form $u = w\,(1,0,-c^2)$ (Theorem 13.5, $c=1$), shown as $x_1$ advances. The singular point of $w$ (cusp) splits in two, and each half moves along a straight line $x_2 = a \pm c\,x_1$ (dashed), although the metric is curved and has no light cone.*

## The question

Perturb a metric $g$ by a symmetric 2-tensor $u$. The linearized scalar curvature is

$$
R'(g)u = \mathrm{div}\,\mathrm{div}\,u - \Delta_g \mathrm{Tr}_g u - \langle \mathrm{Ric}(g), u\rangle_{\mathrm{HS}} .
$$

It is a single equation for three unknowns (in dimension two), characteristic everywhere. So knowing that $f = R'(g)u$ is smooth says nothing about *where* $u$ is singular. The paper asks instead **in which tensorial directions** $u$ can be singular (Dencker's polarization set). With

$$
e(\rho) = \xi\otimes\xi - |\xi|_g^2\, g, \qquad \rho = (x,\xi),
$$

the results simulated here are:

| result | statement | experiment |
|---|---|---|
| **Theorem B** (Riemannian) | the component of $u$ along $e(\rho)$ is two derivatives smoother than $f$; singularities lie in the plane $e(\rho)^\perp$, which never contains $g$; every line of it occurs | A |
| **Corollaries 9.1, 10.2; Example 10.1** | conformal perturbations $u = wg$: elliptic in Riemannian signature, a wave equation in Lorentzian signature, whose singularities, polarized along $g$, travel on the light cone | B |
| **Theorem 13.5** ($n=2$, any signature) | if $u_2$ and $u_1+u_3/c^2$ are smooth, then $u_1-u_3/c^2$ solves a real principal type equation; its singularities propagate along the straight lines of $\xi_1^2-c^2\xi_2^2$, polarized along $(1,0,-c^2)$ | C |

Coordinates: $u = (u_1,u_2,u_3) = (h_{22},h_{12},h_{11})$ as in Section 13 of the paper.

## A. Theorem B: confinement in a Riemannian background

Experiment:
1. Take a rough random symmetric tensor field $u_0$ (all three components singular everywhere, $H^{0.3-}$).
2. Turn it into an exact solution of $R'(g)u = 0$ by subtracting $R'(g)^*\varphi$, where $R'(g)R'(g)^*\varphi = R'(g)u_0$. This fourth-order elliptic equation is solved directly; the residual is $3\cdot10^{-11}$.
3. Near a point $x_0$, Fourier-transform $u$ through a Gaussian window. For each direction of $\xi$ and each frequency band, find the directions (in the 3-dimensional space of symmetric 2-tensors at $x_0$, with its Hilbert–Schmidt product) in which $u$ is large.

![Theorem B](figures/theorem_B_confinement.png)

*(a) For every direction of $\xi$, the least singular direction of the solution (red dots) lands on $e(\xi)$ (grey curve, theory). The singular directions span the plane $e(\xi)^\perp$ (blue ellipse, one $\xi$), and $g$ (purple) stays at 45° from it. (b) Smallest-to-largest eigenvalue: for the rough data it grows with $|\xi|$; for the solution it falls. (c) Angle between the least singular direction and $e(\xi)$. (d) Data polarized along a single tensor: the solution is singular along one line of $e(\xi)^\perp$, the projection of that tensor, as the sharpness statement of Theorem B says.*

| at $\lvert\xi\rvert \approx 50$ | rough data $u_0$ | solution $u$ |
|---|---|---|
| energy along $e(\xi)$ / largest | 0.19 | 0.0017 |
| angle between least singular direction and $e(\xi)$ (median, max) | — | 1.5°, 3.1° |
| one-direction data: 2nd / 1st eigenvalue | — | 0.003 (a single line) |

The decay in (b) is slower than the $|\xi|^{-2}$ of the exact symbol computation. A finite window mixes nearby frequencies and nearby points where $g$, and so $e(\xi)$, is slightly different. This sets a floor around $10^{-3}$, which shrinks only as the window and the frequencies grow together.

## B. Conformal waves: the same equation in two signatures

In dimension two, $R'(g)(wg) = -\Delta_g w - R(g)\,w$. For a Riemannian $g$ this is elliptic: if $R'(g)(wg)$ is smooth, so is $w$ (Corollary 9.1). For a Lorentzian $g$ it is a wave equation, and Example 10.1 / Corollary 10.2 give solutions singular along the light cone, polarized along $g$, which cannot occur in Riemannian signature.

The two metrics below differ only in the sign of $g_{11}$. In the Lorentzian one, $w$ solves $R'(g)(wg)=0$ with data singular at a point (a cusp $\lvert x_2-\pi\rvert^{0.6}$).

![Conformal waves](figures/conformal_waves.png)

*(a) The singularity of $w$ travels along the two null curves of the Lorentzian metric (dots, integrated independently). (b) $\lvert R'(g)(wg)\rvert$ for the Lorentzian metric: it vanishes up to discretization error, which is concentrated on the fronts. (c) The same $w$ with the Riemannian metric: $R'(g)(wg)$ is large and singular all along the fronts. No Riemannian metric admits such a solution.*

| | Lorentzian $g$ | Riemannian $g$ |
|---|---|---|
| $\lvert R'(g)(wg)\rvert$ on the fronts (median of the maxima) | 0.7 (discretization) | 310 |
| $\lvert R'(g)(wg)\rvert$ away from the fronts (median) | $5\cdot10^{-6}$ | 0.47 |

Along the front the singularity keeps its strength: the local Hölder exponent of $w$ stays between 0.46 and 0.65, against 0.6 at the start.

## C. Theorem 13.5: propagation along straight lines, in any signature

The most surprising result in dimension two: even for a **Riemannian** metric, $R'(g)$ propagates singularities, once two of the three components are fixed. With $u = w\,(1,0,-c^2)$ (so $u_2 = 0$ and $u_1+u_3/c^2 = 0$), the equation $R'(g)u = 0$ becomes a scalar equation for $w$ whose principal symbol is

$$
-\frac{\xi_1^2 - c^2\xi_2^2}{\det g}
$$

whatever the signature: a constant-coefficient wave operator up to the factor $1/\det g$. Its null bicharacteristics are the straight lines $x_2 \mp c\,x_1 = \text{const}$, even though the metric is curved. The lower-order terms, computed exactly from $R'(g)$, change only the amplitude.

![Theorem 13.5](figures/theorem_13_5_rays.png)

*(a) $w$ for three values of $c$ on the curved Riemannian metric, and for $c=1$ on the Lorentzian one. Dots: the straight lines $x_2 = \pi\pm c\,x_1$. (b) Distance of the singular support from those lines, in grid steps. (c) Local Hölder exponent of $w$ along a ray: the singularity neither disappears nor strengthens, which is the dichotomy of Theorem 13.5.*

| | Riemannian, $c=0.5$ | Riemannian, $c=1$ | Riemannian, $c=2$ | Lorentzian, $c=1$ |
|---|---|---|---|---|
| distance from the straight line (median / max, grid steps) | 0.22 / 0.44 | 0.22 / 0.56 | 2.8 / 3.9 | 0.22 / 0.56 |
| Hölder exponent along the ray (median; initial 0.6) | 0.58 | 0.57 | 0.62 | 0.65 |

For $c=2$ the rays sweep the circle four times faster, and the numerical dispersion of the scheme shifts them by a few grid steps. On the rays, the propagating polarization $(1,0,-c^2)$ lies in the gauge fibre $\mathrm{Im}\,l(\rho)$, as Remark 13.7 says: in dimension two, the plane $e(\rho)^\perp$ of Theorem B is exactly the gauge fibre (Lemma 13.4).

## Numerical method

- **Geometry** (`scalpol/geometry.py`): metrics on the torus $[0,2\pi)^2$; Christoffel symbols, $R(g)$, $R'(g)$ and $R'(g)^*$ computed pseudo-spectrally, in any signature. The tests check three exact identities to $10^{-9}$, for both signatures:
  - the formal adjoint;
  - $R'(g)(wg) = -\Delta_g w - Rw$;
  - diffeomorphism invariance, $R'(g)(\mathcal L_X g) = X(R)$.
- **Scalar reductions**: for a fixed tensor $E$, $w \mapsto R'(g)(wE)$ is a scalar second-order operator. Its six coefficient fields are recovered exactly by applying $R'(g)$ to six Fourier modes. The tests confirm the principal symbol $-(\xi_1^2-c^2\xi_2^2)/\det g$ for $E=(1,0,-c^2)$.
- **Evolution** (B, C): $R'(g)(wE) = 0$ is solved as an evolution in $x_1$, pseudo-spectral in $x_2$ (512 modes), with RK4 in $x_1$.
- **Projection** (A): $R'(g)R'(g)^*$ is assembled as a matrix on a $128^2$ grid and LU-factorized. Iterative solvers converged poorly for this fourth-order operator.

Metrics: $g_{11} = \pm(1+0.3\sin x_1\cos x_2)$, $g_{12} = 0.2\sin(x_1+x_2)$, $g_{22} = 1+0.25\cos x_1+0.15\sin 2x_2$ (plus sign: Riemannian; minus sign: Lorentzian, with $x_1$ timelike).

## Repository layout

```
scalpol/
  geometry.py       metrics, curvature, R'(g), its adjoint, scalar reductions
  polarization.py   rough tensors, exact projection onto R'(g)u = 0, windowed polarization
  evolution.py      evolution in x1, null curves, singular-support tracking, Hölder exponents
scripts/
  run_all.py        the three experiments (--only A|B|C, --quick)
  make_figures.py
tests/              identities, principal symbols, exact projection, straight rays
figures/
```

## Running

```bash
pip install -r requirements.txt
python -m pytest -q                  # a few seconds
python scripts/run_all.py            # everything, about 15 minutes on 2 CPU cores
```

## Companion repositories

- [geometric_radiation_2d](https://github.com/kingfede/geometric_radiation_2d): the conformal factor in dimension two, driven by a source.
- [gravitational_waves](https://github.com/kingfede/gravitational_waves): the light-cone polarizations of $\mathrm{Ric}'(g)$ in dimension four.

## License

MIT (code). The paper is the author's.
