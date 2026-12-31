# Conventions and time-stepping notes

## Maths conventions

- Fields are real. Coefficients are a complex half-spectrum. See `lib/ModesOnManifoldsCore/src/interface.jl`.
- `laplacian_eigenvalues` are `<= 0`: `Δφ = λφ`.
- Sphere: unit 2-sphere, colatitude θ in (0, π) at Gauss–Legendre nodes in
  cos θ, longitude φ equispaced. Orthonormal real-field harmonics `Y_l^m`,
  `m >= 0` stored. Coefficient array is `(L+1, L+1)` indexed `[l+1, m+1]`,
  zero where `l < m`. Eigenvalue `-l(l+1)`.
- Torus: `R^d / lattice`, `d = 1, 2, 3`. Lattice given by a `d x d` matrix of
  basis vectors (columns). Coefficients are `rfft` layout. Eigenvalue
  `-|2π B^{-T} k|^2`.
- Conformal surface: a metric `g = ρ g0` on the model (sphere or torus) where
  `ρ > 0` is the area factor sampled on the grid. Then `Δ_g u = (1/ρ) Δ_0 u`
  and surface integrals are `∫ u ρ dA_0`.
- Dealiasing: a degree-`p` polynomial nonlinearity needs the grid to integrate
  degree `(p+1) L` exactly. Domains take an `oversample` argument.


## Order reduction at walls (2026-12-30)

This section is about sources and lifts in the explicit part. For wall data given as `walls` see "Wall data" below.

`SpectralETDRK4` (the Cox–Matthews scheme) has order 4 at a Dirichlet wall only if the wall value `g(t)`
of the explicit term does not change in time. This is the classical stiff order reduction of exponential
Runge–Kutta methods. Hochbruck and Ostermann, "Explicit exponential Runge–Kutta methods for semilinear
parabolic problems", SIAM J. Numer. Anal. 43 (2005), section 5.3 and 6
([text](https://publikationen.bibliothek.kit.edu/1000042061/3153602)), show that the scheme violates the
stiff order conditions and may drop to order 2 in the worst case; their 1D experiments with homogeneous
Dirichlet walls give order 3 for a pointwise reaction and 2.5 for a non-local term, against 4 and 3.5 for
Krogstad's scheme. We measure the same 3 and 2.5. The cause is the time derivative of the explicit term,
which does not satisfy the wall condition and enters through the internal stages.

Measured with exact solutions `u = cos(t) w(x)`, `κ = 0.09`, `T = 1`, order between successive halvings
of the step from 1/4 to 1/128, maximum norm (last three values):

| Explicit term, Dirichlet wall | `BallPlan` | B^4 | Krogstad, `BallPlan` | Krogstad, B^4 |
|---|---|---|---|---|
| reaction `u - u³` + source, `g(t)` varies | 2.99, 3.04, 2.94 | 2.98, 3.05, 2.92 | 4.03, 4.02, 4.01 | 4.05, 4.03, 4.02 |
| the same, `g = 0` | 3.99, 3.99, 3.99 | 3.95, 3.97, 3.99 | 4.00, 4.00, 4.00 | 4.00, 4.00, 4.00 |
| the same, `g` non-zero but constant in time | 4.03, 4.01, 4.01 | 4.01, 4.01, 4.00 | 4.03, 4.02, 4.01 | 4.02, 4.01, 4.01 |
| source alone, `g(t)` varies | 3.99, 3.99, 3.99 | 3.99, 3.99, 3.99 | 3.99, 3.99, 3.99 | 3.99, 3.99, 3.99 |
| `g(t)` varies, lifted as below | 3.96, 3.98, 3.99 | 3.94, 3.97, 3.99 | 3.97, 3.99, 3.99 | 3.96, 3.98, 3.99 |
| `½ x·∇u` + source | 2.46, 2.44, 2.52 | 2.44, 2.44, 2.53 | 2.84, 3.04, 3.09 | 2.83, 3.01, 3.12 |

Polynomial degree 40 (rows 1, 5, 6) or 48, with a different `w` in the two groups; the constant-`g` row uses
`u = w₀(x) + cos(t) w(x)`. That Krogstad's stages give about 3 for the gradient term, not the 3.5 of the
paper's integral term, is not explained; the paper's worst case for that scheme is 3.

In the L² norm the first row tends to 3.25. The cylinder (fixed side) and the solid torus (fixed wall)
do the same, but only below a step of about 1/32 here: 4.00, 3.49, 2.99 and 4.00, 3.59, 2.96; with
Krogstad's stages both stay at 4.00. With the gradient term `½ r ∂u/∂r` they give 2.49, 2.41, 2.49 and 2.50, 2.41,
2.45, and 3.06, 3.13, 3.30 and 3.08, 3.06, 3.30 with Krogstad's stages. A Neumann wall costs little: 3.93, 3.93, 3.91 in `BallPlan`.

What this means in practice:

- Not affected: pointwise reactions without explicit time dependence and with walls held at constant values
  (Allen–Cahn, Gray–Scott); inferred from the constant-`g` row, not run on its own. Closed surfaces have no wall.
- Affected: sources or wall data that vary in time together with a reaction, and gradient terms that do
  not vanish on the wall (a velocity that is zero there, as with no slip, is not expected to matter; not measured).
- **Cure by lifting the wall value.** Subtract a harmonic extension `Hg` of `g(t)` and move it into the
  unknown: `v = u - z` with `κΔz = -Hg`, `z = 0` on the wall, obeys `∂t v = κΔv + (N(v + z) - Hg) - ∂t z`,
  whose explicit part vanishes on the wall. Subtracting `Hg` and adding it back changes nothing by itself,
  since the scheme is linear in `N`. This needs `g` and `∂t g` as known functions of time, so it works for
  sources and wall data, not for gradient terms, whose wall value depends on the solution. Reduction to a
  homogeneous problem by an extension is also the method of Arranz-Simón and Ostermann (arXiv:2510.21381)
  for inhomogeneous wall data.
- **Krogstad's internal stages**: `SpectralETDRK4K`, the default. Same four evaluations of `N` and the same final
  weights; order 4 for reactions and about 3 for gradient terms.

Tests: "order reduction at Dirichlet walls" in `lib/ModesOnManifoldsCore/test/test_hypersphere.jl` asserts order 3 and 2.5 for
`SpectralETDRK4`, which it names, and 4 with the lift. `lib/ModesOnManifoldsCore/test/test_krogstad.jl`
holds the orders of `SpectralETDRK4K`, the default. The scripts behind the figures are in `bench/order_reduction/`.

### Krogstad against Cox–Matthews away from walls

`SpectralETDRK4K` (Krogstad) is the default of `solve` and `ETDStepper`; `SpectralETDRK4` (Cox–Matthews) has to be
named. The default changed on 2026-12-30: `alg = SpectralETDRK4()` reproduces the earlier results bit for bit, except on
surfaces with `min(b) < 0.3 max(b)`, where the default `c` changed too (see "Splitting" below): there pass
`c = sum(S.bounds) / 2` to the problem as well.
Only `cylinder_imex` still takes its first steps with `SpectralETDRK4`, so that its results stay the same.
From `bench/order_reduction/stability.jl` (all sections run together on the final code, 2026-12-30) and `cost.jl`:

- Order 4 with both on closed domains and Neumann balls: Allen–Cahn, Gray–Scott, a cubic wave equation (block
  symbol), and Maxwell with variable permittivity. Linear problems are bitwise equal.
- Cubic Klein–Gordon on T^2, 100 periods, `dt = 0.393, 0.196, 0.098`: relative energy drift 6e-2, 3e-3, 9e-5
  with Cox–Matthews, 4e-4, 3e-5, 6e-7 with Krogstad. At `dt = 0.785` the first overflows, the second loses 1%.
- Maxwell with variable permittivity (1D, `z ≤ 1` in the notation of `test_vector.jl`): the median growth rate
  over the step size is 30 to 10^7 times smaller with Krogstad, but the narrow resonances (`h k_max` above
  about 3) are about equally strong with both.
- **Krogstad is worse for stiff oscillation.** For `u' = iωu + iσu` with `iσu` explicit, it amplifies by about
  `1e-2 (hσ)²` per step near `hω = 10`, Cox–Matthews by `1e-4 (hσ)²` for small `hσ`. Below `hω = 3` it is the
  reverse: 9e-7 against 1e-3 at `hσ = 0.5`. In a KdV soliton run of 100 time units the effect is not visible at
  usable steps (errors 10% larger, both order about 5), but at `dt = 0.04`, where both are useless, Krogstad
  overflows and Cox–Matthews does not.
- The same in 2D, contrast 0.6, to `t = 200`: Krogstad's energy change is about a quarter of Cox–Matthews' up to
  `z = 1.4`; Cox–Matthews blows up between `z = 1.6` and 1.8, Krogstad between 1.8 and 2.0.
- Largest stable step for an advective term: equal to 1% for Navier–Stokes on T^2 with ν = 1e-3 and 1e-2
  (`dt k_max max|u|` = 3.8 to 7.4), 2% larger or 1% smaller with Krogstad for Burgers, 10% smaller for
  Navier–Stokes with ν = 0.05, a step of 2 that no accurate run would use.
- Neither scheme keeps order 4 for a Hall current `ẑ × D` switched on at `t = 0` in the conducting ball, until
  `dt k_max` is about 1 (`bench/order_reduction/hall_current.jl`, L = 24, against a matrix exponential). The
  start does not balance the current's tangential part on the wall, so every mode is set ringing, nothing damps
  it, and the explicit term itself varies faster than the step; no choice of stages repairs that. Order 4 returns
  with both if the current vanishes on the wall, and with Krogstad (not Cox–Matthews) if the modes are damped or
  the current is ramped up smoothly. A symmetric current with a tangential wall part fails too, so it is not
  the skewness.
- **Splitting `c Δ_0` + remainder** (`surface_problem`, a coefficient `b(x)` against its reference `c`): with
  `ρ = 1 - b/c` a step multiplies stiff modes by `2ρ⁴ - ρ²` with Cox–Matthews and by `4ρ⁴ - 2ρ³ - ρ²` with Krogstad. Over
  all steps the first is stable for `|ρ| <= 1`, that is `c >= max(b)/2`, the second only for `ρ >= -0.6766`,
  `c >= 0.5964 max(b)` (the root of `4ρ⁴ - 2ρ³ - ρ² = 1`). Eigenvalues of the step matrix on five surfaces (L = 14, steps 1e-3 to 1e4) put
  the limit for Krogstad between 0.495 and 0.596. Further terms raise it: with Allen–Cahn at `u = ±1` on the worst of
  three surfaces the largest stable step is 0.79 to 1.0 at `c = 0.6 max(b)` and at least 1.12 at 0.65, against 1.39 for
  the reaction alone; for a flow with viscosity 0.1 it is 0.89 and 4.0. `reference_coefficient` is therefore at least
  `0.65 max(b)`; midway between the bounds, as before, is less than that where `min(b) < 0.3 max(b)`, and a heat
  equation on such a surface blew up. The price is accuracy: on dumbbell and spike shapes (L = 64, heat and Allen–Cahn)
  the time-step error is up to 3 times that of the midway `c` where that is stable. Against the earlier default,
  Cox–Matthews with the midway `c`, it is up to 6 times at moderate steps and 9 times at the smallest ones.
  `solid_problem` has `c = max(b)`.
- Cost: 1 to 8% more time per step (4 threads, machine loaded). One more weight array (7 instead of 6), no more φ
  evaluations and no more work arrays: 6 to 10% more memory in the stepper.

## Wall data (2026-12-30)

One convention for the ball, the hyperball, the cylinder, the solid torus and the annulus: `∂u/∂n + h u = g`, or
`u = g` for `h = Inf`, with `h` per face in the domain (`wall_faces`, `with_walls`) and data as `(; face = g)`.
The keyword methods of the cylinder keep their own meaning, a far-side temperature: `g = h T∞`.

- `u = synthesize(p, a) + wall_lift(p, g)` and `analyze(p, 𝓛u) = λ a + wall_load(p, g)`. The lift is the polynomial
  with trace `g` that is orthogonal to all modes, so `∂g/∂t` drops out of the equation for `a` and
  `analyze(p, u)` is the state. It falls from `g` to zero in a layer of `O(1/N²)`, and its gradient is large there:
  only the sum with the modes means anything.
- On the ball `r^l` is orthogonal to all bubbles but the first, so the lift of degree `l` is `r^l - Σ o_n R_n` and its load
  `-λ_n o_n`, with `o_n` a single entry of each mode.
- This holds for the plan's operator applied once. `Δ(Δu)` needs a second wall condition and is not covered.
- **Time.** In the explicit part the load would cost the exponential schemes their order (a one-dimensional
  model gave 2.3 to 3.5). `SpectralProblem(...; walls)` therefore integrates it exactly for the cubic through
  its values at `t`, `t + h/4`, `t + h/2` and `t + h`, apart from the scheme.

Measured orders at `t = 1` on the five domains, with moving flux, Robin (`h = 1.7`), fixed and mixed walls, 20 to 160
steps. Left out are steps whose error is near the error in space, 1e-7 on the 4-ball and 5e-9 on the solid torus:

| Explicit term | `SpectralETDRK4` | `SpectralETDRK4K` | `SpectralBDF(4)` |
|---|---|---|---|
| none | 4.0 | the same scheme | 4.0 |
| `2(u - u³)` and a source | 3.8 to 4.1 for flux and Robin walls, 2.4 to 4.0 with a fixed wall | 3.8 to 4.1 | 3.8 to 4.1 |
| `-u ∂u` and a source | 2.0 to 3.1 | 2.5 to 4.1 | 3.9 to 4.1 |

For the reaction with 40 steps `SpectralBDF(4)` had errors 8 to 300 times those of Krogstad's scheme, at a
quarter of the evaluations. With `u ∂u` its order does not fall. For explicit rotation of a ball (`L = 12`, `κ = 1e-2`,
`1e-3`, `1e-4`, 10000 steps) it was stable for `dt L` up to 0.6 in all three cases, `SpectralETDRK4K` up to 3.2.

Tests: `lib/ModesOnManifoldsCore/test/test_walls.jl`.

## Radial basis

`lib/ModesOnManifoldsCore/src/radial.jl` holds the recurrence, the radial polynomials, the diagonalisation per degree and the Gauss–Radau
rule for any dimension `d >= 2`, used by the cylinder (`d = 2`), `ball.jl` (`d = 3`) and `hyperball.jl`, and the
wall data and Poisson solver that the two ball plans share. The disc keeps its own diagonalisation
(`_cylinder_modes`) and quadrature (`_cylinder_disc_rule`), which are different algorithms.
