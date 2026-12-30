# Vector fields beyond the flat torus and the round sphere

Design note for stage V3. Built on stages V1 (torus, `lib/ModesOnManifoldsCore/src/vector.jl`) and V2 (sphere,
`lib/ModesOnManifoldsCore/src/vector_sphere.jl`), items 1 and 2 of the table now exist: `lib/ModesOnManifoldsCore/src/vector_surface.jl` and
`lib/ModesOnManifoldsCore/src/vector_ball.jl`, tested in `lib/ModesOnManifoldsCore/test/test_vector.jl`. Items 3 to 8 are design only.
Statements marked *checked* were verified numerically on 2026-12-30 with throwaway scripts.

## Recommendation

| | what | value | effort | main risk |
|---|---|---|---|---|
| 1, done | Navier–Stokes on a conformally mapped closed surface | high: the package's main goal is real surfaces | small, about 150 lines | viscous term is not diagonal |
| 2, done | Maxwell in a perfectly conducting ball | high: exact resonances | small to medium, about 300 lines | two plans in one problem |
| 3 | Scattering from a smooth closed surface | high | large | singular quadrature, elongated bodies |
| 4 | Navier–Stokes in the ball, no slip | high | medium, about 500 lines | time order at the wall |
| 5 | Maxwell in a cylindrical cavity | medium | small to medium | needs gradient-type transforms with two wall types |
| 6 | Navier–Stokes in a periodic pipe | medium | medium | one radial basis per (m, k) |
| 7 | Navier–Stokes in the closed cylinder, no slip | medium | large | does not separate |
| 8 | Maxwell confined to a curved surface | low: few physical uses | small | none |

Next is 3. The radial and vector-harmonic machinery of 2 is also what its reference solution
(Mie series) needs.

## (a) Solid ball

Solenoidal fields are written with two scalars,

    w = curl(T r) + curl curl(P r),    curl w = curl(-ΔP r) + curl curl(T r),

`T` toroidal and `P` poloidal. A smooth `w` corresponds to smooth `T`, `P`, so the regular
radial functions of `lib/ModesOnManifoldsCore/src/ball.jl` are the right ones. On a shell of radius r, with `∇₁` the
unit-sphere gradient,

    w_r = l(l+1) P / r,    w_tan = ∇₁(P' + P/r) - r̂ × ∇₁T,

so a vector transform is the V2 transform of `(Φ, Ψ) = (P' + P/r, -T)` on every shell plus one
scalar transform for `w_r`. New tables: `R_ln(r)/r`. No node is at the origin.

### Maxwell, perfect conductor at r = 1 (implemented: `CavityPlan`, `maxwell_problem`)

`E_tan = 0` and `B_r = 0` turn into scalar wall conditions:

- `T_E = 0`. The pair `(T_E, P_B)` obeys `∂t P_B = -T_E`, `∂t T_E = -ΔP_B`, both Dirichlet.
- `∂T_B/∂r + T_B = 0`. The pair `(T_B, P_E)` obeys `∂t T_B = ΔP_E`, `∂t P_E = T_B`.

The first is the scalar wave equation on `BallDomain(L; boundary = :dirichlet)`, the second on
`BallDomain(L; boundary = 1)`. Both plans exist, so the problem is already diagonalised and
vacuum fields are exact at any time step. A charge-carrying current also drives a gradient
part, `E = -∇φ` with `φ = 0` on the wall, which is `solve_poisson`.

`CavityPlan` joins the two ball plans behind one state of six fields: the four scalars, scaled
so that every pair rotates at its resonance frequency, the charge part `φ`, and one unused.
The spatial discretisation is Galerkin in both walls' bases, so the work of a current equals
the change of field energy. `E_tan = 0` for TM fields is a natural condition, met with spectral
accuracy by resolved modes and not at all by the highest ones; the other wall conditions are exact.

Order in time. It is 4 for currents without a tangential part on the wall, such as `σ(x) D`.
With one it is irregular until the step resolves the highest resonance. That costs little for
prescribed currents, but for `J = ẑ × D` at L = 24 the observed orders are 3.2, 0.8, 0.8, 2.8,
3.6 (largest error, steps halved from 1/4). Krogstad's stages give the same. The start does not balance the
tangential current on the wall, so all modes ring undamped and the explicit term varies faster
than the step. With the current ramped up smoothly from t = 0, `SpectralETDRK4K` has order 4
(`bench/order_reduction/hall_current.jl`). An axisymmetric start is much less affected (not
retested with the ramp).

Tested: resonances (`j_l(k) = 0` for TE, `(x j_l(x))' = 0` for TM; lowest 2.7437 TM and 4.4934
TE for l = 1), the lowest TM mode against its closed form, energy of a random state, a driven
mode against its Duhamel solution, the work of an antenna, and a charging current.

Where it breaks: a wall of finite conductivity (`E_tan` proportional to `B_tan`, frequency
dependent) and permittivity varying in space. The latter is an explicit remainder, and V1
found that ETDRK4 amplifies such a remainder slightly at any step. Permittivity depending on
r only keeps separate degrees, with one generalised eigenproblem per l.

### Navier–Stokes, no slip

`u = 0` at the wall means `T = 0` and `P = P' = 0`. The answer to the pressure question is a
divergence-free Galerkin basis: for test fields that are solenoidal and vanish on the wall
`∫∇p·v = 0`, so neither a pressure nor an influence matrix appears. Per degree l:

- toroidal: `∂t T = νΔT`, the existing Dirichlet plan;
- poloidal: `P = (1 - r²)² r^l q(r²)`, with symmetric forms

      energy       l(l+1) ∫ [l(l+1) P² + ((rP)')²] dr,
      dissipation  l(l+1) ∫ (Δ_l P)² r² dr,

  a small symmetric generalised eigenproblem, solved once per l as in `_radial_modes`.

So diagonalise-once holds, and the energy budget is exact in space because the method is
Galerkin. The rotational form of V1 carries over; `P` of a product is the weak form
`∫F·curl curl(q r)`.

Tests. Stokes decay rates `νk²`: toroidal `j_l(k) = 0`, poloidal `j_{l+1}(k) = 0`. *Checked*
for the poloidal problem with 12 functions, l = 1, 2, 3: relative error 4e-14 or better for the
first three. Then a decaying toroidal Stokes mode plus rigid rotation, the energy budget, and
spin-up of a rotating ball.

Risk: the nonlinear term does not vanish on the wall as the basis functions do. For parabolic
problems the order of the Cox–Matthews scheme, our ETDRK4, can then fall, in the worst case to
two (Hochbruck & Ostermann, SIAM J. Numer. Anal. 43, 2005, 1069–1090, section 5). Measure the
order; do not promise four.
Stress-free walls are easier: `P = 0` with Robin-type conditions on `P''` and `T`.

## (a') Finite cylinder

### Maxwell, perfect conductor

With the axis as preferred direction all fields follow from `E_z` (TM) and `B_z` (TE), each a
scalar wave equation with walls that `CylinderDomain` already has:

- `E_z`: zero on the side, insulated ends: `h_side = Inf, h_base = h_top = 0`;
- `B_z`: insulated side, zero on the ends: `h_side = 0, h_base = h_top = Inf`, without the
  disc mode that is constant.

The horizontal components need `∇_h` and division by the disc eigenvalue, which is diagonal.
Tests: `k² = (x_mn/R)² + (pπ/H)²` with `J_m(x_mn) = 0`, p >= 0 for TM and `J_m'(x_mn) = 0`,
p >= 1 for TE. *Checked* with the existing plans (M = 8, N = 28, J = 20, H/R = 1.5; m = 0..2,
two radial and three axial modes): relative error 4e-16.

The scheme is one basis per wall type, as in the ball, and needs the same composite plan.

### Navier–Stokes

- **Periodic in z (pipe):** one divergence-free radial eigenproblem per pair (m, k). Still
  diagonalise-once, but the radial tables now depend on k as well: `O(N² M K)` storage.
  Tests: Womersley flow, Stokes eigenvalues, linear stability of Poiseuille flow.
- **Free-slip ends, no-slip side:** sines and cosines in z, the same structure.
- **No slip everywhere:** the no-slip conditions tie radial and axial dependence together, so
  the Stokes operator is not a Kronecker sum, and `lib/ModesOnManifoldsCore/src/cylinder.jl` cannot be extended by
  choosing other one-dimensional bases. Options: (i) a dense divergence-free eigenproblem in
  (r, z) for every m, which keeps an exact linear part but raises the transform cost from
  `O(N³M)` to `O(N⁴M)`; (ii) potentials with an influence matrix for the walls, worked out by
  Boronski & Tuckerman (J. Comput. Phys. 227, 2007, 1523–1543 and 1544–1566; arXiv:0705.0608
  and 0705.0785), which is
  implicit–explicit, not exponential. I would take (i) up to about N = 32 and otherwise (ii).

## (b) Scattering from a smooth closed conductor

Unknown: the surface current `J = n × H` for an incident time-harmonic wave with wavenumber k.
With `G = exp(ikR)/4πR` the magnetic field equation is of the second kind,

    J/2 - n × ∫ ∇ₓG(x, y) × J(y) dA(y) = n × H_inc,

and combining it with the electric field equation removes the spurious interior resonances,
which are exactly the cavity frequencies of section (a).

**Representation.** Let `F` map the unit sphere to the surface with area factor ρ. Put

    J = (1/ρ) DF (∇₀Φ + r × ∇₀Ψ),    so that    div_S J = (1/ρ) Δ₀Φ.

This holds for any smooth F, not only a conformal one. It gives tangential currents by
construction, two scalars as unknowns, V2 transforms, and the split into charge-carrying and
solenoidal currents that avoids the low-frequency breakdown of the electric field equation.

**What the conformal map adds.** Near the diagonal `|F(x) - F(y)| ≈ √ρ(x) |x - y|` with no
dependence on direction, so the leading singularity is that of the round sphere, on which the
integral operators are diagonal in vector harmonics. That is a natural preconditioner.

**What is hard.**
1. *Singular quadrature.* Rotate the sphere so that x is the pole; the area element cancels
   1/R. Every target needs a rotated density: `O(L⁵)` work for all `O(L²)` targets.
2. *Elongated bodies.* A conformal map crowds: for a rod of length H and radius a the ends map
   to caps of angle about `2 exp(-H/2a)`, so L grows exponentially with H/a. Use a map that
   balances area instead; the representation above allows it. This should be the default.
3. *Resolution.* About `L > k max√ρ` plus a margin. Dense matrices have `2L(L+2)` complex
   unknowns: 0.2 GB at L = 40, 2.7 GB at L = 80.
4. Edges and corners are out of scope: spectral accuracy needs a smooth surface.

Ganesh & Hawkins (Numer. Algorithms 43, 2006, 25–60) prove spectral convergence for a related
method, whose basis functions need not be tangential, for a class of conductors given in
spherical coordinates; read it before writing code.

Tests: the Mie series for the sphere (every operator diagonal); the same sphere shifted off
centre and parametrised by a Möbius map, which exercises everything but has the same answer;
the optical theorem; reciprocity of the far field; self-convergence for an ellipsoid; and a
frequency at a cavity resonance, `ka = 2.7437`, where the uncombined equation must fail.

## (c) Curved closed surfaces, g = ρ g₀

### Navier–Stokes (implemented: `surface_vorticity_problem`)

On a surface without holes `u = n × ∇_gψ`. In two dimensions the stream function, the Jacobian
and the Dirichlet form are conformally invariant, so with `w = ρω = Δ₀ψ`

    ∂t w + J₀(ψ, w/ρ) = ν [Δ₀(w/ρ) + 2 div₀(K ∇₀ψ)],    K = (1 - ½ Δ₀ ln ρ)/ρ.

`K` is the Gauss curvature (the 1 becomes 0 over a flat torus). `Δ₀⁻¹` is diagonal, so the
velocity costs no iteration on any conformal surface. The inviscid part is V2 with ω replaced
by `w/ρ`; it conserves `½∫|u|²` and `½∫ω²ρ`. Only viscosity is not diagonal. Split
`1/ρ = 1/ρ_ref + rest` as `surface_problem` does for flows of small viscosity, and use the
existing implicit–explicit path otherwise. The curvature term must not be dropped: without it
rigid motions of the surface decay.

Tested: Rossby–Haurwitz waves on a Möbius-warped sphere, which is isometric to the round one;
rotation of a spheroid about its axis; energy transfer and energy budget on a bumpy surface.

A map that is not conformal only changes the elliptic solve for ψ, which then takes conjugate
gradients as in `surface_poisson`, and the metric in the viscous term. This is implemented,
because maps computed from a mesh are only nearly conformal; the solver starts from the ψ of
the previous stage. The exact test there is a sphere stretched along its axes and projected back.

Not implemented: viscosity on the implicit–explicit path, and surfaces with one hole. There,
two harmonic fields appear, the constants of the flat torus, known in closed form, whose
amplitudes obey two ordinary differential equations.

### Maxwell on a surface

For fields confined to the surface, `B` normal and `E` tangential, the Hodge star on one-forms
is conformally invariant and only the area enters: with `b = ρB`,

    ∂t b = -curl₀ e,    ∂t e = skew-gradient₀(b/ρ) up to sign convention.

This is V1's variable-permittivity problem with ρ in the role of a permeability, or the scalar
wave equation that `surface_second_order` already solves. Real thin conducting shells radiate
into the space around them, which is a problem of type (b). I would not build this.

## Common pieces

1. A composite plan: several scalar plans with different wall conditions behind one state.
   Exists for the ball (`CavityPlan`).
2. Vector transforms on shells, from V2, with radial tables `R`, `R'` and `R/r`.
   Exists in `lib/ModesOnManifoldsCore/src/vector_ball.jl`.
3. A propagator for oscillatory linear parts with an explicit remainder that does not amplify,
   for media varying in space (V1 found weak growth with ETDRK4).
