# Boundary conditions on walled domains

Design only; nothing here is built. It covers the ball, cylinder, annulus, solid torus and
hyperball of ModesOnManifoldsCore.

## Writing the conditions

PDEBase 0.1.55 already has the vocabulary, and its `parse_bcs` for an `AbstractMeshDiscretization`
(which `SpectralDiscretization` is) accepts nothing else: `boundarypieces(Ω)`, traces `u(t, Γ)` and
`NormalDerivative(Γ)`. Each walled domain declares its pieces.

```julia
Ω = Annulus(1.0, 2.0)
Γi, Γo = boundarypieces(Ω)                              # :inner, :outer
∂n = NormalDerivative(Γo)
bcs = [u(t, Γi) ~ 1,                                    # essential
       ∂n(u(t, Γo)) + 3u(t, Γo) ~ g(t) * sin(θ),        # Robin
       u(0, r, θ) ~ 0]
```

`∂n` is the outward normal derivative. A condition must be linear in `u` and `∂n u` on one piece,
of the form `α ∂n u + β u = data`, with `α`, `β` constants. It is normalised to `∂n u + h u = g`
(`α ≠ 0`) or `u = g` (`h = Inf`). `h < 0` is rejected. Every unknown needs exactly one condition on
every piece; there is no implicit "insulated" default.

| domain | pieces | bind | resolution | arguments that receive the wall |
|---|---|---|---|---|
| `Ball()` | `:wall` | `(θ, φ, r)` or `(x, y, z)` | `L`, `degree` | `BallDomain(boundary = :dirichlet, :neumann or h)` |
| `Ball(d)`, `d > 3` | `:wall` | `(θ1, ..., φ, r)` or Cartesian | `L`, `degree` | `HyperballDomain(boundary = ...)` |
| `Annulus(r1, r2)` | `:inner`, `:outer` | `(r, θ)` or `(x, y)` | `M`, `N` | `h_inner`, `h_outer` |
| `Cylinder(radius, height)` | `:side`, `:base`, `:top` | `(r, z, θ)` or `(x, y, z)` | `M`, `N`, `J` | `h_side`, `h_base`, `h_top` with `k_r = k_z = heat_capacity = 1` |
| `SolidTorus(major_radius, radius)` | `:wall` | `(r, θ, φ)` or `(x, y, z)` | `N`, `K` | `h_side` with `k_r = k_φ = heat_capacity = 1` |

A periodic cylinder has only `:side`.

## The condition is part of the basis

`h` (and whether it is `Inf`) fixes the modes, so it has two consequences.

- All unknowns of one system share the kind and `h` on each piece, because a `SpectralProblem` has
  one plan. Their data may differ. Different kinds are rejected until the core can hold one plan
  per field.
- `h` is compiled in. A parameter used in `h` is not live, and `remake` of it is rejected. A
  time- or space-dependent `h` is rejected.

The data `g` can be live: numbers, parameters, `t`, and coordinates on the wall.

Core conventions differ and the frontend translates them:

| domain | core condition | core data for `∂n u + h u = g` |
|---|---|---|
| ball, hyperball | `∂u/∂r + αu = g` | `g` |
| annulus | `∂u/∂n + h u = g` | `g` |
| cylinder | `k ∂T/∂n + h (T - g*) = 0` | `g* = g / h` for `h > 0` finite, `g* = g` for `h = Inf` |
| solid torus | `k ∂T/∂n + h (T - g*) = q` | as cylinder; for `h = 0`, `q = k g` |

The cylinder and solid torus are built with unit `k` and heat capacity, so that their operator is
`Δ` and the equation's own coefficient multiplies it, as on every other domain. Anisotropy
(`k_r ≠ k_z`) is out of scope: the equation would have to say which part of `Δ` it scales.

## Nonhomogeneous data

The equation must contain the unknown's Laplacian as `κ Δ(u)` with constant `κ` (matrix `κ_ij` for
coupled fields). Data enter in one of two ways.

**Natural and Robin walls: a wall source.** `∂t u = κ Δ u + κ s(g) + N(u)`, with `s(g)` the grid
field from `wall_source` (on the annulus and for `h` finite on the others, the same weak load
`∮ g φ`). It is added to the pointwise part; `g(t)` costs nothing extra. In a steady problem it is
passed to `solve_poisson`.

**Essential walls: a lift.** `u = v + w`, the state is `v`, reactions see `v + w`, and `sol[...]`
and `sol(t, x...)` must add `w` back. The initial state is `u0 - w(0)`.

- Cylinder, solid torus, annulus (which has the tables but no public `wall_lift`): the lift
  `w(g)` is L²-orthogonal to all modes, so `∂t w`
  drops out and time-dependent `g` needs no derivative. `wall_load` gives the forcing on `v`.
- Ball, hyperball: `w = harmonic_extension(g)`. `Δw = 0`, but every other linear term
  (`a u`, couplings, `∂φ`) also acts on `w` and adds forcing on `v`, as `shift` does in
  `solve_poisson`. For `g(t)` the forcing also gets `-∂t w = -harmonic_extension(∂t g)` (second
  order in time: `-∂tt w`), with the derivatives from Symbolics. Reject data that Symbolics cannot
  differentiate.

## Which operators may apply to which expressions

The exact multiplier `-λ` is the Laplacian *with the homogeneous wall condition*. `Δ(f)` through it
is right only if `f` satisfies that condition; otherwise the result is wrong near the wall and does
not converge with resolution. So the compiler proves it or rejects the term. On a piece with:

| wall | `Δ(f)` accepted when `f` is |
|---|---|
| essential, any data | a constant-coefficient linear combination of unknowns (their lifts are handled above) |
| essential, all data zero | also a product with a factor accepted here, and `F(u...)` recognised as `F(0, ...) = 0` (positive integer powers, `sin`, `tanh`) |
| natural `h = 0`, data zero | any smooth `F(u1, ..., un)` with no coordinates in it, since `∂n F = Σ F_i ∂n u_i = 0` |
| Robin, or nonzero natural data | a constant-coefficient linear combination of unknowns |

A term must pass on every piece. Also rejected:

- `Δ(Δ(u))` unless a second condition puts `Δu` on the same wall: same kind and `h` as `u`, zero
  data. Then the multiplier `λ²` is exact. For natural walls that is `∂n u = ∂n Δu = 0`
  (Cahn–Hilliard with no flux), for essential ones `u = Δu = 0`. The same second condition is what
  lets `Δ(u³ - u - γΔu)` pass on a natural wall. Any other second condition needs a basis the core
  does not have.

A constant added inside `Δ` is dropped before the check, as `Δ(u + 1) = Δ(u)`.

On the ball and hyperball, `divergence(gradient(u); noflux = false)` keeps the wall flux, so
`div(∇(f))` can be a pointwise fallback where `Δ(f)` is rejected.

Pointwise terms outside an operator (`u^3`, `x*u`, `sin(t)`) need no check: projecting them on the
modes is the Galerkin method. First derivatives of composite expressions are expanded by the chain
rule to derivatives of unknowns, which are evaluated from their own expansions, so nothing that
violates the condition is ever projected first. `div(k(x) ∇u)` expands as it does now, to
`k Δu + ∇k ⋅ ∇u`.

## What the core has to add first

| gap | effect |
|---|---|
| annulus has no `wall_load` or `wall_source` and no `annulus_problem`, only `solve_poisson` | time-dependent annulus problems with data cannot be built |
| cylinder has no flux datum; at `h = 0` its load is zero for any `g` | nonhomogeneous Neumann cannot be expressed on a cylinder (the solid torus has `flux`) |
| one plan per `SpectralProblem` | all unknowns share the wall kind |
| derivative support differs per walled plan (`gradient` on ball, hyperball, cylinder, solid torus; only `∂θ` symbol on the annulus) | first derivatives have to be listed per domain |

## Suggested order

1. Steady problems with data on all five (`solve_poisson` covers them).
2. Homogeneous time-dependent problems, with the rejection table.
3. Natural and Robin data, then essential data with `wall_lift`, then with `harmonic_extension`.

## To check before building

- How to write a condition on `Δ(u)` as a PDEBase trace.
- PDEBase's `classify_condition` accepts a trace of a piece of a non-box domain, and free spatial
  coordinates on the right-hand side (`u(t, Γ) ~ sin(θ)`).
- `MappedBall` has its own problem constructor and iterative solver and is not covered here.
