# Boundary conditions on walled domains

How the symbolic interface treats the ball, hyperball, cylinder, solid torus and annulus. The wall
functions of ModesOnManifoldsCore do the numerical work: `wall_load`, `wall_lift`, `with_walls`,
`wall_nodes`, `divergence`.

## Domains

| domain | faces | bind, in this order | or Cartesian | resolution |
|---|---|---|---|---|
| `SolidBall()` | `:wall` | `(θ, φ, r)` | `(x, y, z)` | `L`, `degree = L` |
| `SolidBall(d)`, `d > 3` | `:wall` | `(θ1, ..., φ, r)` | `(x1, ..., xd)` | `L`, `degree = L` |
| `SolidCylinder(radius, height)` | `:side`, `:base`, `:top` | `(r, z, θ)` | `(x, y, z)` | `M`, `N`, `J` |
| `SolidCylinder(...; periodic = true)` | `:side` | `(r, z, θ)` | `(x, y, z)` | `M`, `N`, `J` |
| `SolidTorus(major_radius, radius)` | `:side` | `(r, θ, φ)` | `(x, y, z)` | `N`, `K` |
| `Annulus(r1, r2)` | `:inner`, `:outer` | `(r, θ)` | `(x, y)` | `M`, `N` |

`SolidBall`, not `Ball`: DomainSets exports `Ball`, and every user loads DomainSets.

Both kinds of coordinates have the same number of entries, so the count cannot tell them apart, and
`(r, θ, φ)` for `(θ, φ, r)` would give a wrong answer without any error. The variables are therefore
recognised by name, and anything else is an error that lists the two accepted tuples. For other names
say which is meant: `SolidBall(coordinates = :polar)` or `:cartesian`.

## Writing the conditions

Two spellings, which may be mixed. On named faces, in PDEBase's vocabulary:

```julia
Ω = Annulus(1.0, 2.0)
Γi, Γo = boundarypieces(Ω)
∂n = NormalDerivative(Γo)
bcs = [u(0, r, θ) ~ 0,
       u(t, Γi) ~ 1,
       ∂n(u(t, Γo)) + 3u(t, Γo) ~ a * cos(t) * sin(θ)]
```

On the ends of a coordinate, as in MethodOfLines:

```julia
bcs = [u(0, r, θ) ~ 0,
       u(t, 1.0, θ) ~ 1,
       Dr(u(t, 2.0, θ)) + 3u(t, 2.0, θ) ~ a * cos(t) * sin(θ)]
```

The second form is rewritten to the first in `PDEBase.lower_boundaries`. A derivative along the
coordinate becomes `±NormalDerivative`, with the minus sign on `:inner` and `:base`. The normal always
points out of the domain. In Cartesian coordinates only the first form exists.

Each condition is brought to `α ∂n u + β u = data`, linear in the two traces of one unknown on one
face, and then to the core's convention:

| | `h` | datum `g` |
|---|---|---|
| `α ≠ 0` | `β / α` | `data / α` |
| `α = 0` | `Inf` | `data / β` |

`h` fixes the modes. It must be a number `≥ 0` at the parameter values given, and a parameter in it is
compiled in, as an exponent is: `remake` rejects it. The datum may contain `t`, live parameters and the
coordinates, which are evaluated on the face, and `remake` changes it without compiling.

Errors, all at `discretize`:

- a face without a condition for some unknown (there is no silent "insulated"), or with two;
- unknowns with different `h` on one face: they share one set of modes;
- a condition not linear in the traces, with traces of two unknowns, or with `α` or `β` depending on
  `t` or position;
- `h < 0`; a tangential or time derivative of a trace;
- data containing an unknown.

## Equations with data

`u = synthesize(a) + wall_lift(g)`, where the lift is orthogonal to the modes, so

    ∂t a = κ (λ a + wall_load(g(t))) + analyze(N(u, t)).

`∂t g` never appears. Coefficient matrices `κ` are allowed; `a u`, couplings `a v` and `∂φ u` do not see
the lift. The initial state is the projection of `u0`. For an equation of second order in time the
velocity `v = ∂t u` has the datum `∂t g`, by Symbolics, which only its own lift needs.

## Which terms are exact

The modal Laplacian is that of functions meeting the homogeneous condition. Applied to anything else it is
wrong near the wall and does not converge spectrally. So it is used for `κ Δ(u)` with constant `κ` only, and
all other second-order terms go through the weak divergence,

    <div F, φ> = -∫ F ⋅ ∇φ + ∮ (F ⋅ n) φ,

which needs nothing of `F` at the wall.

| term | treatment |
|---|---|
| `κ Δ(u)`, `a u`, couplings, `∂φ u` along a symmetry | exact |
| `div(k ∇f)`, any `k` | constant part of `k` with linear `f` exact, the rest weak with `F = k ∇f` |
| `Δ(f(u, v))` | `div(∇f)`, weak |
| `k Δ(f)`, `k` not constant | `div(k ∇f) - ∇k ⋅ ∇f` |
| `∇f ⋅ ∇g`, first derivatives | pointwise |

`∇f` is always `Σ ∂f/∂u_i ∇u_i` plus the explicit part from the coordinates, with `∇u_i` from the modes
and the lift. A nonlinear expression is never projected and then differentiated. In polar coordinates
`∂u/∂q = scale(q...) (∇u)_component` with the core's `frame`.

Rejected: a Laplacian inside a nonlinear function, `Δ(Δ(u))` (it needs a second condition on the wall),
second derivatives in a coordinate that is not a symmetry (write them with `Δ` or `div`), derivatives
with respect to Cartesian coordinates.

With non-zero data also `∂φ Δ(u)`, and inside pointwise terms `∂φ` of order two and up of a field with a
fixed value: the modes alone do not give them.

## Time stepping

`solve(prob)` uses `SpectralETDRK4K`: with moving wall data the Cox–Matthews scheme loses an order or more
for reactions. If a term of second order is explicit it uses `SpectralETDRK4`, which is stable at large steps
with an implicit part from 0.5 of the largest coefficient, against 0.596; `implicit_fraction` computes that
share at the start where the coefficient depends on position only. Weak terms are explicit, so `dt` is limited by them.
If such a solution becomes infinite, a warning names this cause. Measured orders are in `SYMBOLIC.md`.

## Tests

Every walled domain, with every wall kind it allows.

| test | exact solution |
|---|---|
| homogeneous heat | one mode: `sin(πr)/r` in the ball, `J0(kr) cos(πz)` in the cylinder, and so on; `u = const` for insulated walls, where the mean is conserved |
| both spellings, both coordinate systems | same `h`, same solution |
| steady, flux, Robin and fixed data | a harmonic polynomial, e.g. `x² - y²`, and a smooth non-harmonic field with a source |
| moving data on every face | `e^{-κk²t} cos(k x)`, a heat solution in space |
| reaction with moving data | `cos(3t) W(x)`, with its source; order in time |
| weak terms | `div((2 + r²) ∇u)`, `Δ(u²)` and `∇u ⋅ ∇u` for a known `u` with data on the wall, by a source |
| order 2 in time | a standing wave between fixed walls; a driven wall |
| `remake` | live data change without recompilation; `h` is rejected |
| evaluation | `sol(t, x...)` at random points and on the wall |
| convergence of weak terms | against plain `Δ(u)`, for each kind of data, in space and time |
| `JLArray` | same result as `Array` on every domain family |
| errors | each line of the lists above |

## Not in this version

One set of modes for all unknowns. A periodic cylinder's `∂z` is explicit. No `Δ²`.

A blow-up that is still finite at the end returns `Success`. A possible check is to repeat the last step as two
half steps. On a one-dimensional torus the two results differed by 0.09 to 0.45 of the solution after visible
blow-ups, and by at most 4e-6 for reaction fronts, exponential growth, `u²` near its blow-up, Burgers and a
KdV-like equation. It misses an instability that is still small, and it is untested on walls and with
`SpectralBDF`. The share of energy in the highest modes does not work: it was 0.0007 for a solution that had
grown to 4e21, and 0.0014 for a correct Burgers shock.
