# ModesOnManifoldsSymbolic

Write a PDE on a closed domain as a
[ModelingToolkit](https://docs.sciml.ai/ModelingToolkit/stable/) `PDESystem`, `discretize` it,
`solve` it. `SpectralDiscretization` is a [PDEBase](https://github.com/SciML/PDEBase.jl)
discretization, used like those of MethodOfLines and FiniteElementMethod: PDEBase parses the
system, `discretize(pdesys, SpectralDiscretization(Ω, t; L = 63))` (no `t` for a steady problem),
and `symbolic_discretize` returns `(problem, tspan)`. The work is done by the spectral solver in ModesOnManifolds: spherical harmonics or
Fourier modes, with exponential time differencing that treats the constant-coefficient linear
part exactly.

FFTs are done by [FFTL](https://github.com/tknopp/FFTL.jl). To use FFTW instead, load
it yourself and pass `plan_kwargs = (; fft = FFTW)` to `SpectralDiscretization`.

`using ModelingToolkitBase` in place of `ModelingToolkit` below is enough.

Gray–Scott on a sphere:

```julia
using ModesOnManifoldsSymbolic, ModelingToolkit, DomainSets
using ModelingToolkit: t_nounits as t, D_nounits as Dt
@parameters Du Dv F k
@variables x y z u(..) v(..)
U, V = u(t, x, y, z), v(t, x, y, z)
spot = exp(-20 * ((x - 1)^2 + y^2 + z^2))

Ω = RoundSphere()
eqs = [Dt(U) ~ Du * Δ(U) - U * V^2 + F * (1 - U),
       Dt(V) ~ Dv * Δ(V) + U * V^2 - (F + k) * V]
ics = [u(0, x, y, z) ~ 1 - spot / 2, v(0, x, y, z) ~ spot / 4]
@named gs = PDESystem(eqs, ics, [(x, y, z) ∈ Ω, t ∈ Interval(0.0, 2000.0)], [t, x, y, z], [U, V],
    [Du => 4e-4, Dv => 2e-4, F => 0.035, k => 0.06])

prob = discretize(gs, SpectralDiscretization(Ω, t; L = 63))
sol = solve(prob, SpectralETDRK4(); dt = 1.0, saveat = 100.0)
sol.retcode, sol.t, sol[v(t, x, y, z)]            # times are the first axis
sol(2000.0, 0.0, 0.0, 1.0; dv = v(t, x, y, z))    # v at the north pole
```

## Domains and coordinates

| domain | bind | derivatives you can write |
|---|---|---|
| `FlatTorus(Lx[, Ly, ...])`, any dimension, or `FlatTorus(lattice)` | Cartesian `(x, ...)` | `Differential(x)` to any order, `Δ`, `∇`, `div` |
| `RoundSphere()` | `(θ, φ)` | `Δ`, `∇`, `div`, any order of `∂φ`, one first `∂θ` |
| `RoundSphere()` | `(x, y, z)` on the unit sphere | `Δ`, `∇`, `div` |
| `RoundSphere(n)` | `(θ1, ..., θ_{n-1}, φ)` | `Δ`, `∇`, `div`, any order of `∂φ`, single first `∂θj` |
| `RoundSphere(n)` | `(x1, ..., x_{n+1})`, with `x_{n+1} = cos θ1` | `Δ`, `∇`, `div` |
| `CurvedSurface(plan -> (X, Y, Z); model)` | `(θ, φ)` / `(x, y)` of the model, or ambient `(x, y, z)` | as the model, with `Δ`, `∇`, `div` of the surface metric |

`∇` is only meaningful as `∇(a) ⋅ ∇(b)` and `div(c * ∇(a))`; the latter is expanded to
`c Δa + ∇c ⋅ ∇a`, which is not in conservation form on the grid.

Resolution is `L` (sphere model) or `n` (torus model, the number of modes per direction; the
grid is enlarged for dealiasing).

## Solving and reading results

The interface is SciML's, as with MethodOfLines:

- `discretize` returns a `SpectralPDEProblem <: SciMLBase.AbstractPDEProblem`;
  `remake(prob; u0, tspan, p)` works on it (see below). `symbolic_discretize` returns `(system, tspan)`, where
  printing `system` shows which terms are exact and which pointwise.
- `solve(prob, SpectralETDRK4(); dt, saveat, save_everystep)` (or `SpectralETD1()`, or `SpectralETDRK4K()` with Krogstad stages; fixed steps,
  `SpectralETDRK4` if left out). Without `saveat` every step is saved. `init`, `step!` and
  `solve!` give the integrator.
- Other ODE algorithms also work, `solve(prob, Tsit5())` with OrdinaryDiffEq loaded: they get a
  `SplitODEProblem` with a diagonal linear operator, or a plain `ODEProblem` when fields are
  coupled (second order in time included).
- The result is a `PDETimeSeriesSolution` (`PDENoTimeSolution` if steady): `sol.t`,
  `sol.retcode`, `sol[u(t, x, y)]` with time as the first axis, `sol[x]`.
- `sol(t, x, y; dv = u(t, x, y))` evaluates spectrally, linear in time between saved steps.
  Vectors span a tensor grid and `:` means the nodes; without `dv` it returns every dependent
  variable.

Parameters are live: scalar parameters in coefficients, pointwise terms, initial conditions and
steady sources are read from `prob.p`, in the order of `prob.parameters`. `remake(prob; p = [2.0, 0.5])`
or `remake(prob; p = [a => 2.0])` changes them without compiling anything; the next `solve` rebuilds
the stepper tables, and initial conditions that use a parameter are evaluated again unless `u0` is
given. Exponents (`u^p`) are compiled in. Change them only through `remake`: writing into `prob.p`
reaches the pointwise terms but not the linear part, parametric initial data or steady sources.

Two cases cannot follow MethodOfLines, because the grid is not a tensor product of the bound
coordinates. With `(x, y, z)` on a sphere or surface, `sol[x]` is an array of node positions
and calls broadcast over their arguments; on a `CurvedSurface` the points are then given by the
two model coordinates. On a non-rectangular torus `sol[x]` is also an array over the grid.

A triangle mesh of genus 0 goes through the same callback (CPU arrays):

```julia
Ω = CurvedSurface(p -> (m = sphere_map(p, vertices, triangles; bandlimit = 24); (m.X, m.Y, m.Z)))
```

## Timing a solve

`discretize` once, then time `solve` alone; `save_everystep = false` keeps the first and last
states.

```julia
using ModesOnManifoldsSymbolic, ModelingToolkit, DomainSets
using ModelingToolkit: t_nounits as t, D_nounits as Dt
@variables x y u(..); U = u(t, x, y); Ω = FlatTorus(2π, 2π)
@named ac = PDESystem([Dt(U) ~ 0.01 * Δ(U) + U - U^3], [u(0, x, y) ~ 0.3 * sin(2x) * cos(3y)],
    [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U])
prob = discretize(ac, SpectralDiscretization(Ω, t; n = 128))   # not part of the solve timing
sol = solve(prob, SpectralETDRK4(); dt = 0.05, save_everystep = false)
last_state = sol[U][length(sol.t), :, :]                       # sol.t == [0.0, 1.0]
```

`solve` costs `init`, the steps, and a fixed amount for building the solution object. To time
the steps only, use `integrator = init(prob; dt, save_everystep = false)` and `step!` until
`integrator.retcode != ReturnCode.Default`; `integrator.u` then holds the coefficients.

## What is exact and what is pointwise

The right-hand side is expanded and distributed over sums and constant factors. A term is
**exact** if it is a number or an expression in parameters, times a chain of operators that are
diagonal in the basis, applied to one field. So in `(2 + cos(x))*Dx(Dx(u))` the `2*Dx(Dx(u))`
is exact; write coefficients with a constant part of the same sign as the whole. Everything else is **pointwise**: evaluated on the
grid once per stage, with each derivative it needs computed spectrally first.

| term | torus | sphere | surface |
|---|---|---|---|
| `a*u`, coupling `a*v` | exact | exact | exact |
| `a*Δ(u)` | exact | exact | exact part `c*a*Δ₀`, remainder pointwise |
| `a*Dx(u)`, `a*Dx(Dx(u))`, any order | exact | n/a | n/a |
| `a*Dφ(u)`, `Δ(Δ(u))` | n/a, exact | exact | `∂φ` pointwise, `Δ²` rejected |
| `Dt(u)` of a second-order field | exact | exact | exact |
| `u^3`, `u*v`, `sin(u)` | pointwise | pointwise | pointwise |
| `f(x, t)`, constants | pointwise | pointwise | pointwise |
| space-varying part of `k(x)*Dx(u)`, `Dx(k(x)*Dx(u))`, `c(θ)*Δ(u)` | pointwise | pointwise | pointwise |
| `Δ(u^3)`, `∇(u) ⋅ ∇(v)`, `Dθ(u)` | pointwise | pointwise | pointwise |

With no pointwise terms (on the sphere or torus) `nonlinear! === nothing` and a step of any
length is exact.

`oversample = :auto` is `(p + 1)/2` for a pointwise part of polynomial degree `p`, where a
space-dependent coefficient counts as one degree; a non-polynomial one warns and uses 2.

Steady equations (no time derivative) are solved directly: each needs one unknown, linear with
constant coefficients, such as `Δ(u) ~ f` or `-Δ(u) + c*u ~ f`. A component of `f` in the null
space is dropped with a warning. On surfaces only `a*Δ(u) ~ f`.

## Limits

- Closed domains only. Any condition other than `u(t0, x...) ~ ...` (and `Dt(u(t0, x...)) ~ ...`)
  is rejected.
- The space-varying part of a diffusion coefficient is explicit, so `dt` is limited by its
  stiffness.
- `∇` on a sphere and all derivatives on surfaces allocate inside the core package on every
  stage; torus problems and sphere `Δ`/`∂φ` problems do not.
- Second order in time on a surface uses the split steps of `surface_problem`, stable only for
  `dt` of order `1/ω_max`.
- Exponents and array-valued parameters are compiled in; changing one means calling `discretize`
  again.
- No complex-valued unknowns. Symbolics' `Laplacian` and friends work on a `FlatTorus` only.
- No first-order time derivatives on the right-hand side, no mass matrices, no algebraic
  constraints, no coupled steady systems, no vector-valued unknowns.
- GPU: the pointwise part is broadcast with `isbits` kernels and is tested on `JLArray` with
  scalar indexing disallowed. It has not been run on a physical GPU.
