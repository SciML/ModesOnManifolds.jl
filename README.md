# ModesOnManifolds.jl

Write a partial differential equation in ModelingToolkit and solve it spectrally on a torus, a
sphere, a curved closed surface, or in a ball, cylinder, ring or annulus. The solution is expanded in
modes that meet the wall conditions, so errors fall spectrally for smooth solutions, and the
constant-coefficient linear part is exact in time, apart from the metric of a curved surface. The
code is generic over the array type, so it runs on CPU and GPU arrays; MIT licence.

![Gray–Scott stripes growing on a rotating, lumpy closed surface](docs/readme/blob_pattern.gif)

A reaction–diffusion pattern on a surface given only as a triangle mesh
([mp4](docs/readme/blob_pattern.mp4), [code](docs/ARRAYS.md#the-simulation-behind-the-animation)).

Nothing is registered yet, and the API may change. To install both packages, and what the examples
use, on Julia 1.12:

```julia
using Pkg
url = "https://github.com/SciML/ModesOnManifolds.jl"
Pkg.add([PackageSpec(; url, subdir = "lib/ModesOnManifoldsCore"), PackageSpec(; url)])
Pkg.add(["ModelingToolkit", "DomainSets"])     # for the examples
```

To work on the packages, use a clone instead. From its root:

```julia
using Pkg
Pkg.develop([PackageSpec(path = "lib/ModesOnManifoldsCore"), PackageSpec(path = ".")])
Pkg.add(["ModelingToolkit", "DomainSets"])
```

## Two examples

The interface is that of MethodOfLines: a `PDESystem`, `discretize`, `solve`. This is Gray–Scott on
the unit sphere, bound to Cartesian coordinates:

```julia
using ModesOnManifolds, ModelingToolkit, DomainSets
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
sol = solve(prob; dt = 1.0, saveat = 100.0)
sol.retcode, sol.t, sol[v(t, x, y, z)]            # times are the first axis
sol(2000.0, 0.0, 0.0, 1.0; dv = v(t, x, y, z))    # v at the north pole
```

Domains with walls take conditions on each face. This is a rod with a heated base, a side that loses
heat to air at temperature `Ta`, and an insulated top:

```julia
using ModesOnManifolds, ModelingToolkit, DomainSets
using ModelingToolkit: t_nounits as t, D_nounits as Dt
@parameters κ Ta A
@variables r z θ u(..)
U, Dr, Dz = u(t, r, z, θ), Differential(r), Differential(z)

Ω = SolidCylinder(0.5, 2.0)
bcs = [u(0, r, z, θ) ~ 0,
       u(t, r, 0, θ) ~ A * (1 - cos(3t)),                        # a value that moves
       Dr(u(t, 0.5, z, θ)) + 2 * u(t, 0.5, z, θ) ~ 2 * Ta,
       Dz(u(t, r, 2, θ)) ~ 0]
@named rod = PDESystem([Dt(U) ~ κ * Δ(U)], bcs, [(r, z, θ) ∈ Ω, t ∈ Interval(0.0, 1.0)],
    [t, r, z, θ], [U], [κ => 0.2, Ta => 0.1, A => 1.0])

prob = discretize(rod, SpectralDiscretization(Ω, t; M = 2, N = 16, J = 32))
sol = solve(prob; dt = 0.01, saveat = 0.1)
sol(1.0, 0.0, [0.0, 0.5, 1.0], 0.0; dv = U)       # on the axis, the base included
warmer = solve(remake(prob; p = [Ta => 0.3]); dt = 0.01)
```

[docs/SYMBOLIC.md](docs/SYMBOLIC.md) is the reference: coordinates, wall conditions, which terms are
exact, steppers, solutions and `remake`.

## Domains

| Domain | Symbolic | Array | Wall conditions |
|---|---|---|---|
| Flat torus, any dimension | `FlatTorus` | `TorusDomain` | none, closed |
| Sphere S² and Sⁿ | `RoundSphere(n)` | `SphereDomain`, `HypersphereDomain` | none, closed |
| Curved surface over a torus or sphere, also from a mesh | `CurvedSurface` | `ParametricSurface` | none, closed |
| Ball in 3 or more dimensions | `SolidBall(d)` | `BallDomain`, `HyperballDomain` | any, on `:wall` |
| Cylinder | `SolidCylinder` | `CylinderDomain` | any, on `:side`, `:base`, `:top` |
| Periodic cylinder | `SolidCylinder(...; periodic = true)` | `CylinderDomain(...; periodic = true)` | any, on `:side` |
| Solid torus | `SolidTorus` | `SolidTorusDomain` | any, on `:side` |
| Annulus | `Annulus` | `AnnulusDomain` | any, on `:inner`, `:outer` |
| Solid from a mesh | not yet | `MappedBall` | any, on its one wall |

"Any" is a fixed value, a flux (insulation included) or a Robin condition, with data that may vary in
space and time.

## Benchmarks

Work-precision diagrams against MethodOfLines.jl and Ferrite.jl are in `docs/figures/wpd_*.png`;
`bench/wpd/run_all.sh` reproduces them. All problems have exact solutions, errors are measured at
each method's own nodes, and times are solve times on a shared machine (run-to-run spread about
1.3 times, so read margins under 2 times as ties). Our runs used 4 threads; Ferrite ran on one.
They used the Cox–Matthews scheme, `SpectralETDRK4`, which measures the same as the present default on
these periodic problems (median error ratio 1.00, cost per step 0.98 to 1.03).
The benchmarks on curved surfaces used an earlier coefficient for the implicit part. The present default
is more conservative. On the benchmark surface the time-step error is unchanged to within 20%; on
strongly distorted surfaces it is up to about 6 times larger than with the earlier settings.

![Work-precision diagram for Allen–Cahn in two dimensions](docs/figures/wpd_allencahn2d.png)

**Where this package is faster.** On smooth problems, from moderate accuracy down:

| Problem | Error | This package | Best other |
|---|---|---|---|
| Allen–Cahn, 2D periodic | 10⁻⁵ | 0.3 ms | MethodOfLines Fourier, 1.6 ms |
| Allen–Cahn, 2D periodic | 10⁻⁹ | 9 ms | MethodOfLines Fourier, 75 ms |
| Reaction–diffusion, 3D periodic | 10⁻⁵ | 8 ms | Ferrite quadratic, 13 s |
| Allen–Cahn on the sphere | 10⁻⁵ | 36 ms | Ferrite quadratic, 0.6 s |

**Where it is slower.**

- Loose accuracy on the sphere: at errors of 3·10⁻² and coarser, linear finite elements solve 2 to
  4 times faster.
- Unresolved steep fronts: on a viscous Burgers front at an error of 0.3, first-order upwind is 10
  times faster. Once the front is resolved (3·10⁻² and below) this package is ahead again.
- Discontinuous data: on a square wave in a variable-coefficient flow, a WENO5 finite-difference
  code is 18 times faster at 10⁻² away from the jumps and has no overshoot, where spectral
  methods show Gibbs oscillations.

**Dealiasing.** The default is `oversample = 1`, which is the most accurate setting when the
solution is resolved. When the grid spacing exceeds about 4 times the smallest feature (for
Burgers, 4 times the viscosity), the default can blow up; use `oversample = 3//2` there.

## The array interface

Below the symbolic interface is ModesOnManifoldsCore, in `lib/`. It works on plain arrays: plans with
`analyze` and `synthesize`, `SpectralProblem` with a symbol and a nonlinear function, and wall loads
and lifts. `using ModesOnManifolds` exports all of it. Use it for what the symbolic interface does not
cover: vector fields (Navier–Stokes, Maxwell, shallow water), solids from meshes, and implicit
steppers on curved geometry. The benchmarks above were run with it.

- [docs/ARRAYS.md](docs/ARRAYS.md): an example, and what is implemented
- [docs/NOTES.md](docs/NOTES.md): conventions and time stepping
- [docs/VECTOR_DESIGN.md](docs/VECTOR_DESIGN.md): vector fields
- [docs/CAD_PIPELINE.md](docs/CAD_PIPELINE.md): meshes from CAD
- [docs/fft_backends.md](docs/fft_backends.md): FFT backends; the default is FFTL.jl
- [`examples/`](examples): scripts for tori, balls, cylinders, surfaces and vector fields

The two interfaces dealias differently. The symbolic one picks `oversample` from the polynomial degree
of the equation; the array interface defaults to 1.

## Meshes from CAD (experimental)

`surface_from_mesh` and `solid_from_mesh` turn a triangle mesh (STL, OBJ) into a surface or a solid.
They are the current path; in the symbolic interface it is `CurvedSurface(mesh_embedding("part.stl"))`.
`sphere_map` is an older conformal map. It is still what `mesh_to_grid` and `grid_to_mesh` use to move
data between a mesh and the grid, as in the animation.

This works for closed parts without through-holes that are smooth or have a few sharp edges: about
10⁻⁷ on smooth shapes and about three digits with sharp edges. Detailed parts (thin blades, limbs,
many features) get a map, but eigenvalues were off by 3 to 21% in our tests at the default settings; the
pipeline warns when its own estimate exceeds 0.5%, and finite elements are the right tool there. See
[docs/CAD_PIPELINE.md](docs/CAD_PIPELINE.md).

## Limits

- **Equations.** No complex or vector-valued unknowns, no algebraic constraints or mass matrices, no
  coupled steady systems. `Δ(Δ(u))` works on tori and spheres only.
- **Walls.** Every unknown needs a condition on every face. On one face all unknowns need the same
  Robin coefficient, or all a fixed value. That coefficient determines the modes, so `remake` cannot
  change it; it can change the data.
- **Time order with walls.** Orders measured with moving wall data:

  | Terms besides `κ * Δ(u)` | the default | `SpectralBDF(4)` |
  |---|---|---|
  | reaction and source | 3.8 to 4.1 | 3.8 to 4.1 |
  | first derivatives of `u` | 2.5 to 4.1 | 3.9 to 4.1 |
  | variable or nonlinear diffusion | 2.0 to 3.2 | 3.9 to 4.0 where stable |

  The default is `SpectralETDRK4K`, and `SpectralETDRK4` for variable or nonlinear diffusion. The last
  row holds down to errors of about 1e-7; see [docs/SYMBOLIC.md](docs/SYMBOLIC.md).

- **Variable diffusion limits the step.** In `div(k * ∇(u))` only the constant part of `k` is implicit.
  For stability at large steps it must be at least 0.5 of the largest value of `k` with
  `SpectralETDRK4`, the default for such terms, and 0.596 with `SpectralETDRK4K` (measured). Below that
  the result can be wrong but finite, with the retcode `Success`. If `k` depends on position only, a
  warning at the start names the ratio. If `k` depends on `u` there is no such check: halve `dt` and
  compare. `SpectralBDF` always warns on such terms, because it is stable only while the varying part is
  below about 1/15 of the constant part. If the solution becomes infinite or `NaN`, `sol.retcode` is
  `Unstable` and a warning names the cause.
- **Geometry.** Meshes must describe one closed surface without through-holes. Sharp edges converge
  only algebraically, strongly bent shapes and thin limbs converge slowly, and accuracy is limited by
  the mesh. With the older `sphere_map`, elongated shapes also lose accuracy quickly.
- **GPUs.** The tests run on CPU arrays and, for many components, on a mock GPU array. Runs on real GPUs
  are separate and do not cover everything; the symbolic interface has not been run on one.

## Tests

The symbolic package and the array core have separate suites:

```sh
julia --project=. -t 4 -e 'using Pkg; Pkg.test()'
julia --project=lib/ModesOnManifoldsCore -t 4 -e 'using Pkg; Pkg.test()'
```
