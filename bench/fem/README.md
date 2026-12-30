# FiniteElementMethod.jl reference benchmarks

Independent of ModesOnManifolds. Checked against FiniteElementMethod.jl `42bbb1c` (read-only checkout).

```sh
julia --project=bench/fem -t 8 bench/fem/run.jl
```

writes `bench/results/fem_validation.json` and `docs/figures/fem_convergence.png`.

The environment pins Symbolics 7.48.0, SymbolicUtils 4.54.0, ModelingToolkit 11.46.1,
ModelingToolkitBase 1.78.1 and RuntimeGeneratedFunctions 0.5.27 (the checkout's manifest). With the
newest releases on Julia 1.12.6 the package fails to precompile (`syntax: malformed expression`).

## Supported and not supported

| | |
|---|---|
| Periodic boundary conditions (flat torus) | No. `periodic boundary conditions are not supported` (`src/frontend.jl:111,371`); no keyword to pass Ferrite constraints |
| Surface meshes in 3D (sphere, blob), Laplace–Beltrami | No. `MeshDomain` accepts the mesh, `discretize` fails: `CellValues (sdim=2) and coordinates (sdim=3)` (`src/space.jl:70-75`) |
| Heat, Allen–Cahn, Gray–Scott, steady Poisson on flat domains | Yes |
| Wave `Dt(Dt(u))` | No; yes as `u_t = v, v_t = c²Δu` |

The sphere problems are a user-side reformulation: stereographic coordinates turn the hemisphere into
the unit disk with `Δ_S = Δ/ρ`, `ρ = 4/(1+x²+y²)²`, and parity in z supplies the equator condition.
This works for the sphere with symmetric data only, not for a general surface.

## Problems

Flat problems are on `[0, π]²`. Zero flux is the even extension and `u = 0` the odd extension of a
`2π`-periodic torus problem.

| function | equation | boundary | initial condition / source | parameters | T |
|---|---|---|---|---|---|
| `heat` | `u_t = κΔu` | zero flux | `cos x cos y + 0.5 cos 2x cos 3y` | κ=1 | 0.5 |
| `poisson` | `-Δu = f` | u=0 | exact `u = sin x sin y + 0.5 sin 2x sin 3y` | | |
| `wave` | `u_t=v, v_t=c²Δu` | zero flux | `u=cos x cos y`, `v=0` | c=1 | 2 |
| `allen_cahn` | `u_t = ε²Δu+u-u³+s` | zero flux | exact `cos t cos x cos 2y` | ε=0.1 | 1 |
| `allen_cahn_free` | `u_t = ε²Δu+u-u³` | zero flux | `0.5 cos x cos 2y + 0.1 cos 3x cos y` | ε=0.1 | 2 |
| `gray_scott` | `u_t=Du Δu-uv²+F(1-u)`, `v_t=Dv Δv+uv²-(F+k)v` | zero flux | `u=1-b/2, v=b/4`, `b=((1+cos x)(1+cos y)/4)⁴` | Du=1e-2, Dv=5e-3, F=0.04, k=0.06 | 50 |
| `heat_sphere` | `u_t = κΔ_S u` | full sphere | `(3z²-1)/2 + x² - y²`, exact `e^{-6κT} u0` | κ=1 | 0.2 |
| `poisson_sphere` | `-Δ_S u = f` | full sphere | exact `u = z + 3xz`, `f = 2z + 18xz` | | |

## API

`FEMBench.<function>(n; order = 1, points, reltol = 1e-8, abstol = reltol/100, reps = 3)` returns
`(; values, dofs, discretise_seconds, solve_seconds, discretise_compile_seconds, solve_compile_seconds)`.

- `n`: cells per side (flat) or elements per quarter circle (sphere). `order`: 1 or 2.
- `points`: vector of `(x, y)`; `values[i, f]` is field `f` at point `i`. For the sphere these are
  stereographic coordinates of the northern hemisphere; `hemisphere_grid()` gives points, the matching
  `(θ, φ)` and quadrature weights. `square_grid()` gives points and weights for the flat problems.
- `dofs` counts all fields; for the sphere it covers one hemisphere.
- Timings follow a warm-up run of the identical configuration and are the minimum of up to `reps` runs.
  Mesh generation and `PDESystem` construction are not timed. BLAS is single-threaded.
