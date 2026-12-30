# ModesOnManifolds.jl

Spectral PDE solving on tori, spheres, balls and smooth surfaces, by mapping each shape to a model
geometry where the modes are known and treating the constant-coefficient linear part exactly.
The code is generic over the array type, so it runs on CPU and GPU arrays; MIT licence.

![Gray–Scott stripes growing on a rotating, lumpy closed surface](docs/readme/blob_pattern.gif)

A reaction–diffusion pattern on a surface given only as a triangle mesh
([mp4](docs/readme/blob_pattern.mp4)).

## The simulation behind it

From the repository root, in an environment with this package:

```julia
using ModesOnManifolds
include("bench/meshes.jl")    # bumpy_blob: a closed triangle mesh

function simulate(mesh, times; L = 96)
    p = plan(SphereDomain(L; oversample = 2))
    m = sphere_map(p, mesh.vertices, mesh.triangles; bandlimit = 48)   # mesh -> sphere
    S = ParametricSurface(p, m.X, m.Y, m.Z)                            # its metric
    reaction!(dU, (u, v), ctx, params, t) =                            # Gray–Scott
        (dU[1] .= 0.035 .* (1 .- u) .- u .* v .^ 2; dU[2] .= u .* v .^ 2 .- 0.095 .* v)
    problem = surface_problem(S, 2; diffusion = (1.6e-4, 0.8e-4), reaction!)
    x, y, z = cartesian_nodes(p)                                       # eight initial spots
    spot(k, h = 1 - (2k - 1) / 8, r = sqrt(1 - h^2)) =
        exp.(-60 .* ((x .- r * cos(2.4k)) .^ 2 .+ (y .- r * sin(2.4k)) .^ 2 .+ (z .- h) .^ 2))
    seed = 0.5 .* min.(sum(spot, 1:8), 1)
    sol = solve(problem, (1 .- seed, seed), (0.0, times[end]); dt = 1.0, saveat = times)
    frames = [grid_to_mesh(p, m, analyze(p, v)) for (u, v) in sol.u]   # back to the mesh
    return frames, S, m
end

frames, S, m = simulate(bumpy_blob(6; amplitude = 1.6), 0.0:500.0:5000.0)   # frames[k]: v at each vertex
```

The full script, including the rendering with CairoMakie, is
[`examples/readme_animation.jl`](examples/readme_animation.jl).

## Status

Nothing is registered yet. The API may change.

**Implemented and tested**

- Flat tori in any dimension, the sphere S², the spheres S³ and S⁴, balls in 3, 4 and 5 dimensions,
  the cylinder, the annulus, and the flat and curved solid torus.
- Closed surfaces built from triangle meshes, by a map to the sphere.
- Exponential time stepping with the linear part applied exactly per mode, and implicit steppers for
  curved geometries.
- Vector calculus: Navier–Stokes and Maxwell on tori, flow on the sphere and on curved surfaces,
  Maxwell in a conducting ball.
- FFTL.jl is the default FFT on CPU and GPU. Another backend can be chosen per plan with `fft = ...`.

The tests run on CPU arrays and, for many components, on a mock GPU array. Runs on real GPUs are
separate and do not cover everything.

**Experimental**

- Triangle meshes exported from CAD (STL, OBJ), as surfaces and as solids. This works for closed
  parts without through-holes that are smooth or have a few sharp edges: about 10⁻⁷ on smooth
  shapes and about three digits with sharp edges. Detailed parts (thin blades, limbs, many
  features) get a map, but eigenvalues were off by 3 to 21% in our tests; the pipeline warns when
  its own estimate exceeds 0.5%, and finite elements are the right tool there. See
  [`docs/CAD_PIPELINE.md`](docs/CAD_PIPELINE.md).
- The ModelingToolkit frontend is this package itself: see [docs/SYMBOLIC.md](docs/SYMBOLIC.md). The array
  interface described here lives in `lib/ModesOnManifoldsCore` and is re-exported. It
  covers tori, spheres and curved surfaces; domains with walls are reachable only through the
  array interface for now.

**Limits**
- Meshes must describe a single closed surface without through-holes (sphere-like). Elongated shapes
  give very uneven maps and lose accuracy quickly. Sharp edges and corners converge only algebraically.
- On meshes, accuracy is limited by the mesh geometry, not the solver. With `sphere_map` the error
  falls at second order in the mesh size (about 10⁻³ at 2,500 vertices, 3·10⁻⁵ at 160,000), so
  finite elements with curved elements are as good or better there. On exact geometry the error
  falls spectrally.
- At walls with time-varying forcing, the default `SpectralETDRK4` stepper drops from fourth to
  about third order for reactions, and lower for gradient terms. `SpectralETDRK4K` (Krogstad
  stages) restores fourth order for reactions and about third for gradient terms, at 1 to 8% more
  time per step; the default remains better for stiff dispersive problems at large steps.

## Benchmarks

Work-precision diagrams against MethodOfLines.jl and Ferrite.jl are in `docs/figures/wpd_*.png`;
`bench/wpd/run_all.sh` reproduces them. All problems have exact solutions, errors are measured at
each method's own nodes, and times are solve times on a shared machine (run-to-run spread about
1.3 times, so read margins under 2 times as ties). Our runs used 4 threads; Ferrite ran on one.

![Work-precision diagram for Allen–Cahn in two dimensions](docs/figures/wpd_allencahn2d.png)

**Where this package is faster.** On smooth problems, from moderate accuracy down:

| Problem | Error | This package | Best other |
|---|---|---|---|
| Allen–Cahn, 2D periodic | 10⁻⁵ | 0.24 ms | MethodOfLines Fourier, 2.0 ms |
| Allen–Cahn, 2D periodic | 10⁻⁹ | 6.7 ms | MethodOfLines Fourier, 175 ms |
| Reaction–diffusion, 3D periodic | 10⁻⁵ | 9.3 ms | Ferrite quadratic, 15 s |
| Allen–Cahn on the sphere | 10⁻⁵ | 37 ms | Ferrite quadratic, 1.1 s |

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

## Tests

The symbolic package and the array core have separate suites:

```sh
julia --project=. -t 4 -e 'using Pkg; Pkg.test()'
julia --project=lib/ModesOnManifoldsCore -t 4 -e 'using Pkg; Pkg.test()'
```
