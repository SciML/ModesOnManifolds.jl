# The array interface

ModesOnManifoldsCore works on plain arrays: a plan for a domain, a state of coefficients, and a
function for the nonlinear part. `using ModesOnManifolds` exports all of it.

## The simulation behind the animation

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
[`examples/readme_animation.jl`](../examples/readme_animation.jl).

## Implemented and tested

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

## Accuracy

- With `sphere_map` the error on a mesh falls at second order in the mesh size (about 10⁻³ at 2,500
  vertices, 3·10⁻⁵ at 160,000), so finite elements with curved elements are as good or better there.
  On exact geometry the error falls spectrally. For `surface_from_mesh` see
  [CAD_PIPELINE.md](CAD_PIPELINE.md).
- At walls with time-varying forcing, `SpectralETDRK4` (Cox–Matthews) drops from fourth to about
  third order for reactions, and lower for gradient terms. The default, `SpectralETDRK4K` (Krogstad
  stages), keeps fourth order for reactions and about third for gradient terms, at 1 to 8% more time
  per step. `SpectralETDRK4` remains better for stiff dispersive problems at large steps.
