# Manufactured Poisson problem on a triangle mesh of an ellipsoid: the mesh
# pipeline and Ferrite on the same meshes, both against the exact solution.
#   julia --project=bench -t 8 bench/manufactured_surface.jl
# Writes bench/results/manufactured_surface.json.

using LinearAlgebra, Printf, JSON3
import ModesOnManifolds as HL
using FFTW # CPU transforms; a weak dependency of ModesOnManifolds
include(joinpath(@__DIR__, "meshes.jl"))
include(joinpath(@__DIR__, "ferrite", "problems.jl"))
import .FerriteRef as FR
BLAS.set_num_threads(1)

const AXES = (1.0, 1.2, 1.5)
radius(d) = 1 / norm(d ./ AXES)

exact((x, y, z)) = x * y + z^3 / 2 + sin(2x)
gradu((x, y, z)) = [y + 2cos(2x), x, 3z^2 / 2]
hessu((x, y, z)) = [-4sin(2x) 1 0; 1 0 0; 0 0 3z]

# -Δ_s u on the level set F = Σ (x_i/a_i)² = 1:
# Δ_s u = Δu - nᵀ(∇²u)n - (div n)(n·∇u).
function source(q)
    ∇F = [2q[i] / AXES[i]^2 for i in 1:3]
    H = Diagonal([2 / a^2 for a in AXES])
    n = ∇F / norm(∇F)
    divn = (tr(H) - dot(n, H, n)) / norm(∇F)
    U = hessu(q)
    return -(tr(U) - dot(n, U, n) - divn * dot(n, gradu(q)))
end

function radial_mesh(level)
    s = icosphere(level)
    project(p) = (d = p ./ norm(p); radius(d) .* d)
    return (vertices = map(project, s.vertices), triangles = s.triangles, project = project)
end

comparison = radial_mesh(3)
ncompare = length(comparison.vertices)
weights = vertex_areas(comparison)
# both solutions are defined up to a constant
function distance(u)
    ue = exact.(comparison.vertices)
    centre(v) = v .- sum(weights .* v) / sum(weights)
    a, b = centre(u), centre(ue)
    return sqrt(sum(weights .* abs2.(a .- b)) / sum(weights .* abs2.(b)))
end

records = []
function record!(method, level, unknowns, error)
    push!(records, (; method, level, unknowns, error))
    @printf("%-16s level %d n %7d error %.2e\n", method, level, unknowns, error)
    flush(stdout)
end

for level in 3:7
    mesh = radial_mesh(level)
    for (name, order, curved) in (("ferrite-P1", 1, true), ("ferrite-P2-flat", 2, false), ("ferrite-P2", 2, true))
        fem = FR.assemble_surface(mesh; order, curved)
        record!(name, level, FR.ndofs_fem(fem), distance(FR.solve_poisson(fem, source).u[1:ncompare]))
    end
    points = HL.spherical_parameterisation(mesh.vertices, mesh.triangles)
    for (L, lb) in ((64, 48), (128, 128))
        p = HL.plan(HL.SphereDomain(L; oversample = 2))
        m = HL.sphere_map(p, mesh.vertices, mesh.triangles; points, bandlimit = lb)
        S = HL.ParametricSurface(p, m.X, m.Y, m.Z)
        X, Y, Z = S.positions
        f = broadcast((a, b, c) -> source((a, b, c)), X, Y, Z)
        f .-= HL.surface_mean(S, f)
        u = HL.surface_poisson(S, f).u
        v = HL.evaluate(p, HL.analyze(p, u), ntuple(k -> m.vertex_points[k, 1:ncompare], 3)...)
        record!("mesh L=$L lb=$lb", level, (L + 1)^2, distance(v))
    end
end

# the exact embedding, to check the manufactured source itself
for L in (32, 64)
    p = HL.plan(HL.SphereDomain(L; oversample = 2))
    S = HL.ParametricSurface(p, HL.radial_embedding(p, (θ, φ) -> radius((sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ))))...)
    X, Y, Z = S.positions
    u = HL.surface_poisson(S, broadcast((a, b, c) -> source((a, b, c)), X, Y, Z)).u
    directions = [v ./ norm(v) for v in comparison.vertices]
    v = HL.evaluate(p, HL.analyze(p, u), ntuple(k -> [d[k] for d in directions], 3)...)
    record!("analytic L=$L", 0, (L + 1)^2, distance(v))
end

mkpath(joinpath(@__DIR__, "results"))
open(joinpath(@__DIR__, "results", "manufactured_surface.json"), "w") do io
    JSON3.pretty(io, (; records, axes = AXES, load = Sys.loadavg()[1]))
end
