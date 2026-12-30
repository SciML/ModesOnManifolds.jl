module TestMeshMap

using Test, ModesOnManifoldsCore, LinearAlgebra, Printf

include("meshes.jl")

const P = plan(SphereDomain(128))
const LEVELS = 3:5

# Area factor of the grid embedding, |E_θ × E_φ| in the sphere's orthonormal frame.
function area_factor_of(p, X, Y, Z)
    E = map(f -> gradient(p, analyze(p, f)), (X, Y, Z))
    a, b = map(first, E), map(last, E)
    return @. sqrt((a[2] * b[3] - a[3] * b[2])^2 + (a[3] * b[1] - a[1] * b[3])^2 + (a[1] * b[2] - a[2] * b[1])^2)
end
area_of(p, m) = integrate(p, area_factor_of(p, m.X, m.Y, m.Z))

# Largest |G - ρI| / ρ on the grid: how far the sampled embedding is from conformal.
function conformal_defect(p, m)
    E = map(f -> gradient(p, analyze(p, f)), (m.X, m.Y, m.Z))
    a, b = map(first, E), map(last, E)
    ρ = area_factor_of(p, m.X, m.Y, m.Z)
    G(u, v) = u[1] .* v[1] .+ u[2] .* v[2] .+ u[3] .* v[3]
    return maximum(max.(abs.(G(a, a) .- ρ), abs.(G(b, b) .- ρ), abs.(G(a, b))) ./ ρ)
end

# Reference area of a smooth star-shaped surface, independent of any mesh map.
function exact_area(project)
    p = plan(SphereDomain(64; oversample = 2))
    x, y, z = cartesian_nodes(p)
    points = map((a, b, c) -> project((a, b, c)), x, y, z)
    return integrate(p, area_factor_of(p, ntuple(k -> getindex.(points, k), 3)...))
end

spheroid_area(a, c) = (e = sqrt(1 - a^2 / c^2); 2π * a^2 * (1 + c / (a * e) * asin(e)))

@testset "icosphere is the identity up to rotation" begin
    angle = Float64[]
    for n in LEVELS
        mesh = icosphere(n)
        m = sphere_map(P, mesh.vertices, mesh.triangles)
        V, S = m.vertices, m.vertex_points
        F = svd(V * S')
        misfit = maximum(norm, eachcol(F.U * F.Vt * S - V))
        ρ = area_factor_of(P, m.X, m.Y, m.Z)
        radius = @. sqrt(m.X^2 + m.Y^2 + m.Z^2)
        push!(angle, m.quality.angle_mean)
        @printf("ico %d: angle %.3f/%.3f deg, contrast %.4f, rotation misfit %.2e, radius %.5f..%.5f, ρ %.3f..%.3f\n",
            n, m.quality.angle_mean, m.quality.angle_max, m.quality.area_contrast, misfit, extrema(radius)..., extrema(ρ)...)
        @test m.quality.bijective
        @test misfit < 0.05 / 2.0^(n - 3)
        @test maximum(radius) <= 1 + 1e-12 && minimum(radius) > 1 - 0.02 / 4.0^(n - 3)
        @test area_of(P, m) ≈ total_area(mesh) rtol = 2e-3
    end
    @test angle[1] < 0.2 && all(angle[2:end] .< 0.6 .* angle[1:(end - 1)])
end

shapes = [
    ("ellipsoid 1:1.2:1.5", n -> ellipsoid(n; a = 1.0, b = 1.2, c = 1.5), nothing),
    ("spheroid 1:1:3", n -> ellipsoid(n; a = 1.0, b = 1.0, c = 3.0), spheroid_area(1.0, 3.0)),
    ("bumpy blob", bumpy_blob, nothing),
]

@testset "distortion and area under refinement" begin
    println("shape                n  nv     angle mean/max (deg)  contrast  ratio p1/p99   area: mesh/exact-1  ∫ρ/mesh-1")
    for (name, make, known) in shapes
        exact = something(known, exact_area(make(0).project))
        known === nothing || @test exact_area(make(0).project) ≈ known rtol = 1e-8
        angle, gap = Float64[], Float64[]
        for n in LEVELS
            mesh = make(n)
            m = sphere_map(P, mesh.vertices, mesh.triangles)
            q, A = m.quality, area_of(P, m)
            push!(angle, q.angle_mean)
            push!(gap, abs(A / exact - 1))
            @printf("%-20s %d  %-6d %7.3f / %-7.3f     %8.2f  %.2f / %-6.2f   %+.2e           %+.2e\n", name, n,
                length(mesh.vertices), q.angle_mean, q.angle_max, q.area_contrast, q.area_percentiles...,
                total_area(mesh) / exact - 1, A / total_area(mesh) - 1)
            @test q.flipped == 0 && q.bijective
            @test A ≈ total_area(mesh) rtol = 2e-3
        end
        @test all(angle[2:end] .< 0.65 .* angle[1:(end - 1)])
        @test all(gap[2:end] .< 0.5 .* gap[1:(end - 1)])
    end
end

@testset "non-star-shaped surface" begin
    s = icosphere(4)
    bent = [(x + 1.05 * z^2, y, 3z) for (x, y, z) in s.vertices]
    q = parameterisation_quality(bent, s.triangles, spherical_parameterisation(bent, s.triangles))
    @printf("bent 1:1:3: angle %.3f/%.3f deg, contrast %.1f, flipped %d\n", q.angle_mean, q.angle_max, q.area_contrast, q.flipped)
    @test q.bijective
end

@testset "band-limited embedding" begin
    println("surface          degree  distance to vertices max / rms   ρ min..max        ∫ρ/mesh-1   |G-ρI|/ρ max")
    for (name, mesh) in (("bumpy blob 5", bumpy_blob(5)), ("spheroid 1:1:3 5", ellipsoid(5; a = 1.0, b = 1.0, c = 3.0)))
        errors = Float64[]
        for lb in (16, 32, 64, 128)
            m = sphere_map(P, mesh.vertices, mesh.triangles; bandlimit = lb)
            push!(errors, m.smoothing.rms)
            @printf("%-16s %-6d  %.2e / %.2e             %.3f..%-8.3f  %+.2e   %.2e\n", name, lb, m.smoothing.max,
                m.smoothing.rms, extrema(area_factor_of(P, m.X, m.Y, m.Z))..., area_of(P, m) / total_area(mesh) - 1,
                conformal_defect(P, m))
        end
        @test errors[3] < errors[2] < errors[1]
        @test errors[4] < 0.005
    end
end

@testset "vertex data round trip" begin
    f(x, y, z) = sin(2x) + y * z + cos(3z)
    # The grid must be finer than the mesh, or the kinks of the data alias.
    p = plan(SphereDomain(255))
    errors, interpolation = Float64[], Float64[]
    for n in LEVELS
        mesh = bumpy_blob(n)
        m = sphere_map(p, mesh.vertices, mesh.triangles)
        @test mesh_to_grid(m, m.vertices[1, :]) == m.X
        @test mesh_to_grid(m, ones(length(mesh.vertices))) ≈ ones(gridsize(p))
        values = [f(v...) for v in mesh.vertices]
        difference = grid_to_mesh(p, m, analyze(p, mesh_to_grid(m, values))) .- values
        push!(errors, maximum(abs, difference))
        push!(interpolation, maximum(abs, mesh_to_grid(m, values) .- f.(m.X, m.Y, m.Z)))
        @printf("blob %d: round trip max %.2e, rms %.2e; mesh->grid interpolation max %.2e\n", n,
            errors[end], norm(difference) / sqrt(length(values)), interpolation[end])
    end
    @test issorted(errors; rev = true) && errors[end] < 0.35 * errors[1]
    @test errors[end] < 1.5e-3
    @test all(errors .< interpolation)
    @test all(interpolation[2:end] .< 0.3 .* interpolation[1:(end - 1)])     # second order
end

@testset "uneven triangles" begin
    mesh = bumpy_blob(4)
    for seed in (1, 3, 5)
        V = jitter(mesh, 0.4, seed)
        radial = parameterisation_quality(V, mesh.triangles, radial_parameterisation(V, mesh.triangles; center = (0, 0, 0)))
        m = sphere_map(P, V, mesh.triangles)
        angles = [a for t in mesh.triangles for a in ModesOnManifoldsCore._angles(Tuple(V[i] for i in t))]
        @printf("jitter 0.4 seed %d: mesh angles %.1f..%.1f deg, map angle %.3f/%.3f, contrast %.2f, flipped %d\n", seed,
            rad2deg.(extrema(angles))..., m.quality.angle_mean, m.quality.angle_max, m.quality.area_contrast, m.quality.flipped)
        @test radial.flipped == 0     # the input itself does not fold
        @test m.quality.bijective
    end
end

@testset "no flipped triangles up to jitter 0.4" begin
    mesh = bumpy_blob(4)
    for amount in (0.3, 0.4), seed in 1:10
        V = jitter(mesh, amount, seed)
        @test parameterisation_quality(V, mesh.triangles, spherical_parameterisation(V, mesh.triangles)).flipped == 0
    end
end

@testset "radial alternative and input layouts" begin
    mesh = ellipsoid(3; a = 1.0, b = 1.0, c = 3.0)
    radial = sphere_map(P, mesh.vertices, mesh.triangles; method = :radial)
    conformal = sphere_map(P, mesh.vertices, mesh.triangles)
    @test radial.quality.bijective
    @test radial.quality.angle_mean > 3 * conformal.quality.angle_mean
    V = [v[k] for v in mesh.vertices, k in 1:3]
    F = [t[k] for t in mesh.triangles, k in 1:3]
    @test spherical_parameterisation(V, F) == conformal.vertex_points
    torus = torus_mesh(16, 8)
    @test_throws ArgumentError spherical_parameterisation(torus.vertices, torus.triangles)
    @test_throws ArgumentError spherical_parameterisation(mesh.vertices, mesh.triangles[2:end])
end

end
