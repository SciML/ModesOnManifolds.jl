using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

module TestCad

using Test, ModesOnManifolds, LinearAlgebra, Printf, JLArrays
include(joinpath(@__DIR__, "..", "bench", "cad", "shapes.jl"))

@testset "file formats and repair" begin
    mktempdir() do dir
        s = icosphere(2)
        V, F = clean_mesh(read_mesh(write_stl(joinpath(dir, "ball.STL"), s.vertices, s.triangles))...)
        @test size(V, 2) == length(s.vertices) && size(F, 2) == length(s.triangles)
        @test mesh_genus(F) == 0
        @test MM._volume(V, F) ≈ MM._volume(MM._triples(Float64, s.vertices), MM._triples(Int, s.triangles)) rtol = 1e-6

        c = cube()
        ascii = joinpath(dir, "cube.stl")
        open(ascii, "w") do io
            println(io, "solid cube")
            for (k, t) in enumerate(c.triangles)
                # Every third facet is written inside out, and all normals are zero.
                corners = k % 3 == 0 ? reverse(t) : t
                println(io, " facet normal 0 0 0\n  outer loop")
                foreach(i -> println(io, "   vertex ", join(c.vertices[i], " ")), corners)
                println(io, "  endloop\n endfacet")
            end
            println(io, "endsolid cube")
        end
        V, F = clean_mesh(read_mesh(ascii)...)
        @test size(V, 2) == 8 && MM._volume(V, F) ≈ 1

        obj = joinpath(dir, "cube.obj")
        open(obj, "w") do io
            foreach(v -> println(io, "v ", join(v, " ")), c.vertices)
            foreach(f -> println(io, "f ", join((string(i, "//1") for i in f), " ")), [(4, 3, 2, 1), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8)])
        end
        V, F = clean_mesh(read_mesh(obj)...)
        @test size(V, 2) == 8 && MM._volume(V, F) ≈ 1
        @test_throws ArgumentError read_mesh(joinpath(dir, "part.step"))
        write(joinpath(dir, "junk.stl"), "not a mesh")
        @test_throws ArgumentError read_mesh(joinpath(dir, "junk.stl"))
    end

    # A gap that only a tolerance closes, and a T-junction closed by a flat facet.
    c = cube()
    corners = [c.vertices[i] .+ (k == 1 ? 1e-8 : 0.0) for (k, t) in enumerate(c.triangles) for i in t]
    V, F = clean_mesh(corners, reshape(1:length(corners), 3, :))
    @test size(V, 2) == 8 && mesh_genus(F) == 0
    V, F = clean_mesh([0.0 1 0 0 0.5; 0 0 1 0 0; 0 0 0 1 0], [1 1 2 1 5 1; 3 4 3 5 2 2; 2 3 4 4 4 5])
    @test MM._volume(V, F) ≈ 1 / 6 && all(t -> MM._area(MM._corners(V, F, t)) > 0.1, axes(F, 2))

    R = refine_mesh(clean_mesh(c.vertices, c.triangles)..., 0.2)
    @test MM._volume(R...) ≈ 1 && mesh_genus(R[2]) == 0
    @test maximum(norm(R[1][:, R[2][k, t]] - R[1][:, R[2][mod1(k + 1, 3), t]]) for t in axes(R[2], 2), k in 1:3) <= 0.2
end

@testset "vertices that lie on the wrong smooth surface" begin
    # Every vertex of the capped cylinder is also on an ellipsoid; only the facets tell.
    V, F = clean_mesh(cylinder(96)...)
    @test_throws "do not describe the surface" mesh_embedding((V, F); refine = false)
    e = mesh_embedding((V, F); maxdegree = 16)
    @test e.report.refined
    p = plan(BallDomain(16; boundary = :neumann))
    S = MappedBall(p, e(p.spheres[1])...)
    @test solid_integrate(S, one.(S.jacobian)) ≈ 2π rtol = 1e-2
end

@testset "rejected inputs" begin
    s = icosphere(2)
    shifted = [v .+ 5 for v in s.vertices]
    n = length(s.vertices)
    message(f) = try f(); "" catch err; sprint(showerror, err) end
    torus = torus_mesh(24, 12)
    @test occursin("1 through-hole", message(() -> mesh_embedding(torus)))
    @test occursin("gaps", message(() -> mesh_embedding((s.vertices, s.triangles[2:end]))))
    @test occursin("shells", message(() -> mesh_embedding(([s.vertices; shifted], [s.triangles; [t .+ n for t in s.triangles]]))))
end

@testset "spheroids 1:1:$c" for c in (1.5, 3.0, 6.0, 10.0)
    # 162 vertices of a scaled icosphere, and a latitude-longitude mesh through an STL file.
    e = mesh_embedding(ellipsoid(2; a = 1.0, b = 1.0, c))
    show_report("spheroid 1:1:$c", e.report)
    @test e.report.geometry_error < 1e-11 && e.report.degree == 1
    @test e.report.stretch ≈ c rtol = 1e-2     # sampled on a grid without a node on the equator
    errors = map(L -> surface_poisson_error(surface_from_mesh(e; L).surface, spheroid_level(c)), (16, 32, 48))
    @printf("    surface Poisson, L = 16, 32, 48:  %s\n", join((@sprintf("%.1e (%d)", x...) for x in errors), "  "))
    @test errors[end][1] < 1e-8
    solid = map(L -> solid_poisson_error(solid_from_mesh(e; L).solid, spheroid_level(c)), (16, 24, 32))
    @printf("    solid Poisson,   L = 16, 24, 32:   %s\n", join((@sprintf("%.1e (%d)", x...) for x in solid), "  "))
    @test solid[end][1] < 1e-10

    stl = write_stl(tempname() * ".stl", latlong_spheroid(c, 16)...)
    (; surface, report) = surface_from_mesh(stl; L = 48)
    err, _ = surface_poisson_error(surface, spheroid_level(c))
    @printf("    latitude-longitude STL, %d vertices: geometry %.1e, surface Poisson %.1e\n", report.vertices, report.geometry_error, err)
    @test report.geometry_error < 1e-6 && err < 2e-6
end

@testset "heat, $name" for (name, mesh, level, L, bounds) in (
        ("spheroid 1:1:3", ellipsoid(2; a = 1.0, b = 1.0, c = 3.0), spheroid_level(3.0), (24, 16), (2e-3, 1e-5)),
        ("spheroid 1:1:10", ellipsoid(2; a = 1.0, b = 1.0, c = 10.0), spheroid_level(10.0), (48, 24), (2e-3, 1e-5)),
        ("S-bend", s_bend(4), s_level(), (40, 24), (2e-3, 1e-3)))
    e = mesh_embedding(mesh; maxdegree = 32)
    S, B = surface_from_mesh(e; L = L[1]).surface, solid_from_mesh(e; L = L[2]).solid
    surface, solid = [surface_heat_error(S, level, dt) for dt in (0.1, 0.05)], [solid_heat_error(B, level, dt) for dt in (0.1, 0.05)]
    @printf("%s, heat to t = 1, dt = 0.1, 0.05: surface (order 2) %.1e %.1e, solid (order 4) %.1e %.1e\n", name, surface..., solid...)
    @test surface[1] / surface[2] > 3 && surface[2] < bounds[1]
    @test solid[2] < bounds[2]
end

is_star(V, F) = MM._star_center(V .- MM._solid_moments(V, F)[2], F) !== nothing

@testset "$name" for (name, mesh, level, star, bound) in (("bent bar 1:1:3", bent_bar(4, 3.0), bent_level(3.0), true, 1e-5),
        ("bent bar 1:1:6", bent_bar(4, 6.0), bent_level(6.0), true, 1e-3), ("S-bend 1:1:4", s_bend(4), s_level(), false, 1e-2))
    V, F = clean_mesh(mesh.vertices, mesh.triangles)
    @test is_star(V, F) == is_star(MM._whitened(V, F)[1], F) == star
    plain = mesh_embedding((V, F); optimise = false, maxdegree = 32)
    e = mesh_embedding((V, F); maxdegree = 32)
    show_report(name, e.report)
    found = true_geometry_error(e, level)
    @printf("    misfit without and with spectrum shortening: %.1e, %.1e; true geometry error %.1e\n", plain.report.misfit, e.report.misfit, found)
    @test e.report.misfit < plain.report.misfit / 20
    @test found < 4 * e.report.geometry_error
    surface = surface_poisson_error(surface_from_mesh(e; L = 48).surface, level)
    (; solid, report) = solid_from_mesh(e; L = 24)
    inside = solid_poisson_error(solid, level)
    @printf("    Poisson: surface L = 48 %.1e (%d), solid L = 24 %.1e (%d), Jacobian contrast %.1f\n", surface..., inside..., report.jacobian_contrast)
    @test surface[1] < bound && inside[1] < bound
end

# The accuracy that a mesh of given fineness allows, for shapes that no low degree fits
# exactly. Set CAD_SWEEP=true for finer meshes and for the older `sphere_map` beside it.
const SWEEP = get(ENV, "CAD_SWEEP", "false") == "true"
@testset "geometry ceiling, $name" for (name, radius, level) in (("rounded cube", quartic_radius, quartic_level()), ("waisted", cassini_radius, cassini_level()))
    errors = map(SWEEP ? (2, 3, 4, 5) : (2, 3, 4)) do n
        mesh = radial_mesh(n, radius)
        e = mesh_embedding(mesh)
        found = true_geometry_error(e, level)
        L = 48
        err, _ = surface_poisson_error(surface_from_mesh(e; L).surface, level)
        solid, _ = solid_poisson_error(solid_from_mesh(e; L = 24).solid, level)
        @printf("%-13s %6d vertices, degree %2d, geometry estimated %.1e true %.1e, Poisson: surface %.1e solid (L = 24) %.1e", name,
            length(mesh.vertices), e.report.degree, e.report.geometry_error, found, err, solid)
        if SWEEP && n > 2
            p = plan(SphereDomain(L; oversample = 2))
            old = sphere_map(p, mesh.vertices, mesh.triangles; bandlimit = 32)
            @printf(", surface by sphere_map %.1e", surface_poisson_error(ParametricSurface(p, old.X, old.Y, old.Z; conformal_tol = -1), level)[1])
        end
        println()
        @test found < 4 * e.report.geometry_error
        err
    end
    @test errors[3] < errors[2] / 5 < errors[1] / 25
end

@testset "sharp edges: cube and capped cylinder" begin
    # The bounds at degree 24 pin what one smooth map reaches, with a factor 2 to 3 to spare.
    for (name, mesh, exact, geometry, bound) in (("cube", cube(), CUBE_SOLID, 3e-3, 1.5e-4), ("cylinder", cylinder(96), CYLINDER_SOLID, 1.5e-3, 1.5e-3))
        errors = map((8, 24)) do maxdegree
            e = mesh_embedding(mesh; maxdegree)
            show_report("$name, fit <= $maxdegree", e.report)
            @test e.report.sharp_edges > 0 && any(contains("sharp"), e.report.warnings)
            @test any(contains("finite elements"), e.report.warnings) == (e.report.geometry_error > 5e-3)
            maxdegree == 24 && @test e.report.geometry_error < geometry
            solid = maximum(abs, dirichlet_eigenvalues(solid_from_mesh(e; L = 20).solid, 4) ./ exact .- 1)
            @printf("    eigenvalue error: solid %.1e", solid)
            if name == "cube"
                surface = abs(surface_eigenvalues(surface_from_mesh(e; L = 32).surface, 1)[1] / CUBE_SURFACE[1] - 1)
                @printf(", surface %.1e", surface)
                maxdegree == 24 && @test surface < 5e-3
            end
            println()
            solid
        end
        @test errors[2] < errors[1] && errors[2] < bound
    end
end

@testset "long limbs from sliver facets" begin
    # The conformal map crushes the arms; the progressive one must not fold on any mesh.
    m = spider()
    V, F = clean_mesh(m.vertices, m.triangles)
    @test mesh_genus(F) == 0 && MM._volume(V, F) > 0
    for (Q, G) in ((V, F), refine_mesh(V, F, 0.3), clean_mesh(shaft(48)...), clean_mesh(s_bend(3)...))
        S = MM._progressive_parameterisation(MM._whitened(Q, G)[1], G)
        @test MM._flips(S, G) == 0 && sum(abs2, S; dims = 1) ≈ ones(1, size(S, 2))
    end
    s = icosphere(3)
    V, F = clean_mesh(s.vertices, s.triangles)
    @test parameterisation_quality(V, F, MM._progressive_parameterisation(V, F)).area_contrast < 1.1
    e = mesh_embedding(m; maxdegree = 24)
    show_report("three arms", e.report)
    (; solid, report) = solid_from_mesh(e; L = 24)
    volume = MM._volume(clean_mesh(m.vertices, m.triangles)...)
    @printf("    volume off by %.1e; Jacobian contrast %.0f, stretch %.1f\n", solid_integrate(solid, one.(solid.jacobian)) / volume - 1, report.jacobian_contrast, report.solid_stretch)
    @test e.report.geometry_error < 0.1 && minimum(solid.jacobian) > 0
end

@testset "CAD-like parts" begin
    for (name, mesh, volume, geometry) in (("L-bracket", bracket(), 1.75, 2e-2), ("stepped shaft", shaft(32), nothing, 1.2e-2))
        moved = [Tuple([0 -1 0; 0 0 -1; 1 0 0] * collect(v) .+ [40, -7, 3]) for v in mesh.vertices]
        e = mesh_embedding(write_stl(tempname() * ".stl", moved, mesh.triangles); maxdegree = 24)
        show_report(name, e.report)
        @test e.report.geometry_error < geometry
        exact = something(volume, MM._volume(MM._triples(Float64, moved), MM._triples(Int, mesh.triangles)))
        (; solid, report) = solid_from_mesh(e; L = 20)
        found = solid_integrate(solid, one.(solid.jacobian))
        @printf("    volume %.4f, mesh %.4f; Jacobian contrast %.0f, stretch %.1f\n", found, exact, report.jacobian_contrast, report.solid_stretch)
        @test abs(found / exact - 1) < 3 * report.geometry_error < 0.3
        @test minimum(solid.jacobian) > 0
    end
end

@testset "device arrays and Float32" begin
    e = mesh_embedding(ellipsoid(2; a = 1.0, b = 1.0, c = 2.0))
    host, device = surface_from_mesh(e; L = 12).surface, surface_from_mesh(e; L = 12, ArrayType = JLArray).surface
    @test device.area_factor isa JLArray && Array(device.area_factor) ≈ host.area_factor
    host, device = solid_from_mesh(e; L = 12).solid, solid_from_mesh(e; L = 12, ArrayType = JLArray).solid
    @test device.jacobian isa JLArray && Array(device.jacobian) ≈ host.jacobian
    single = surface_from_mesh(e; L = 12, T = Float32).surface
    @test eltype(single.area_factor) == Float32
    @test surface_area(single) ≈ surface_area(surface_from_mesh(e; L = 12).surface) rtol = 1e-5
end

end
