# Accuracy of the CAD pipeline on generated shapes, for the tables of docs/CAD_PIPELINE.md.
# Run: julia --project=bench -t 4 bench/cad/accuracy.jl [elongation] [refinement] [degree] [limbs]
# (all four parts without arguments; the degree sweep takes about 20 minutes).

include("shapes.jl")

selected(part) = isempty(ARGS) || part in ARGS
spheroid(level, c) = ellipsoid(level; a = 1.0, b = 1.0, c)

# Surface Poisson with the older `sphere_map` in place of the fit, or why there is none.
function by_sphere_map(mesh, level, L)
    p = plan(SphereDomain(L; oversample = 2))
    try
        m = sphere_map(p, mesh.vertices, mesh.triangles; bandlimit = 32)
        S = ParametricSurface(p, m.X, m.Y, m.Z; conformal_tol = -1)
        return @sprintf("%.1e, contrast %.0f", surface_poisson_error(S, level)[1], m.quality.area_contrast)
    catch err
        err isa Union{ArgumentError, ErrorException} || rethrow()
        return "folds"
    end
end

if selected("elongation")
    println("Surface Poisson at L = 64, relative L² error: sphere_map, then the fit")
    shapes = [("spheroid 1:1:$c", n -> spheroid(n, c), spheroid_level(c)) for c in (1.5, 3.0, 6.0, 10.0)]
    bars = [("bent bar 1:1:$c", n -> bent_bar(n, c), bent_level(c)) for c in (3.0, 6.0)]
    for (name, mesh, level) in [shapes; bars], n in (3, 4, 5)
        time = @elapsed (; surface, report) = surface_from_mesh(mesh(n); L = 64)
        err, iterations = surface_poisson_error(surface, level)
        @printf("%-18s level %d  %-24s  %.1e (%d), contrast %.1f, geometry %.1e, %.1f s\n", name, n,
            by_sphere_map(mesh(n), level, 64), err, iterations, report.area_contrast, report.geometry_error, time)
    end
end

if selected("refinement")
    println("\nConvergence in the mesh width h, tol = 1e-12: true geometry error, surface Poisson at L = 64, order in h")
    for (name, radius, level) in (("rounded cube", quartic_radius, quartic_level()), ("waisted", cassini_radius, cassini_level()))
        previous = (NaN, NaN)
        for n in 1:5
            mesh = radial_mesh(n, radius)
            e = try
                mesh_embedding(mesh; tol = 1e-12)
            catch err
                println(name, " level ", n, ": ", sprint(showerror, err))
                continue
            end
            errors = (true_geometry_error(e, level), surface_poisson_error(surface_from_mesh(e; L = 64).surface, level)[1])
            @printf("%-13s %6d vertices, degree %2d, refined %-5s  geometry %.1e (order %.1f)  Poisson %.1e (order %.1f)\n", name,
                length(mesh.vertices), e.report.degree, e.report.refined, errors[1], log2(previous[1] / errors[1]), errors[2], log2(previous[2] / errors[2]))
            previous = errors
        end
    end
end

if selected("degree")
    println("\nSharp edges: largest relative error of 4 solid (L = 24) and 8 surface (L = 48) eigenvalues")
    for (name, mesh, solid, surface) in (("cube", cube(), CUBE_SOLID, CUBE_SURFACE), ("cylinder", cylinder(256), CYLINDER_SOLID, cylinder_surface(8)))
        for maxdegree in (6, 8, 12, 16, 24, 32, 48)
            time = @elapsed e = mesh_embedding(mesh; maxdegree)
            r = solid_from_mesh(e; L = 24)
            errors = (maximum(abs, dirichlet_eigenvalues(r.solid, 4) ./ solid .- 1),
                maximum(abs, surface_eigenvalues(surface_from_mesh(e; L = 48).surface, 8) ./ surface .- 1))
            @printf("%-9s maxdegree %2d, geometry %.1e: solid %.1e, surface %.1e, solid stretch %.0f, %.0f s\n",
                name, maxdegree, e.report.geometry_error, errors..., r.report.solid_stretch, time)
        end
    end
end

if selected("limbs")
    println("\nLimbs, strong bends and plates, maxdegree = 32: estimated geometry error only")
    arms(directions, height, width) = radial_mesh(5, d -> 0.5 + height * sum(q -> exp((dot(d, q) - 1) / width^2), directions))
    three = [(cos(t), sin(t), 0.0) for t in (0, 2π / 3, 4π / 3)]
    six = [s .* Tuple(float.(1:3 .== k)) for k in 1:3 for s in (1, -1)]
    s_bar(shift, c) = bar(4, z -> 2.5shift * ((z / c)^3 - 0.6z / c), c)
    tee = extrude([(0.0, 0.0), (1.0, 0.0), (1.0, 3.0), (2.0, 3.0), (2.0, 4.0), (-1.0, 4.0), (-1.0, 3.0), (0.0, 3.0)],
        [(1, 2, 3), (1, 3, 8), (3, 4, 5), (3, 5, 8), (8, 5, 6), (8, 6, 7)], 1.0)
    for (name, mesh) in (("six limbs", arms(six, 1.5, 0.3)), ("three thin limbs", arms(three, 2.0, 0.25)), ("S-bar 4, offset 2", s_bar(2.0, 4.0)),
            ("S-bar 6, offset 2", s_bar(2.0, 6.0)), ("plate, 1/10", cylinder(48; half = 0.1)), ("plate, 1/40", cylinder(48; half = 0.025)), ("T-bar", tee))
        e = mesh_embedding(mesh; maxdegree = 32)
        show_report(name, e.report)
        try
            r = solid_from_mesh(e; L = 24).report
            @printf("    solid: Jacobian contrast %.0f, stretch %.0f\n", r.jacobian_contrast, r.solid_stretch)
        catch err
            err isa ArgumentError || rethrow()
            println("    solid: refused")
        end
    end
end
