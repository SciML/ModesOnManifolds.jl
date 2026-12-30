# Limits and timings of `spherical_parameterisation` and `sphere_map`. Prints only; the tests
# assert that no triangle flips up to jitter 0.4.
#   julia --project=bench -t 4 bench/meshmap.jl

using ModesOnManifoldsCore, LinearAlgebra, Printf

include(joinpath(@__DIR__, "meshes.jl"))

# "Folded" means a triangle faces the origin.
function limits()
    mesh = bumpy_blob(4)
    println("jitter  seeds  folded inputs  flipped maps  flipped although input did not fold")
    for amount in (0.3, 0.4, 0.45, 0.5, 0.6)
        folded, flipped, unexplained = 0, 0, 0
        for seed in 1:10
            V = jitter(mesh, amount, seed)
            input = parameterisation_quality(V, mesh.triangles, radial_parameterisation(V, mesh.triangles; center = (0, 0, 0))).flipped
            output = parameterisation_quality(V, mesh.triangles, spherical_parameterisation(V, mesh.triangles)).flipped
            folded += input > 0
            flipped += output > 0
            if input == 0 && output > 0
                unexplained += 1
                angles = [a for t in mesh.triangles for a in ModesOnManifoldsCore._angles(Tuple(V[i] for i in t))]
                @printf("  seed %d flips %d triangles, mesh angles %.1f..%.1f deg\n", seed, output, rad2deg.(extrema(angles))...)
            end
        end
        @printf("%-6.2f  1:10   %-13d  %-12d  %d\n", amount, folded, flipped, unexplained)
    end
    for c in (6.0, 10.0), n in (4, 5)
        s = ellipsoid(n; a = 1.0, b = 1.0, c)
        try
            q = parameterisation_quality(s.vertices, s.triangles, spherical_parameterisation(s.vertices, s.triangles))
            @printf("spheroid 1:1:%.0f level %d: angle %.3f/%.3f deg, contrast %.2e, flipped %d, bijective %s\n",
                c, n, q.angle_mean, q.angle_max, q.area_contrast, q.flipped, q.bijective)
        catch err
            println("spheroid 1:1:$c level $n failed: ", sprint(showerror, err))
        end
    end
end

function timings()
    println("\n", Sys.cpu_info()[1].model, ", ", Threads.nthreads(), " Julia threads; best of 3")
    println("triangles  grid         nodes    parameterise (s)  quality+locate+interpolate (s)  band-limit (s)")
    best(f) = minimum(@elapsed(f()) for _ in 1:3)
    for L in (255, 511)
        p = plan(SphereDomain(L))
        for n in (5, 6)
            mesh = bumpy_blob(n)
            V, F = mesh.vertices, mesh.triangles
            S = spherical_parameterisation(V, F)
            sphere_map(p, V, F; points = S)
            sphere_map(p, V, F; points = S, bandlimit = L ÷ 2)     # compile before timing
            tparam = best(() -> spherical_parameterisation(V, F))
            tsample = best(() -> sphere_map(p, V, F; points = S))
            tfull = best(() -> sphere_map(p, V, F; points = S, bandlimit = L ÷ 2))
            @printf("%-9d  %-11s  %-7d  %-16.3f  %-30.3f  %.3f\n", length(F), string(gridsize(p)), prod(gridsize(p)),
                tparam, tsample, max(tfull - tsample, 0))
        end
    end
end

limits()
timings()
