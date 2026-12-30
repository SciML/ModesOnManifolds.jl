# The sphere comparison of bench/compare_sphere.jl, drawn like the other figures.
# Its error is relative, at common sample points, so it is not merged with
# wpd_allencahn_sphere (RMS at each method's own nodes).
#   julia --project=bench/wpd/plot bench/wpd/plot/sphere_reference.jl
using CairoMakie, JSON3

const ROOT = joinpath(@__DIR__, "..", "..", "..")
rows = JSON3.read(read(joinpath(ROOT, "bench", "results", "compare_sphere_allen_cahn_mms.json"), String);
    allow_inf = true).records
rows = [r for r in rows if isfinite(r.error)]
methods = sort(unique(r.method for r in rows))

function front(rs, time)
    best = Inf
    out = eltype(rs)[]
    for r in sort(rs; by = time)
        r.error < best && (push!(out, r); best = r.error)
    end
    return out
end

fig = Figure(size = (1300, 600))
log = (; xscale = log10, yscale = log10, xlabel = "relative error at common points")
a = Axis(fig[1, 1]; log..., ylabel = "solve time (s)", title = "Solve")
b = Axis(fig[1, 2]; log..., ylabel = "setup + solve (s)", title = "Including setup")
for (method, color, marker) in zip(methods, Makie.wong_colors(), (:circle, :rect, :utriangle, :diamond))
    ms = [r for r in rows if r.method == method]
    for (axis, time) in ((a, r -> r.solve_seconds), (b, r -> r.setup_seconds + r.solve_seconds))
        f = front(ms, time)
        scatterlines!(axis, [r.error for r in f], time.(f); color, marker, label = method)
    end
end
Legend(fig[2, 1:2], a; orientation = :horizontal)
loads = extrema(r.load for r in rows)
Label(fig[0, 1:2], "Allen-Cahn on the sphere, bench/compare_sphere.jl on $(first(rows).machine), load $(round(loads[1])) to $(round(loads[2]))";
    fontsize = 18)
save(joinpath(ROOT, "docs", "figures", "wpd_sphere_reference.png"), fig)
for target in (3e-1, 1e-1, 3e-2, 1e-2, 1e-3, 1e-5, 1e-7)
    hits = [r for r in rows if r.error <= target]
    best = [argmin(r -> r.solve_seconds, filter(r -> r.method == m, hits)) for m in methods if any(r -> r.method == m, hits)]
    println("error ≤ $target: ", join(("$(r.method) $(round(1e3r.solve_seconds; sigdigits = 3)) ms (total $(round(1e3(r.setup_seconds + r.solve_seconds); sigdigits = 3)))" for r in sort(best; by = r -> r.solve_seconds)), " | "))
end
