# Work-precision figures from bench/results/wpd/*.json.
#   julia --project=bench/wpd/plot bench/wpd/plot/plot.jl
using CairoMakie, JSON3

const ROOT = joinpath(@__DIR__, "..", "..", "..")
const RESULTS = joinpath(ROOT, "bench", "results", "wpd")

read_records(dir) = isdir(dir) ? reduce(vcat, [collect(JSON3.read(read(f, String); allow_inf = true).records)
    for f in readdir(dir; join = true) if endswith(f, ".json")]; init = Any[]) : Any[]

key(r) = (r.method, r.problem, r.n, get(r, :tol, get(r, :nsteps, 0)))

# Pool the passes: fastest minimum and slowest maximum of each setting, so that the
# bars include run-to-run variation and not only back-to-back repeats.
function pooled()
    first_pass, second_pass = read_records(RESULTS), read_records(joinpath(RESULTS, "pass2"))
    other = Dict(key(r) => r for r in second_pass)
    ratios = Float64[]
    out = map(first_pass) do r
        merged = Dict{Symbol, Any}(pairs(r))
        if haskey(other, key(r))
            s = other[key(r)]
            push!(ratios, max(r.solve_min, s.solve_min) / min(r.solve_min, s.solve_min))
            merged[:solve_min] = min(r.solve_min, s.solve_min)
            merged[:solve_max] = max(r.solve_max, s.solve_max)
            merged[:setup_s] = min(r.setup_s, s.setup_s)
            merged[:load] = max(r.load, s.load)
        end
        NamedTuple(merged)
    end
    if !isempty(ratios)
        sort!(ratios)
        at(q) = round(ratios[ceil(Int, q * length(ratios))]; digits = 2)
        println("run-to-run ratio of solve_min over $(length(ratios)) settings: median $(at(0.5)), 90% $(at(0.9)), worst $(at(1.0))")
    end
    return out
end

records = pooled()
usable(r) = isfinite(r.error_rms) && r.error_rms < 10

# Cheapest point for each accuracy: keep a point only if nothing faster is as accurate.
function front(rs, time)
    best = Inf
    out = eltype(rs)[]
    for r in sort(rs; by = time)
        r.error_rms < best && (push!(out, r); best = r.error_rms)
    end
    return out
end

solve_time(r) = r.solve_min
setup_time(r) = r.setup_s + get(r, :assembly_s, 0.0)
total_time(r) = setup_time(r) + r.solve_min

for problem in unique(r.problem for r in records)
    rs = [r for r in records if r.problem == problem && usable(r)]
    methods = sort(unique(r.method for r in rs))
    fig = Figure(size = (1300, 1000))
    log = (; xscale = log10, yscale = log10)
    a = Axis(fig[1, 1]; log..., xlabel = "RMS error at own nodes", ylabel = "solve time (s)",
        title = "Cheapest solve for each error (bars: fastest to slowest repeat of both passes)")
    b = Axis(fig[1, 2]; log..., xlabel = "RMS error at own nodes", ylabel = "setup + solve (s)",
        title = "Including setup")
    # sphere: mesh levels and degrees do not compare, unknowns do
    resolution(r) = problem == "allencahn_sphere" ? r.unknowns : r.n
    c = Axis(fig[2, 1]; log..., xlabel = problem == "allencahn_sphere" ? "unknowns" : "nodes per direction", ylabel = "RMS error",
        title = "Space sweep (x: error still changing at the finest time setting)")
    d = Axis(fig[2, 2]; log..., xlabel = "solve time (s)", ylabel = "RMS error",
        title = "Time sweep at the finest grid")
    colors = Makie.wong_colors()
    for (i, method) in enumerate(methods)
        # ours in black and grey, so that it cannot share a colour with another method
        color = method == "ours" ? :black : method == "ours-dealiased" ? :gray55 : method == "ours-krogstad" ? :red : method == "fd-weno5-ref" ? :magenta : method == "fd-upwind1-ref" ? :saddlebrown : colors[mod1(i, length(colors))]
        marker = (:circle, :rect, :utriangle, :diamond, :dtriangle, :cross, :xcross, :star5)[mod1(i, 8)]
        ms = [r for r in rs if r.method == method]
        for (axis, time) in ((a, solve_time), (b, total_time))
            f = front(ms, time)
            x, y = [r.error_rms for r in f], [time(r) for r in f]
            scatterlines!(axis, x, y; color, marker, label = method)
            rangebars!(axis, x, y, [time(r) + r.solve_max - r.solve_min for r in f]; color, whiskerwidth = 6)
        end
        sizes = sort(unique(r.n for r in ms))
        # records of one size are in order of refinement of the time setting
        space = [last([r for r in ms if r.n == n]) for n in sizes]
        scatterlines!(c, resolution.(space), [r.error_rms for r in space]; color, marker, label = method)
        # crossed out: the time setting was still limiting the error
        open_points = [(resolution(r), r.error_rms) for r in space if !get(r, :at_floor, true)]
        problem in ("square_advection",) || isempty(open_points) ||
            scatter!(c, first.(open_points), last.(open_points); color = :black, marker = :xcross, markersize = 7)
        fine = [r for r in ms if r.n == last(sizes)]
        scatterlines!(d, [r.solve_min for r in fine], [r.error_rms for r in fine]; color, marker, label = method)
    end
    Legend(fig[3, 1:2], a; orientation = :horizontal, nbanks = length(methods) > 12 ? 4 : 2)
    loads = extrema(r.load for r in rs)
    Label(fig[0, 1:2], "$problem (ours = package default, no dealiasing; 4 Julia threads, 1 BLAS thread; load $(round(loads[1]; digits = 1)) to $(round(loads[2]; digits = 1)))";
        fontsize = 18)
    mkpath(joinpath(ROOT, "docs", "figures"))
    save(joinpath(ROOT, "docs", "figures", "wpd_$problem.png"), fig)
    println("wrote wpd_$problem.png with ", join(methods, ", "))
    # cheapest method for each error target
    for target in (3e-1, 1e-1, 3e-2, 1e-2, 1e-3, 1e-5, 1e-7, 1e-9)
        hits = [(r.solve_min, r.method, r.n, r.error_rms, total_time(r)) for r in rs if r.error_rms <= target]
        isempty(hits) && continue
        best = [minimum(h for h in hits if h[2] == m) for m in methods if any(h -> h[2] == m, hits)]
        println("  error ≤ $target: ", join(("$(h[2]) $(round(h[1] * 1e3; sigdigits = 3)) ms (n=$(h[3]))" for h in sort(best)), " | "))
    end
    # jumps: error away from them, and overshoot of the exact range
    if any(r -> haskey(r, :error_far), rs)
        for target in (1e-1, 1e-2, 1e-3, 1e-4)
            hits = [(r.solve_min, r.method, r.n, r.overshoot) for r in rs if get(r, :error_far, Inf) <= target]
            isempty(hits) && continue
            best = [minimum(h for h in hits if h[2] == m) for m in methods if any(h -> h[2] == m, hits)]
            println("  away from jumps ≤ $target: ", join(("$(h[2]) $(round(h[1] * 1e3; sigdigits = 3)) ms (n=$(h[3]), overshoot $(round(h[4]; digits = 2)))" for h in sort(best)), " | "))
        end
    end
end
