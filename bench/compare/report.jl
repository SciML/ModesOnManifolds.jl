# Merge the per-problem results, print time-to-accuracy tables and draw figures.
#   julia --project=bench -t 8 bench/compare/report.jl

using CairoMakie, JSON3, Printf

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const PROBLEMS = ["poisson", "heat", "wave", "allen_cahn", "gray_scott", "allen_cahn_mms", "gray_scott_mms"]
const SERIES = "closed form (harmonic); Legendre series to degree 250, reproduces the bump to 1e-13 (bump)"
const EXACT = Dict("poisson" => SERIES, "heat" => SERIES, "wave" => SERIES,
    "allen_cahn_mms" => "manufactured closed form (moving tanh front, forcing added)",
    "gray_scott_mms" => "manufactured closed form (circling spot, forcing added)")
const METHODS = [("spectral-serial", "#257de0", :circle), ("spectral-mt", "#6a4ce2", :diamond),
    ("ferrite-P1", "#00b894", :utriangle), ("ferrite-P2", "#f47230", :rect), ("spectral-4t", "#f2a600", :star5)]
const TARGETS = [1e-3, 1e-5, 1e-7, 1e-9]

parts = [JSON3.read(read(joinpath(ROOT, "bench", "results", "compare_sphere_$p.json"), String); allow_inf = true)
         for p in PROBLEMS if isfile(joinpath(ROOT, "bench", "results", "compare_sphere_$p.json"))]
records = [r for part in parts for r in part.records]
# re-timed headline configurations replace the timings of the full run
config(r) = (r.problem, r.case, r.method, r.resolution, r.nsteps, r.scheme, r.tol)
for p in PROBLEMS
    file = joinpath(ROOT, "bench", "results", "compare_sphere_$(p)_quick.json")
    isfile(file) || continue
    quick = Dict(config(r) => r for r in JSON3.read(read(file, String); allow_inf = true).records)
    global records = [get(quick, config(r), r) for r in records]
    println("$p: $(length(quick)) configurations re-timed by the quick run")
end
for p in PROBLEMS
    file = joinpath(ROOT, "bench", "results", "compare_sphere_$(p)_quick4.json")
    isfile(file) || continue
    append!(records, [merge(Dict(pairs(r)), Dict(:method => "spectral-4t")) |> NamedTuple
                      for r in JSON3.read(read(file, String); allow_inf = true).records])
end
println("Ferrite ", unique(get(part, :ferrite_version, "not recorded") for part in parts))
references = Dict(String(part.records[1].problem) => part.references[Symbol(part.records[1].case)]
                  for part in parts if !isempty(part.references))
open(joinpath(ROOT, "bench", "results", "compare_sphere.json"), "w") do io
    JSON3.pretty(io, (; records, references, skipped = [s for part in parts for s in part.skipped]); allow_inf = true)
end

# a numerical reference cannot certify errors within 10x of its own
floor_of(problem) = haskey(references, problem) ? 10 * references[problem].error_estimate : 0.0
cases = unique((String(r.problem), String(r.case)) for r in records)
select(problem, case, method) = [r for r in records if r.problem == problem && r.case == case && r.method == method]
# `by = cold` counts plan construction, or assembly and factorisation, as well
solve_time(r) = r.solve_seconds
cold_time(r) = r.setup_seconds + r.solve_seconds
function best(rows, target; by = solve_time)
    hits = [r for r in rows if r.error <= target]
    return isempty(hits) ? nothing : argmin(by, hits)
end

ms(t) = t < 1e-3 ? @sprintf("%.3g µs", 1e6t) : t < 1 ? @sprintf("%.3g ms", 1e3t) : @sprintf("%.3g s", t)

for (by, title) in ((solve_time, "solve time only"), (cold_time, "setup + solve"))
    println("\n### Time to accuracy, ", title, "\n")
    println("| problem / case | target | ", join(first.(METHODS), " | "), " |")
    println("|---|---|", "---|"^length(METHODS))
    for (problem, case) in cases, target in TARGETS
        cells = map(METHODS) do (method, _, _)
            target < floor_of(problem) && return "unverifiable"
            rows = select(problem, case, method)
            r = best(rows, target; by)
            r === nothing && return @sprintf("- (best %.1e)", minimum(x -> x.error, rows))
            scheme = r.scheme in ("direct", "etdrk4") ? "" : " " * r.scheme
            steps = r.nsteps > 0 ? " n$(r.nsteps)" : ""
            top = by === solve_time ? get(r, :solve_max, nothing) :
                haskey(r, :setup_max) ? r.setup_max + r.solve_max : nothing
            range = top === nothing ? " (no spread)" : "–$(ms(top))"
            "$(ms(by(r)))$range ($(startswith(method, "ferrite") ? "nsub" : "L")$(r.resolution)$steps$scheme, $(r.threads)t, load $(round(Int, r.load)))"
        end
        println("| $problem $case | $(@sprintf("%.0e", target)) | ", join(cells, " | "), " |")
    end
end

println("\n### Error against unknowns at the best time step\n")
for (problem, case) in cases, (method, _, _) in METHODS
    rows = select(problem, case, method)
    n = sort!(unique(r.unknowns for r in rows))
    e = [minimum(r.error for r in rows if r.unknowns == k) for k in n]
    println(rpad("$problem $case $method", 36), join((@sprintf("%d: %.2e", k, v) for (k, v) in zip(n, e)), ", "))
end
println("\n### References\n")
for problem in unique(first.(cases))
    if haskey(references, problem)
        r = references[problem]
        println(problem, ": numerical, ", r.solver, " L = ", r.L, ", ", r.nsteps, " steps; its own error estimate ",
            r.error_estimate, " (difference from L = ", r.compared_with.L, ", ", r.compared_with.nsteps, " steps)")
    else
        println(problem, ": ", EXACT[problem])
    end
end
println("load range of records: ", extrema(r.load for r in records))

# lower-left envelope: the configurations no other one beats in both time and error
function front(rows)
    keep = eltype(rows)[]
    for r in sort(rows; by = r -> (r.solve_seconds, r.error))
        (isempty(keep) || r.error < 0.9keep[end].error) && push!(keep, r)
    end
    return keep
end

function panel!(position, problem, case)
    ax = Axis(position; title = "$problem, $case", xlabel = "solve time [s]", ylabel = "relative L² error",
        xscale = log10, yscale = log10, xgridcolor = (:black, 0.08), ygridcolor = (:black, 0.08))
    for (method, color, marker) in METHODS
        rows = [r for r in select(problem, case, method) if 0 < r.error < 10]
        isempty(rows) && continue
        scatter!(ax, [r.solve_seconds for r in rows], [r.error for r in rows]; color = (color, 0.2), markersize = 6)
        f = front(rows)
        scatterlines!(ax, [r.solve_seconds for r in f], [r.error for r in f]; color, marker, markersize = 9,
            linewidth = 2, label = method)
    end
    floor_of(problem) > 0 && hlines!(ax, floor_of(problem); color = :gray50, linestyle = :dash, linewidth = 1)
    return ax
end

mkpath(joinpath(ROOT, "docs", "figures"))
for problem in unique(first.(cases))
    own = [c for (p, c) in cases if p == problem]
    fig = Figure(size = (480 * length(own) + 40, 440))
    axes = [panel!(fig[1, i], problem, c) for (i, c) in enumerate(own)]
    Legend(fig[2, 1:length(own)], axes[1]; orientation = :horizontal, framevisible = false)
    save(joinpath(ROOT, "docs", "figures", "compare_sphere_$problem.png"), fig; px_per_unit = 1)
end

# summary: solve time needed for each target, one row per problem and case
targets = TARGETS[1:3]
fig = Figure(size = (1200, 540))
labels = ["$p, $c" for (p, c) in cases]
local ax
for (i, target) in enumerate(targets)
    global ax = Axis(fig[1, i]; title = "solve time to error ≤ $(@sprintf("%.0e", target))", xscale = log10,
        xlabel = "seconds", yticks = (1:length(cases), labels), yreversed = true,
        xgridcolor = (:black, 0.08), ygridcolor = (:black, 0.15), yticklabelsvisible = i == 1)
    for (method, color, marker) in METHODS
        hits = [(best(select(p, c, method), target), k) for (k, (p, c)) in enumerate(cases) if target >= floor_of(p)]
        hits = [(r.solve_seconds, k) for (r, k) in hits if r !== nothing]
        isempty(hits) || scatter!(ax, first.(hits), last.(hits); color, marker, markersize = 13, label = method)
    end
    xlims!(ax, 3e-6, 3e2)
    ylims!(ax, length(cases) + 0.5, 0.5)
end
Legend(fig[2, 1:length(targets)], [MarkerElement(; color, marker, markersize = 13) for (_, color, marker) in METHODS],
    first.(METHODS); orientation = :horizontal, framevisible = false)
Label(fig[3, 1:length(targets)], "A missing marker means the method did not reach the target (or the numerical reference cannot resolve it).";
    fontsize = 12, color = :gray40)
save(joinpath(ROOT, "docs", "figures", "compare_sphere_summary.png"), fig; px_per_unit = 1)

foreach(f -> startswith(f, "compare_sphere") && println(f, "  ", filesize(joinpath(ROOT, "docs", "figures", f)) ÷ 1024, " KiB"),
    readdir(joinpath(ROOT, "docs", "figures")))
