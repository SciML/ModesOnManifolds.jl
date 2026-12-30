# Timing, error and JSON output shared by the method scripts.
using JSON3, LinearAlgebra, Printf
include(joinpath(@__DIR__, "problems.jl"))
BLAS.set_num_threads(1)

const REPS = 5
const BUDGET = 20.0   # seconds; a solve longer than this ends its sweep
const RESULTS = get(ENV, "WPD_RESULTS", joinpath(@__DIR__, "..", "results", "wpd"))

rms(e) = sqrt(sum(abs2, e) / length(e))

"""
`prepare()` does the one-off setup and returns `(run, exact)`: `run()` solves and
returns nodal values at T, `exact` holds the solution at those nodes.
"""
function measure(prepare; setup = nothing)
    run, exact, far... = prepare()          # far: optional mask of nodes away from jumps
    run()                                  # compile
    setup === nothing && (setup = @elapsed((run, exact) = prepare()))
    U = run()
    times = [@elapsed(run()) for _ in 1:REPS]
    e = U .- exact
    err, emax = all(isfinite, e) ? (rms(e), maximum(abs, e)) : (Inf, Inf)
    sorted = sort(times)
    jumps = isempty(far) ? (;) :
        (; error_far = all(isfinite, e) ? rms(e[first(far)]) : Inf, overshoot = maximum(abs, U) - 1)
    return (; jumps..., error_rms = err, error_max = emax, setup_s = setup, solve_min = sorted[1],
        solve_median = sorted[(REPS + 1) ÷ 2], solve_max = sorted[end], reps = REPS,
        threads = Threads.nthreads(), load = Sys.loadavg()[1])
end

const RECORDS = Any[]
const SKIPPED = String[]

# the package is moving: identify the source that was timed
const SOURCE = let dir = joinpath(@__DIR__, "..", "..", "lib", "ModesOnManifoldsCore", "src")
    string(hash(join(read(f, String) for f in readdir(dir; join = true) if isfile(f))); base = 16)
end

function save(file, versions)
    mkpath(RESULTS)
    open(joinpath(RESULTS, file * ".json"), "w") do io
        JSON3.pretty(io, (; records = RECORDS, skipped = SKIPPED, versions,
            julia = string(VERSION), machine = gethostname(), source_hash = SOURCE); allow_inf = true)
    end
end

"""
Refine the time setting (step count or tolerance) until the error stops moving,
which shows that the time error is below the space error. Returns the last
record, or `nothing` if the configuration failed.
"""
function sweep_time(make, settings; key, base, setup = nothing)
    previous = nothing
    for s in settings
        r = try
            measure(make(s); setup)
        catch e
            push!(SKIPPED, "$(base.method) $(base.problem) n=$(base.n) $key=$s: " *
                first(sprint(showerror, e), 200))
            println(last(SKIPPED))
            continue
        end
        floor = previous !== nothing && abs(r.error_rms - previous.error_rms) <= 0.05 * previous.error_rms
        record = merge(base, NamedTuple{(key,)}((s,)), r, (; at_floor = floor))
        push!(RECORDS, record)
        @printf("%-12s %-16s n %5d %s %-8g rms %9.2e max %9.2e setup %8.3f solve %9.3e..%9.3e load %4.1f\n",
            base.method, base.problem, base.n, key, s, r.error_rms, r.error_max, r.setup_s,
            r.solve_min, r.solve_max, r.load)
        flush(stdout)
        floor && r.error_rms < 0.1 && return record
        if r.solve_min > BUDGET / 2
            push!(SKIPPED, "$(base.method) $(base.problem) n=$(base.n): settings finer than $key=$s (solve over $(BUDGET/2) s)")
            return record
        end
        isfinite(r.error_rms) && (previous = r)
    end
    return previous === nothing ? nothing : RECORDS[end]
end
