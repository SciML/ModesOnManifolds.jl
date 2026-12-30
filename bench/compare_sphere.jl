# ModesOnManifolds against Ferrite on the unit sphere: error against wall time.
#   julia --project=bench -t 8 bench/compare_sphere.jl <problem>... [smoke|quick]
# problem: poisson heat wave allen_cahn gray_scott, or all. Writes
# bench/results/compare_sphere_<problem>.json; compare/report.jl merges and plots.
# `quick` re-times only the configurations that are the best for some error
# target in an existing full run (errors are copied, no reference is recomputed)
# and writes ..._quick.json, which the report uses in place of the full timings.
# `quick` under `-t 4` re-times only the threaded spectral rows, into ..._quick4.json.

using LinearAlgebra, SparseArrays, Printf, JSON3
import ModesOnManifolds as HL
using FFTW: FFTW # loads the Array FFT backend
include(joinpath(@__DIR__, "meshes.jl"))
include(joinpath(@__DIR__, "ferrite", "problems.jl"))
import .FerriteRef as FR
include(joinpath(@__DIR__, "compare", "cases.jl"))
include(joinpath(@__DIR__, "compare", "methods.jl"))
BLAS.set_num_threads(1)

const ALL = ["poisson", "heat", "wave", "allen_cahn", "gray_scott", "allen_cahn_mms", "gray_scott_mms"]
const PROBLEMS = "all" in ARGS ? ALL : filter(in(ALL), ARGS)
const SMOKE = "smoke" in ARGS
const QUICK = "quick" in ARGS
const FOUR = QUICK && Threads.nthreads() == 4
const REPS = SMOKE ? 1 : 3
const TARGETS = [1e-3, 1e-5, 1e-7, 1e-9]
const BUDGET = 30.0 # seconds per solve; finer time steps are skipped beyond it
result_file(problem, suffix) = joinpath(@__DIR__, "results", "compare_sphere_$problem$suffix.json")

const PROBLEM = Ref("")
records = []
skipped = String[]
full = Dict{Any, Any}() # quick mode: key => record of the full run
selected = Set{Any}()

key(case, method, resolution, nsteps, scheme, tol) = (String(case), method, resolution, nsteps, scheme, tol)
key(r) = key(r.case, String(r.method), r.resolution, r.nsteps, String(r.scheme), r.tol)

function load_selection(problem)
    empty!(full)
    empty!(selected)
    rows = JSON3.read(read(result_file(problem, ""), String); allow_inf = true).records
    foreach(r -> full[key(r)] = r, rows)
    for case in unique(r.case for r in rows), method in unique(r.method for r in rows), target in TARGETS
        hits = [r for r in rows if r.case == case && r.method == method && r.error <= target]
        isempty(hits) && continue
        push!(selected, key(argmin(r -> r.solve_seconds, hits)), key(argmin(r -> r.setup_seconds + r.solve_seconds, hits)))
    end
    FOUR && filter!(k -> k[2] == "spectral-mt", selected)
end

function save(extra)
    out = result_file(PROBLEM[], SMOKE ? "_smoke" : FOUR ? "_quick4" : QUICK ? "_quick" : "")
    mkpath(dirname(out))
    open(out, "w") do io
        JSON3.pretty(io, (; records, skipped, ferrite_version = string(pkgversion(FR.Ferrite)), extra...); allow_inf = true)
    end
end

# minima and maxima of REPS after a warm-up, for setup and solve separately
function measure(m)
    m.prepare()
    run = nothing
    setups = [@elapsed(run = m.prepare()) for _ in 1:REPS]
    U = run()
    solves = [@elapsed(run()) for _ in 1:REPS]
    return U, extrema(setups) .+ m.base_setup, extrema(solves)
end

function record!(case, method, make, reference; resolution, nsteps = 0, scheme = "", tol = 0.0, threads = 1)
    k = key(case.case, method, resolution, nsteps, scheme, tol)
    # configurations the full run never reached end the sweep
    QUICK && !(k in selected) && return get(full, k, (error = 0.0, solve_seconds = Inf))
    m = make()
    U, (setup, setup_max), (solve, solve_max) = measure(m)
    error = QUICK ? full[k].error : relative_error(m.sample(U), reference)
    isfinite(error) || (error = Inf)
    r = (; problem = PROBLEM[], case = case.case, method, resolution, unknowns = m.unknowns,
        dt = nsteps == 0 ? 0.0 : case.T / nsteps, nsteps, scheme, tol, error,
        setup_seconds = setup, setup_max, solve_seconds = solve, solve_max, reps = REPS, threads,
        machine = gethostname(), load = Sys.loadavg()[1])
    push!(records, r)
    @printf("%-10s %-8s %-16s %-7s res %4d n %8d steps %5d error %9.2e setup %8.4f solve %9.5f load %4.1f\n",
        PROBLEM[], case.case, method, scheme, resolution, m.unknowns, nsteps, error, setup, solve, r.load)
    flush(stdout)
    return r
end

# Refine the time step until the error stops changing (space and time errors can
# cancel, so a single rise is not saturation) or a solve exceeds the budget.
function sweep_steps(run, steps, label)
    previous = Inf
    for n in steps
        r = run(n)
        (abs(r.error - previous) < 0.05previous && r.error < 1e-1 || r.error < 1e-11) && break
        if 2r.solve_seconds > BUDGET && n != last(steps)
            push!(skipped, "$label: steps beyond $n (solve would exceed $BUDGET s)")
            break
        end
        previous = r.error
    end
end

const LEVELS = SMOKE ? [16, 32] : [16, 32, 64, 96, 128, 192, 256]
fem_levels(order, linear) = SMOKE ? [2, 3] : order == 1 ? (2:(linear ? 8 : 7)) : (2:(linear ? 7 : 6))

function steps_for(case, scheme)
    SMOKE && return case.kind === :reaction ? [25, 50] : [10, 20]
    if case.kind === :reaction
        # ETDRK4 stops two doublings earlier, so the reference has at most half its dt
        base, last = case.case == "spot" ? (50, 6) : (20, 5)
        return base .* 2 .^ (0:(scheme === :etdrk4 ? last - 2 : last))
    end
    scheme === :pade4 && return 2 .^ (1:8)
    return 10 .* 2 .^ (0:9)
end

schemes(kind) = kind === :heat ? [:cn, :pade4] : kind === :wave ? [:newmark, :pade4] :
    kind === :reaction ? [:sbdf2, :sbdf4] : [:direct]

# Reference for the nonlinear problems: spectral, finer than every swept run, with
# its own error estimated from a coarser, independent one.
function numerical_reference(case)
    nref, Lref = case.case == "spot" ? (3200, 256) : (1280, 256)
    SMOKE && ((nref, Lref) = (100, 48))
    solve_at(L, n) = (m = spectral(case, L; nsteps = n, threaded = true); run = m.prepare(); m.sample(run()))
    fine = solve_at(Lref, nref)
    coarse = solve_at(3Lref ÷ 4, nref ÷ 2)
    own = relative_error(coarse, fine)
    info = (; solver = "ModesOnManifolds ETDRK4", L = Lref, nsteps = nref, error_estimate = own,
        compared_with = (; L = 3Lref ÷ 4, nsteps = nref ÷ 2))
    println("reference: ", info)
    flush(stdout)
    return fine, info
end

function main(problem)
    PROBLEM[] = problem
    empty!(records)
    empty!(skipped)
    QUICK && load_selection(problem)
    println("Ferrite ", pkgversion(FR.Ferrite))
    println(problem, ": threads ", Threads.nthreads(), ", BLAS ", BLAS.get_num_threads(), ", load ", Sys.loadavg(), ", ", gethostname())
    all_cases = cases(problem)
    linear = all_cases[1].kind !== :reaction
    references = Dict{String, Any}()
    reference = Dict(map(all_cases) do case
        (QUICK || case.exact !== nothing) && return case.case => case.exact
        values, info = numerical_reference(case)
        references[case.case] = info
        case.case => values
    end)

    for case in all_cases, (method, threaded) in (("spectral-serial", false), ("spectral-mt", true))
        for L in (linear && !SMOKE ? [LEVELS; 384] : LEVELS)
            case.kind === :reaction && L > 128 && continue
            run(n) = record!(case, method, () -> spectral(case, L; nsteps = n, threaded), reference[case.case];
                resolution = L, nsteps = case.kind === :poisson ? 0 : n, scheme = case.kind === :poisson ? "direct" : "etdrk4",
                threads = threaded ? Threads.nthreads() : 1)
            # heat and wave are linear: one step of any size is exact
            case.kind === :reaction ? sweep_steps(run, steps_for(case, :etdrk4), "$method L=$L") : run(1)
        end
        save((; references))
    end

    sphere_points = POINTS
    for order in (1, 2), nsub in fem_levels(order, linear)
        method = "ferrite-P$order"
        QUICK && !any(k -> k[2] == method && k[3] == nsub, selected) && continue
        mesh = icosphere(nsub)
        fem = FR.assemble_surface(mesh; order)
        assemblies = [fem.assembly_time; [FR.assemble_surface(mesh; order).assembly_time for _ in 2:REPS]]
        S = QUICK ? nothing : FR.sampler(fem, sphere_points)
        fem_method(case; kw...) = () -> merge(ferrite(case, fem, S; kw...), (base_setup = extrema(assemblies),))
        for case in all_cases
            if case.kind === :poisson
                record!(case, method, fem_method(case; scheme = :direct), reference[case.case];
                    resolution = nsub, scheme = "direct")
                continue
            end
            for scheme in schemes(case.kind)
                run(n) = record!(case, method, fem_method(case; scheme, nsteps = n), reference[case.case];
                    resolution = nsub, nsteps = n, scheme = string(scheme))
                sweep_steps(run, steps_for(case, scheme), "$method nsub=$nsub $(case.case) $scheme")
            end
            # adaptive L-stable alternative for heat
            if case.kind === :heat && nsub <= 6
                for tol in (SMOKE ? (1e-4,) : (1e-4, 1e-6, 1e-8))
                    r = record!(case, method, fem_method(case; scheme = :fbdf, tol), reference[case.case];
                        resolution = nsub, scheme = "fbdf", tol)
                    r.solve_seconds > BUDGET / 2 && break
                end
            end
        end
        save((; references))
    end
    save((; references))
    println("skipped: ", isempty(skipped) ? "nothing" : join(skipped, "; "))
    println("load ", Sys.loadavg())
end

isempty(PROBLEMS) && error("name a problem: $(join(ALL, ' ')) or all")
foreach(main, PROBLEMS)
