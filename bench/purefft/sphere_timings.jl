# julia --project=bench/purefft -t 4 bench/purefft/sphere_timings.jl FFTW|FFTL
# Whole sphere transforms with one FFT backend loaded.
using ModesOnManifolds, BenchmarkTools, Random, JSON3
const BACKEND = Symbol(ARGS[1])
@eval using $BACKEND

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 2.0
best(trial) = (; ms = minimum(trial).time / 1.0e6, allocs = minimum(trial).allocs, bytes = minimum(trial).memory)

first_plan_seconds = @elapsed plan(SphereDomain(64))
println(BACKEND, " first plan in this process: ", round(first_plan_seconds; digits = 2), " s")
results = Any[]
for L in (64, 256, 512), threaded in (false, true)
    p = plan(SphereDomain(L); threaded)
    a = randn(Xoshiro(1), ComplexF64, L + 1, L + 1) .* [l >= m for l in 0:L, m in 0:L]
    a[:, 1] .= real.(a[:, 1])
    u = synthesize(p, a)
    b = similar(a)
    error = maximum(abs, analyze!(b, p, u) - a)
    analysis = best(@benchmark analyze!($b, $p, $u))
    synthesis = best(@benchmark synthesize!($u, $p, $a))
    fourier = best(@benchmark ModesOnManifolds._fourier_forward!($p, $u))
    push!(results, (; backend = BACKEND, L, tasks = threaded ? Threads.nthreads() : 1, analysis, synthesis, fourier, error))
    println(
        BACKEND, " L=", L, " tasks=", results[end].tasks, " analyze ", round(analysis.ms; sigdigits = 3), " ms (", analysis.allocs,
        ") synthesize ", round(synthesis.ms; sigdigits = 3), " ms (", synthesis.allocs, ") of which Fourier step ",
        round(fourier.ms; sigdigits = 3), " ms, err ", round(error; sigdigits = 2),
    )
    flush(stdout)
end
println("load ", Sys.loadavg())
mkpath(joinpath(@__DIR__, "..", "results"))
open(joinpath(@__DIR__, "..", "results", "purefft_sphere_$BACKEND.json"), "w") do io
    JSON3.pretty(io, (; machine = gethostname(), loadavg = Sys.loadavg(), first_plan_seconds, results))
end
