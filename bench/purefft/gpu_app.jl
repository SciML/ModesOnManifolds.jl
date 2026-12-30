# julia --project=bench/purefft bench/purefft/gpu_app.jl
# Whole operations on the A100 with the default FFTL plans against `fft = CUDA.CUFFT`.
using CUDA, ModesOnManifoldsCore, BenchmarkTools, LinearAlgebra, Random, JSON3
import FFTL
CUDA.allowscalar(false)
const DEVICE = CUDA.name(CUDA.device())
println("device ", DEVICE)
free() = (GC.gc(); CUDA.reclaim(); CUDA.free_memory())
relative(a, b) = Float64(norm(Array(a) .- b) / norm(b))
results = Any[]

function report(r)
    push!(results, r)
    println(r)
    flush(stdout)
end

for T in (Float64, Float32), L in (512, 1024)
    cpu = plan(SphereDomain(L), Array, T)
    u = synthesize(cpu, analyze(cpu, randn(Xoshiro(1), T, gridsize(cpu))))
    a = analyze(cpu, u)
    v = synthesize(cpu, a)
    for (name, fft) in (("cuFFT", CUDA.CUFFT), ("FFTL", FFTL))
        before = free()
        p = plan(SphereDomain(L), CuArray, T; fft)
        ug, ag, vg = CuArray(u), CuArray(copy(a)), CuArray(copy(v))
        analyze!(ag, p, ug)
        synthesize!(vg, p, ag)
        CUDA.synchronize()
        MB = (Int(before) - Int(free())) / 1.0e6
        error = (relative(ag, a), relative(vg, v))
        analysis = @belapsed CUDA.@sync(analyze!($ag, $p, $ug)) seconds = 2
        synthesis = @belapsed CUDA.@sync(synthesize!($vg, $p, $ag)) seconds = 2
        report((; case = "sphere", backend = name, T = string(T), L, analyze_ms = 1.0e3analysis, synthesize_ms = 1.0e3synthesis, memory_MB = MB, error))
    end
end

for T in (Float64, Float32)
    domain = TorusDomain(ntuple(_ -> 2π, 4), ntuple(_ -> 64, 4))
    u0 = T(0.1) .* randn(Xoshiro(2), T, ntuple(_ -> 64, 4))
    problem(p) = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (T(0.01) .* λ,), nonlinear! = (dU, U, ctx, _, t) -> (dU[1] .= U[1] .- U[1] .^ 3))
    function run(p, u)
        U = typeof(nodes(p)[1]) <: CuArray ? CuArray(u) : u
        s = ETDStepper(problem(p), T(0.01))
        state = to_coefficients(p, (U,))
        return s, state
    end
    cpu = plan(domain, Array, T)
    sc, reference = run(cpu, u0)
    step!(sc, reference, zero(T))
    for (name, fft) in (("cuFFT", CUDA.CUFFT), ("FFTL", FFTL))
        before = free()
        p = plan(domain, CuArray, T; fft)
        s, state = run(p, u0)
        step!(s, state, zero(T))
        CUDA.synchronize()
        MB = (Int(before) - Int(free())) / 1.0e6
        error = relative(state, reference)
        start = copy(state)
        time = @belapsed CUDA.@sync(step!($s, $state, $(zero(T)))) setup = (copyto!($state, $start)) evals = 1 seconds = 3
        report((; case = "ETDRK4 Allen-Cahn 64^4", backend = name, T = string(T), step_ms = 1.0e3time, memory_MB = MB, error))
    end
end
println("load ", Sys.loadavg())
open(joinpath(@__DIR__, "..", "results", "purefft_gpu_app.json"), "w") do io
    JSON3.pretty(io, (; machine = gethostname(), device = DEVICE, loadavg = Sys.loadavg(), results))
end
