# julia --project=bench/purefft bench/purefft/gpu_fftl_cufft.jl
# Real transforms on the A100: FFTL (KernelAbstractions) against cuFFT.
using CUDA, KernelAbstractions, BenchmarkTools, LinearAlgebra, Random, JSON3
import FFTL, FFTW
CUDA.allowscalar(false)
const DEVICE = CUDA.name(CUDA.device())
println("device ", DEVICE)

# cuFFT stops at three dimensions, so 4D is an r2c block of three and a complex pass.
function make(::Val{:cuFFT}, x, X)
    n1 = size(x, 1)
    if ndims(x) <= 3
        f = CUDA.CUFFT.plan_rfft(x, ntuple(identity, ndims(x)))
        b = CUDA.CUFFT.plan_brfft(X, n1, ntuple(identity, ndims(x)))
        return (Y, u) -> mul!(Y, f, u), (u, Y) -> mul!(u, b, Y)
    end
    f = CUDA.CUFFT.plan_rfft(x, (1, 2, 3))
    b = CUDA.CUFFT.plan_brfft(X, n1, (1, 2, 3))
    g = CUDA.CUFFT.plan_fft!(X, 4)
    h = CUDA.CUFFT.plan_bfft!(X, 4)
    return (Y, u) -> (mul!(Y, f, u); g * Y; Y), (u, Y) -> (h * Y; mul!(u, b, Y))
end

function make(::Val{:FFTL}, x, X)
    dims = ntuple(identity, ndims(x))
    f = FFTL.plan_rfft(x, dims)
    b = FFTL.plan_brfft(X, size(x, 1), dims)
    return (Y, u) -> mul!(Y, f, u), (u, Y) -> mul!(u, b, Y)
end

free() = (GC.gc(); CUDA.reclaim(); CUDA.free_memory())

function run(backend, T, sz)
    h = randn(Xoshiro(1), T, sz)
    reference = FFTW.rfft(h)
    x = CuArray(h)
    X = CuArray(zeros(Complex{T}, size(reference)))
    y, work = similar(x), similar(X)
    CUDA.synchronize()
    before = free()
    local forward!, backward!
    planning = @elapsed CUDA.@sync begin
        forward!, backward! = make(Val(backend), x, X)
        forward!(X, x)
        copyto!(work, X)
        backward!(y, work)
    end
    plan_memory = (Int(before) - Int(free())) / 1.0e6
    error = norm(Array(X) - reference) / norm(reference)
    roundtrip = norm(Array(y) ./ length(h) .- h) / norm(h)
    forward = @belapsed CUDA.@sync($forward!($X, $x)) seconds = 1
    forward!(X, x)
    spectrum = copy(X)
    backward = @belapsed CUDA.@sync($backward!($y, $work)) setup = (copyto!($work, $spectrum)) evals = 1 seconds = 1
    return (; backend = string(backend), T = string(T), sz, forward_ms = 1.0e3forward, backward_ms = 1.0e3backward, plan_MB = plan_memory, first_plan_s = planning, error, roundtrip)
end

results = Any[]
for T in (Float64, Float32), sz in ((1024, 1024), (4096, 4096), (128, 128, 128), (256, 256, 256), (64, 64, 64, 64))
    pair = Any[]
    for backend in (:cuFFT, :FFTL)
        r = try
            run(backend, T, sz)
        catch e
            println("$backend $T $sz FAIL ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
            continue
        end
        push!(results, r)
        push!(pair, r)
        println(
            rpad("$backend $T $sz", 40), "forward ", round(r.forward_ms; sigdigits = 3), " ms  backward ", round(r.backward_ms; sigdigits = 3),
            " ms  plan memory ", round(r.plan_MB; sigdigits = 3), " MB  first plan ", round(r.first_plan_s; sigdigits = 2),
            " s  err against CPU ", round(r.error; sigdigits = 2), "  roundtrip ", round(r.roundtrip; sigdigits = 2),
        )
        flush(stdout)
    end
    length(pair) == 2 && println("  ratio FFTL/cuFFT: forward ", round(pair[2].forward_ms / pair[1].forward_ms; digits = 2), "  backward ", round(pair[2].backward_ms / pair[1].backward_ms; digits = 2))
end
println("load ", Sys.loadavg())
mkpath(joinpath(@__DIR__, "..", "results"))
open(joinpath(@__DIR__, "..", "results", "purefft_gpu.json"), "w") do io
    JSON3.pretty(io, (; machine = gethostname(), device = DEVICE, loadavg = Sys.loadavg(), results))
end
