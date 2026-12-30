# julia --project=bench/purefft -t 4 bench/purefft/fft_timings.jl
# Single-threaded real transforms: FFTW (MEASURE), FFTL and FFTA.
using BenchmarkTools, LinearAlgebra, Random, JSON3
import FFTW, FFTL, FFTA, AbstractFFTs

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0

# FFTA's plan functions are the AbstractFFTs generics, which dispatch to FFTW for
# `Array`; `FFTAArray` keeps them apart.
struct FFTAArray{T, N} <: DenseArray{T, N}
    a::Array{T, N}
end
Base.size(x::FFTAArray) = size(x.a)
Base.getindex(x::FFTAArray, i::Int) = x.a[i]
Base.setindex!(x::FFTAArray, v, i::Int) = (x.a[i] = v)
Base.IndexStyle(::Type{<:FFTAArray}) = IndexLinear()

plans(::Val{:FFTW}, x, X, dims) = (
    FFTW.plan_rfft(x, dims; flags = FFTW.MEASURE, num_threads = 1),
    FFTW.plan_brfft(X, size(x, 1), dims; flags = FFTW.MEASURE, num_threads = 1),
)
plans(::Val{:FFTL}, x, X, dims) =
    (FFTL.plan_rfft(x, dims; threads = 1), FFTL.plan_brfft(X, size(x, 1), dims; threads = 1))

best(trial) = (; us = minimum(trial).time / 1.0e3, allocs = minimum(trial).allocs, bytes = minimum(trial).memory)

function run(backend::Val{B}, T, sz) where {B}
    dims = ntuple(identity, length(sz))
    x = randn(Xoshiro(1), T, sz)
    reference = FFTW.rfft(x)
    if B === :FFTA
        # No mul! for real transforms: only the allocating `p * x` exists.
        length(sz) > 2 && return (; backend = B, T = string(T), sz, unsupported = "real transforms in 1D and 2D only")
        region = length(sz) == 1 ? 1 : (1, 2)
        forward = invoke(AbstractFFTs.plan_rfft, Tuple{AbstractArray{<:Real}, Any}, x, region)
        X = copy(reference)
        backward = invoke(AbstractFFTs.plan_brfft, Tuple{AbstractArray, Integer, Any}, X, sz[1], region)
        out = forward * x
        return (;
            backend = B, T = string(T), sz,
            error = norm(out - reference) / norm(reference),
            roundtrip = norm(backward * out ./ length(x) - x) / norm(x),
            forward = best(@benchmark $forward * $x),
            backward = best(@benchmark $backward * $X),
        )
    end
    X, y, work = similar(reference), similar(x), copy(x)
    forward, backward = plans(backend, work, X, dims)
    copyto!(work, x)
    mul!(X, forward, work)
    error = norm(X - reference) / norm(reference)
    spectrum = copy(X)
    mul!(y, backward, X)
    roundtrip = norm(y ./ length(x) - x) / norm(x)
    copyto!(work, x)
    return (;
        backend = B, T = string(T), sz, error, roundtrip,
        forward = best(@benchmark mul!($X, $forward, $work)),
        # multi-dimensional c2r may overwrite its input
        backward = best(@benchmark mul!($y, $backward, $X) setup = (copyto!($X, $spectrum)) evals = 1),
    )
end

results = Any[]
sizes = [(130,), (258,), (514,), (1026,), (2050,), (144,), (270,), (540,), (1080,), (2160,), (512, 512), (1024, 1024), (128, 128, 128)]
for T in (Float64, Float32), sz in sizes, B in (:FFTW, :FFTL, :FFTA)
    r = try
        run(Val(B), T, sz)
    catch e
        (; backend = B, T = string(T), sz, unsupported = first(sprint(showerror, e), 120))
    end
    push!(results, r)
    if haskey(r, :unsupported)
        println(rpad("$B $T $sz", 36), "unsupported: ", r.unsupported)
    else
        println(
            rpad("$B $T $sz", 36), "forward ", round(r.forward.us; sigdigits = 3), " us (", r.forward.allocs,
            " allocs) backward ", round(r.backward.us; sigdigits = 3), " us (", r.backward.allocs,
            " allocs) err ", round(r.error; sigdigits = 2), " roundtrip ", round(r.roundtrip; sigdigits = 2),
        )
    end
    flush(stdout)
end
println("load ", Sys.loadavg())
mkpath(joinpath(@__DIR__, "..", "results"))
open(joinpath(@__DIR__, "..", "results", "purefft_transforms.json"), "w") do io
    JSON3.pretty(io, (; machine = gethostname(), cpu = Sys.cpu_info()[1].model, julia = string(VERSION), loadavg = Sys.loadavg(), fftl = string(pkgversion(FFTL)), ffta = string(pkgversion(FFTA)), results))
end
