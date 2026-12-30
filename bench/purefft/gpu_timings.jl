# julia --project=bench/purefft bench/purefft/gpu_timings.jl
# FFTL's KernelAbstractions transforms against CUFFT on CuArray.
using CUDA, KernelAbstractions, BenchmarkTools, LinearAlgebra, Random
import FFTL
CUDA.allowscalar(false)
println("device ", CUDA.name(CUDA.device()))

function measure(planner, backward_planner, x, dims)
    forward = planner(x, dims)
    X = forward * x
    backward = backward_planner(X, size(x, first(dims)), dims)
    y, work = similar(x), similar(X)
    f = @belapsed CUDA.@sync(mul!($X, $forward, $x)) seconds = 1
    b = @belapsed CUDA.@sync(mul!($y, $backward, $work)) setup = (copyto!($work, $X)) evals = 1 seconds = 1
    copyto!(work, X)
    mul!(y, backward, work)
    error = norm(y ./ prod(size(x, d) for d in dims) .- x) / norm(x)
    return f, b, error
end

# (size, transformed dims): sphere grids (nlat, nlon) along longitude, then torus boxes.
cases = (((66, 144), (2,)), ((258, 540), (2,)), ((514, 1080), (2,)), ((1026, 2160), (2,)),
    ((512, 512), (1, 2)), ((1024, 1024), (1, 2)), ((128, 128, 128), (1, 2, 3)))
for T in (Float64, Float32), (sz, dims) in cases
    x = CuArray(randn(Xoshiro(1), T, sz))
    for (name, f, b) in (("CUFFT", CUDA.CUFFT.plan_rfft, CUDA.CUFFT.plan_brfft), ("FFTL", FFTL.plan_rfft, FFTL.plan_brfft))
        label = rpad("$name $T $sz dims=$dims", 46)
        try
            tf, tb, err = measure(f, b, x, dims)
            println(label, "forward ", round(1.0e6tf; sigdigits = 3), " us  backward ", round(1.0e6tb; sigdigits = 3), " us  roundtrip ", round(err; sigdigits = 2))
        catch e
            println(label, "FAIL ", first(replace(sprint(showerror, e), '\n' => ' '), 160))
        end
        flush(stdout)
    end
end
println("load ", Sys.loadavg())
