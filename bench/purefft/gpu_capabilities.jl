# What FFTL's KernelAbstractions plans support on JLArray (argument "jl") or CuArray ("cuda").
using LinearAlgebra, Random, KernelAbstractions
import FFTL, FFTW
if ARGS[1] == "cuda"
    using CUDA
    CUDA.allowscalar(false)
    println("device ", CUDA.name(CUDA.device()))
    const AT = CuArray
else
    using JLArrays
    JLArrays.allowscalar(false)
    const AT = JLArray
end

function check(T, sz, dims)
    label = rpad("$T $sz dims=$dims", 40)
    try
        h = randn(Xoshiro(1), T, sz)
        x = AT(h)
        forward = FFTL.plan_rfft(x, dims)
        reference = FFTW.rfft(h, dims)
        X = AT(zeros(Complex{T}, size(reference)))
        mul!(X, forward, x)
        ef = norm(Array(X) - reference) / norm(reference)
        kept = Array(x) == h
        backward = FFTL.plan_brfft(X, sz[first(dims)], dims)
        y = similar(x)
        before = Array(X)
        mul!(y, backward, X)
        eb = norm(Array(y) ./ prod(sz[d] for d in dims) - h) / norm(h)
        println(label, "forward ", round(ef; sigdigits = 2), " backward ", round(eb; sigdigits = 2),
            " inputs kept ", kept, "/", Array(X) == before, " ", nameof(typeof(forward)))
    catch e
        println(label, "FAIL ", first(replace(sprint(showerror, e), '\n' => ' '), 200))
    end
    flush(stdout)
end

for T in (Float64, Float32)
    for (sz, dims) in (
            ((64,), 1:1), ((258,), 1:1), ((27,), 1:1), ((2018,), 1:1), ((48, 36), 1:2), ((27, 25), 1:2),
            ((16, 12, 15), 1:3), ((8, 9, 6, 10), 1:4), ((16, 16, 16, 16), 1:4), ((8, 7, 6, 5, 6), 1:5),
            ((6, 6, 6, 6, 6, 6), 1:6), ((4, 5, 4, 3, 4, 5, 4), 1:7),
            ((34, 72), 2), ((10, 12, 16), 3),
        )
        check(T, sz, dims)
    end
end
