# Does an allocating `mul!` make FFTA usable? The methods below are what a core
# fallback would do; they are defined here only, for the experiment.
using ModesOnManifolds, LinearAlgebra, Random, FFTA
LinearAlgebra.mul!(y::AbstractArray, p::FFTA.FFTAPlan_re, x::AbstractArray) = copyto!(y, p * x)

maxabs(x) = maximum(abs, x)
function report(name, p, coefficients)
    try
        u = synthesize(p, coefficients(p))
        a = analyze(p, u)
        b, v = similar(a), similar(u)
        analyze!(b, p, u); synthesize!(v, p, b)
        t = minimum(@elapsed((analyze!(b, p, u); synthesize!(v, p, b))) for _ in 1:20)
        bytes = @allocated(analyze!(b, p, u)) + @allocated(synthesize!(v, p, b))
        println(rpad(name, 30), "err ", round(maxabs(v - u); sigdigits = 2), "  analyze+synthesize ", round(1.0e3t; sigdigits = 3), " ms, ", bytes, " bytes")
    catch e
        println(rpad(name, 30), "FAIL ", first(replace(sprint(showerror, e), '\n' => ' '), 160))
    end
end

noise(p) = analyze(p, randn(Xoshiro(1), gridsize(p)))
for n in ((130,), (64, 64), (512, 512), (16, 12, 15))
    report("torus $n", try plan(TorusDomain(ntuple(_ -> 2π, length(n)), n)) catch e; println("torus $n: plan FAIL ", first(sprint(showerror, e), 80)); continue end, noise)
end
for L in (64, 256), kernels in (:loops, :generic)
    report("sphere L=$L $kernels", plan(SphereDomain(L); kernels, threaded = false), noise)
end
