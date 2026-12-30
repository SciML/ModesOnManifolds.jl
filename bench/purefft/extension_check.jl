# julia --project=bench/purefft -t 4 bench/purefft/extension_check.jl [FFTW]
# The FFTL extension file, included by hand until Project.toml declares it.
using ModesOnManifolds, FFTL
"FFTW" in ARGS && @eval using FFTW
include(joinpath(@__DIR__, "..", "..", "ext", "ModesOnManifoldsFFTLExt.jl"))

expected = "FFTW" in ARGS ? "FFTW" : "FFTL"
allocations(p, a, u) = (@allocated(analyze!(a, p, u)), @allocated(synthesize!(u, p, a)))
for T in (Float64, Float32)
    for n in ((64,), (48, 36), (512, 512), (16, 12, 15), (128, 128, 128), (8, 9, 6, 10))
        p = plan(TorusDomain(ntuple(_ -> T(2π), length(n)), n), Array, T)
        u = synthesize(p, analyze(p, randn(T, n)))
        a = analyze(p, u)
        v = similar(u)
        synthesize!(v, p, a)
        allocations(p, a, v)
        println("torus ", n, " ", T, " err ", maximum(abs, v - u), " bytes ", allocations(p, a, v))
    end
    for L in (64, 256), threaded in (false, true)
        p = plan(SphereDomain(L), Array, T; threaded)
        a = randn(Complex{T}, L + 1, L + 1) .* [l >= m for l in 0:L, m in 0:L]
        a[:, 1] .= real.(a[:, 1])
        u = synthesize(p, a)
        b = similar(a)
        allocations(p, b, u)
        rfft = parentmodule(typeof(p.scratch[1][4]))
        nameof(rfft) == Symbol(expected) || error("sphere rows use $rfft, expected $expected")
        println("sphere L=", L, " ", T, " threaded=", threaded, " err ", maximum(abs, analyze(p, u) - a), " bytes ", allocations(p, b, u), " ", rfft)
    end
end

plan(TorusDomain((2π,), (32,)); flags = 0, threads = 1)
let p = plan(CylinderDomain(4, 6, 8)), u = randn(gridsize(p))
    u = synthesize(p, analyze(p, u))
    println("cylinder err ", maximum(abs, synthesize(p, analyze(p, u)) - u), " ", parentmodule(typeof(p.rfft)))
end
