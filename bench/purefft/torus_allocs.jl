# julia --project=bench/purefft -t 4 bench/purefft/torus_allocs.jl FFTW|FFTL
using ModesOnManifolds
@eval using $(Symbol(ARGS[1]))
allocations(p, a, u) = (@allocated(analyze!(a, p, u)), @allocated(synthesize!(u, p, a)))
for n in ((64, 64), (512, 512), (128, 128, 128))
    p = plan(TorusDomain(ntuple(_ -> 2π, length(n)), n))
    u = randn(n)
    a = analyze(p, u)
    allocations(p, a, u)
    t = minimum(@elapsed(analyze!(a, p, u)) for _ in 1:30)
    println(ARGS[1], " torus ", n, " analyze ", round(1.0e3t; sigdigits = 3), " ms, allocated bytes ", allocations(p, a, u))
end
