# julia --project=bench/purefft -t 4 bench/purefft/roundtrip.jl FFTA|FFTL
# Torus and sphere round trips with only the named FFT backend loaded.
using ModesOnManifolds, LinearAlgebra, Random
const BACKEND = Symbol(ARGS[1])
@eval using $BACKEND

maxabs(x) = maximum(abs, x)
const RESULTS = Tuple{String, String}[]

function check(f, name)
    outcome = try
        err, tol = f()
        (err < tol ? "ok   " : "FAIL ") * string(round(err; sigdigits = 2))
    catch e
        "FAIL " * first(replace(sprint(showerror, e), '\n' => ' '), 200)
    end
    push!(RESULTS, (name, outcome))
    println(rpad(name, 48), outcome)
    flush(stdout)
end

# A band-limited field: synthesis of the analysis of noise, then round trip.
function torus_check(n, T)
    p = plan(TorusDomain(ntuple(_ -> T(2π), length(n)), n), Array, T)
    u = synthesize(p, analyze(p, randn(Xoshiro(1), T, n)))
    a = analyze(p, u)
    b = similar(a)
    v = similar(u)
    analyze!(b, p, u)
    synthesize!(v, p, b)
    err = max(maxabs(v - u), maxabs(b - a))
    # one Fourier mode against its closed form
    x = nodes(p)[1] .* ones(T, n)
    c = analyze(p, cos.(x))
    d = gradient(p, c)[1]
    err = max(err, maxabs(d + sin.(x)))
    return err, T == Float64 ? 1.0e-11 : 1.0f-3
end

function sphere_check(L, T; kw...)
    p = plan(SphereDomain(L), Array, T; kw...)
    a = randn(Xoshiro(1), Complex{T}, L + 1, L + 1) .* [l >= m for l in 0:L, m in 0:L]
    a[:, 1] .= real.(a[:, 1])
    err = zero(T)
    for _ in 1:20                       # repeated, so that a race has a chance to show
        u = synthesize(p, a)
        err = max(err, maxabs(analyze(p, u) - a))
        x, y, z = cartesian_nodes(p)
        err = max(err, maxabs(synthesize(p, analyze(p, z)) - z))
    end
    return err, T == Float64 ? 1.0e-10 : 1.0f-3
end

for T in (Float64, Float32)
    for n in ((64,), (27,), (130,), (48, 36), (27, 25), (16, 12, 15), (8, 9, 6, 10))
        check(() -> torus_check(n, T), "torus $n $T")
    end
    for L in (16, 64), (label, kw) in (("loops serial", (; threaded = false)), ("loops threaded", (; threaded = true)), ("kernel", (; kernels = :kernel)), ("generic", (; kernels = :generic)))
        check(() -> sphere_check(L, T; kw...), "sphere L=$L $label $T")
    end
    check(() -> sphere_check(256, T; threaded = true), "sphere L=256 loops threaded $T")
end
println("FFTW loaded: ", any(k -> k.name == "FFTW", keys(Base.loaded_modules)))
println("passed ", count(r -> startswith(r[2], "ok"), RESULTS), " of ", length(RESULTS))
