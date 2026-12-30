# Lengths with large prime factors, forward rfft, single thread, FFTL against FFTW (MEASURE).
using BenchmarkTools, LinearAlgebra, Random
import FFTW, FFTL
factors(n) = (f = Int[]; d = 2; while n > 1; n % d == 0 ? (push!(f, d); n ÷= d) : (d += 1); end; f)
for T in (Float64, Float32), n in (130, 144, 258, 270, 514, 540, 1026, 1080, 2050, 2160, 2018, 2036, 8198, 36360, 99328)
    x = randn(Xoshiro(1), T, n)
    a = FFTW.plan_rfft(copy(x); flags = FFTW.MEASURE, num_threads = 1)    # planning overwrites its input
    X = FFTW.rfft(x)
    Y = similar(X)
    b = FFTL.plan_rfft(x; num_threads = 1)
    mul!(Y, b, x)
    err = norm(Y - X) / norm(X)
    tw = @belapsed mul!($Y, $a, $x) seconds = 0.5
    tl = @belapsed mul!($Y, $b, $x) seconds = 0.5
    println(rpad("$T n=$n = " * join(factors(n), "·"), 40), "FFTW ", round(1.0e6tw; sigdigits = 3), " us  FFTL ", round(1.0e6tl; sigdigits = 3), " us  ratio ", round(tl / tw; digits = 2), "  err ", round(err; sigdigits = 2))
end
println("load ", Sys.loadavg())
