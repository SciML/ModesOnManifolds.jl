# Helpers shared by the test files, which include this and take the names they need with
# `using ..TestUtils`. Defined in Main once, however many test files include it.
if !isdefined(Main, :TestUtils)
    @eval Main module TestUtils

    using ModesOnManifoldsCore, Printf
    using JLArrays: JLArray

    # `--cuda` on the command line runs the device cases on CuArray (bench environment).
    const USE_CUDA = "--cuda" in ARGS
    USE_CUDA && @eval using CUDA
    USE_CUDA && CUDA.allowscalar(false)
    USE_CUDA && @info "CUDA device" CUDA.name(CUDA.device())
    const DeviceArray = USE_CUDA ? CUDA.CuArray : JLArray

    host(x) = x
    host(x::AbstractArray) = Array(x)
    maxabs(x) = maximum(abs, host(x))
    maxdiff(x, y) = maximum(abs, host(x) .- host(y))
    maxdiff(x::Tuple, y::Tuple) = maximum(map(maxdiff, x, y))

    final(prob, U0, T; kw...) = solve(prob, U0, (0.0, T); kw...).u[end]

    # Observed orders from errors at steps that halve.
    orders(errs) = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
    show_errors(errs) = join((@sprintf("%.1e", e) for e in errs), "  ")
    show_orders(errs) = join((@sprintf("%.2f", o) for o in orders(errs)), "  ")

    # J_m by power series in extended precision, independent of src/.
    function besselj(m, x)
        x = big(x)
        term = (x / 2)^m / factorial(big(m))
        total = term
        for k in 1:200
            term *= -(x / 2)^2 / (k * (k + m))
            total += term
        end
        return total
    end

    # First `count` roots of f above `start` by scanning and bisection.
    function roots(f, count; start, step)
        found, x = BigFloat[], start
        while length(found) < count
            lo, hi = x, x + step
            if sign(f(lo)) != sign(f(hi))
                for _ in 1:120
                    mid = (lo + hi) / 2
                    sign(f(mid)) == sign(f(lo)) ? (lo = mid) : (hi = mid)
                end
                push!(found, lo)
            end
            x += step
        end
        return found
    end

    end
end
