# Time per step, set-up time and memory of the steppers with Cox–Matthews and Krogstad stages.
# Run on an idle machine: julia --project=lib/ModesOnManifoldsCore/test -t 4 bench/order_reduction/cost.jl

using ModesOnManifoldsCore, Printf
using ModesOnManifoldsCore: gridsize

const SCHEMES = ("Cox–Matthews" => SpectralETDRK4(), "Krogstad" => SpectralETDRK4K())

gray_scott!(dU, U, ctx, _, t) = (dU[1] .= 0.04 .* (1 .- U[1]) .- U[1] .* U[2] .^ 2; dU[2] .= U[1] .* U[2] .^ 2 .- 0.1 .* U[2])
cubic!(dU, U, ctx, _, t) = (dU[2] .= .-U[1] .^ 3)
diagonal(λ, ds, _) = (1e-3 .* λ, 1e-4 .* λ)
wave(λ, ds, _) = ((0, 1), (λ, 0))

function measure(name, p, symbol, f!)
    prob = SpectralProblem(p, 2; symbol, nonlinear! = f!)
    cs, NF = coeffsize(p), 2
    u0 = to_coefficients(p, ntuple(i -> fill(0.1i, gridsize(p)), 2))
    states = map(SCHEMES) do (scheme, alg)
        ETDStepper(prob, 1e-3; alg)
        setup = minimum(@elapsed(ETDStepper(prob, 1e-3; alg)) for _ in 1:3)
        s = ETDStepper(prob, 1e-3; alg)
        step!(s, copy(u0), 0.0)
        (; scheme, s, setup, times = Float64[], allocated = @allocated(step!(s, u0, 0.0)))
    end
    # Interleaved, so that a change of load meets both schemes.
    for _ in 1:40, q in states
        u = copy(u0)
        push!(q.times, @elapsed(step!(q.s, u, 0.0)))
    end
    for q in states
        arrays = (q.s.coefficients, q.s.stages, q.s.U, q.s.dU)
        mib = [sum(sizeof, a) / 2^20 for a in arrays]
        t = sort(q.times)
        @printf("%-24s %-13s step min %8.3f median %8.3f ms  set-up %7.1f ms  weights %6.1f MiB (%d)  stages %6.1f MiB (%d)  total %6.1f MiB  allocated %d B\n",
            name, q.scheme, 1e3t[1], 1e3t[20], 1e3q.setup, mib[1], length(arrays[1]), mib[2], length(arrays[2]), sum(mib), q.allocated)
    end
end

run(`uptime`)
measure("torus 512², diagonal", plan(TorusDomain((2π, 2π), (512, 512))), diagonal, gray_scott!)
measure("torus 512², wave block", plan(TorusDomain((2π, 2π), (512, 512))), wave, cubic!)
measure("sphere L = 127, diagonal", plan(SphereDomain(127)), diagonal, gray_scott!)
measure("ball L = 31, diagonal", plan(BallDomain(31)), diagonal, gray_scott!)
measure("B^4 L = 15, diagonal", plan(HyperballDomain(4, 15)), diagonal, gray_scott!)
run(`uptime`)
