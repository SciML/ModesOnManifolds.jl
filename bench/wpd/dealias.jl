# When does the default grid (no dealiasing) lose? Unforced viscous Burgers with an
# under-resolved front, nonlinear term in advective form, against the Cole-Hopf
# solution. Errors only, no timings.
#   julia -t 4 --project=bench/wpd/ours bench/wpd/dealias.jl
include("common.jl")
import ModesOnManifoldsCore as HL

function solve(prob, n, nsteps, oversample)
    p = HL.plan(HL.TorusDomain((2π,), (n,); oversample))
    x, = HL.nodes(p)
    work = zeros(ComplexF64, HL.coeffsize(p))
    ux = zeros(HL.gridsize(p))
    function nonlinear!(dU, U, ctx, q, t)
        work .= HL.derivative_symbols(ctx.plan).∂x .* ctx.a[1]
        HL.synthesize!(ux, ctx.plan, work)
        dU[1] .= .-U[1] .* ux
    end
    problem = HL.SpectralProblem(p, 1; symbol = (λ, ds, q) -> (prob.ν .* λ,), nonlinear!)
    h = prob.T / nsteps
    stepper = HL.ETDStepper(problem, h; alg = HL.SpectralETDRK4())
    u = HL.to_coefficients(p, (exact_values(prob, 0.0, x),))
    for k in 0:nsteps-1
        HL.step!(stepper, u, k * h)
    end
    return HL.to_grid(p, u)[1], exact_values(prob, prob.T, x)
end

rows = Any[]
for ν in (0.01, 0.003, 0.001)
    prob = front(ν, "burgers_front")
    for n in (64, 128, 256, 512, 1024), (label, oversample) in (("default", 1), ("dealiased", 3 // 2))
        for nsteps in (2^10, 2^12, 2^14)
            u, exact = solve(prob, n, nsteps, oversample)
            ok = all(isfinite, u)
            r = (; ν, n, method = label, nsteps, error_rms = ok ? rms(u .- exact) : Inf,
                # |u - c| ≤ 1 for the exact solution (maximum principle)
                max_abs = ok ? maximum(abs, u .- DRIFT) : Inf)
            push!(rows, r)
            @printf("ν %.3f n %5d %-9s nsteps %6d rms %9.2e max|u-c| %9.2e\n",
                ν, n, label, nsteps, r.error_rms, r.max_abs)
            flush(stdout)
        end
    end
end
mkpath(RESULTS)
open(io -> JSON3.pretty(io, (; records = rows, source_hash = SOURCE); allow_inf = true),
    joinpath(RESULTS, "..", "wpd_dealias.json"), "w")
