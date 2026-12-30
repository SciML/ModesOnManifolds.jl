# Temporal orders of SpectralETDRK4 (Cox–Matthews) and SpectralETDRK4K (Krogstad) at the
# walls of the solids, against exact solutions with κ = 0.09 to T = 1. The figures of
# docs/NOTES.md, "Order reduction at walls", come from trace_cases.jl, lift_and_gradient.jl and
# cylinder_ring.jl. Run: julia --project=lib/ModesOnManifoldsCore/test -t 4 bench/order_reduction/<file>

using ModesOnManifoldsCore, Printf
const M = ModesOnManifoldsCore
const κ = 0.09
const STEPS = (4, 8, 16, 32, 64, 128)
const SCHEMES = ("Cox–Matthews" => SpectralETDRK4(), "Krogstad" => SpectralETDRK4K())

problem(p, factor, f!) = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (factor .* λ,), nonlinear! = f!)

# Errors in the maximum and L² norm for v = u - cos(t) z, and the orders between halvings.
function report(label, prob, exact; z = 0)
    p = prob.plan
    volume = integrate(p, one.(exact(0.0)))
    for (scheme, alg) in SCHEMES
        errors = map(STEPS) do n
            v, = solve(prob, (exact(0.0) .- z,), (0.0, 1.0); dt = 1 / n, alg).u[end]
            e = v .+ cos(1.0) .* z .- exact(1.0)
            (maximum(abs, e), sqrt(integrate(p, e .^ 2) / volume))
        end
        for (k, norm) in ((1, "max"), (2, "L² "))
            e = getindex.(errors, k)
            @printf("  %-40s %-12s %s %s | %s\n", label, scheme, norm, join((@sprintf("%.1e", v) for v in e), " "),
                join((@sprintf("%.2f", o) for o in log2.(e[1:(end - 1)] ./ e[2:end])), " "))
        end
    end
end
