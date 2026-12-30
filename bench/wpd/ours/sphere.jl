# ModesOnManifoldsCore on the sphere (spherical harmonics, ETDRK4).
#   julia -t 4 --project=bench/wpd/ours bench/wpd/ours/sphere.jl
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "..", "sphere_problem.jl"))
import ModesOnManifoldsCore as HL

function spectral(L, nsteps; oversample)
    return function ()
        p = HL.plan(HL.SphereDomain(L; oversample))
        points = tuple.(HL.cartesian_nodes(p)...)
        u0 = ac_mms.(points, 0.0)
        exact = sphere_exact.(points)
        nonlinear!(dU, U, ctx, q, t) = (dU[1] .= U[1] .- U[1] .^ 3 .+ ac_source.(points, t))
        problem = HL.SpectralProblem(p, 1; symbol = (λ, ds, q) -> (SPHERE.ν .* λ,), nonlinear!)
        h = SPHERE.T / nsteps
        stepper = HL.ETDStepper(problem, h)
        run = function ()
            u = HL.to_coefficients(p, (u0,))
            for k in 0:nsteps-1
                HL.step!(stepper, u, k * h)
            end
            HL.to_grid(p, u)[1]
        end
        return run, exact
    end
end

versions = (; ModesOnManifoldsCore = "working tree", api = "core (SpectralProblem, ETDStepper)")
# "ours" is the package default (oversample = 1)
for (method, oversample) in (("ours", 1), ("ours-dealiased", 2))
    for L in (8, 16, 24, 32, 48, 64, 96, 128)
        base = (; method, problem = SPHERE.name, n = L, unknowns = (L + 1)^2, solver = "ETDRK4 fixed step")
        r = sweep_time(s -> spectral(L, s; oversample), [2^k for k in 2:11]; key = :nsteps, base)
        save("$(SPHERE.name)_ours", versions)
        (r !== nothing && r.solve_min > BUDGET / 2) && break
    end
end
