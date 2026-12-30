# ModesOnManifoldsCore through its core API (the symbolic frontend is being rewritten).
#   julia -t 4 --project=bench/wpd/ours bench/wpd/ours/run.jl [burgers|allencahn|advection]...
include(joinpath(@__DIR__, "..", "common.jl"))
import ModesOnManifoldsCore as HL
using Pkg: Pkg

isburgers(prob) = prob === BURGERS || prob === BURGERS_FRONT

function spectral(prob, N, nsteps; dealias, alg = HL.SpectralETDRK4())
    d = prob.dim
    # a(x) u_x is treated like a quadratic product
    degree = isburgers(prob) || prob === VARADV ? 2 : prob === ADVECTION ? 1 : 3
    return function ()
        p = HL.plan(HL.TorusDomain(ntuple(_ -> 2π, d), ntuple(_ -> N, d);
            oversample = dealias ? (degree + 1) // 2 : 1))
        X = HL.nodes(p)
        u0 = exact_values(prob, 0.0, X...)
        exact = exact_values(prob, prob.T, X...)
        symbol, nonlinear! = if isburgers(prob)
            work = zeros(ComplexF64, HL.coeffsize(p))
            ux = zeros(HL.gridsize(p))
            function burgers!(dU, U, ctx, q, t)
                work .= HL.derivative_symbols(ctx.plan).∂x .* ctx.a[1]
                HL.synthesize!(ux, ctx.plan, work)
                dU[1] .= prob.f.(t, X...) .- U[1] .* ux
            end
            (λ, ds, q) -> (prob.ν .* λ,), burgers!
        elseif prob === ALLEN_CAHN || prob === REACTION_3D
            reaction!(dU, U, ctx, q, t) = (dU[1] .= U[1] .- U[1] .^ 3 .+ prob.f.(t, X...))
            (λ, ds, q) -> (prob.ν .* λ,), reaction!
        elseif prob === VARADV
            # -a u_x = -u_x (mean speed, exact) + (1 - a) u_x (explicit)
            rest = 1 .- coefficient.(X[1])
            work = zeros(ComplexF64, HL.coeffsize(p))
            ux = zeros(HL.gridsize(p))
            function varadv!(dU, U, ctx, q, t)
                work .= HL.derivative_symbols(ctx.plan).∂x .* ctx.a[1]
                HL.synthesize!(ux, ctx.plan, work)
                dU[1] .= rest .* ux
            end
            (λ, ds, q) -> (.-ds.∂x,), varadv!
        else
            (λ, ds, q) -> (.-ds.∂x,), nothing
        end
        h = prob.T / nsteps
        problem = HL.SpectralProblem(p, 1; symbol, nonlinear!)
        stepper = HL.ETDStepper(problem, h; alg)
        run = function ()
            u = HL.to_coefficients(p, (u0,))
            for k in 0:nsteps-1
                HL.step!(stepper, u, k * h)
            end
            HL.to_grid(p, u)[1]
        end
        prob === VARADV && return run, exact, away_from_jumps(X[1])
        return run, exact
    end
end

const SIZES = Dict("burgers" => [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128],
    "allencahn" => [4, 8, 12, 16, 24, 32, 48, 64, 96, 128],
    "advection" => [8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384],
    "rd3" => [4, 8, 12, 16, 24, 32, 48, 64],
    "front" => [32, 64, 128, 256, 512, 1024, 2048],
    "varadv" => [32, 64, 128, 256, 512, 1024, 2048, 4096])
const PROBS = Dict("burgers" => BURGERS, "allencahn" => ALLEN_CAHN, "advection" => ADVECTION,
    "rd3" => REACTION_3D, "front" => BURGERS_FRONT, "varadv" => VARADV)

versions = (; ModesOnManifoldsCore = "working tree", FFTL = string(pkgversion(HL.FFTL)),
    api = "core (SpectralProblem, ETDStepper)")
for name in (isempty(ARGS) ? ["burgers", "allencahn", "advection"] : ARGS)
    prob = PROBS[name]
    empty!(RECORDS)
    empty!(SKIPPED)
    # "ours" is the package default (oversample = 1, Cox-Matthews)
    methods = Any[("ours", false, HL.SpectralETDRK4()), ("ours-dealiased", true, HL.SpectralETDRK4())]
    name in ("burgers", "allencahn", "front", "varadv") &&
        push!(methods, ("ours-krogstad", false, HL.SpectralETDRK4K()))
    for (method, dealias, alg) in methods
        prob === ADVECTION && dealias && continue  # linear: nothing to dealias
        for N in SIZES[name]
            steps = prob === ADVECTION ? [1] : prob === BURGERS_FRONT || prob === VARADV ? [2^k for k in 4:14] :
                [2^k for k in 2:11]
            base = (; method, problem = prob.name, n = N, unknowns = N^prob.dim,
                solver = prob === ADVECTION ? "exact linear step" : "ETDRK4 fixed step")
            last_record = sweep_time(s -> spectral(prob, N, s; dealias, alg), steps; key = :nsteps, base)
            save("$(prob.name)_ours", versions)
        end
    end
end
