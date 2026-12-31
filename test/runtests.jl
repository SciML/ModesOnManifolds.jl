using ModesOnManifolds, ModesOnManifoldsCore, ModelingToolkit, DomainSets, Test
using PDEBase: PDEBase
using Symbolics: Symbolics
using ModelingToolkit: t_nounits as t, D_nounits as Dt
using JLArrays
using OrdinaryDiffEqExponentialRK: OrdinaryDiffEqExponentialRK
using OrdinaryDiffEqTsit5: OrdinaryDiffEqTsit5
using SciMLBase: SciMLBase
JLArrays.allowscalar(false)

@parameters κ ε
@variables x y θ φ u(..) v(..)
const Dx, Dy, Dθ, Dφ = Differential(x), Differential(y), Differential(θ), Differential(φ)

maxdiff(a, b) = maximum(abs, a .- b)
const T2 = FlatTorus(2π, 2π)
const S2 = RoundSphere()

torus_system(eqs, ics, fields, ps = []; T = 1.0) =
    PDESystem(eqs, ics, [(x, y) ∈ T2, t ∈ Interval(0.0, T)], [t, x, y], fields, ps; name = :sys)
sphere_system(eqs, ics, fields, ps = []; T = 1.0, Ω = S2) =
    PDESystem(eqs, ics, [(θ, φ) ∈ Ω, t ∈ Interval(0.0, T)], [t, θ, φ], fields, ps; name = :sys)

const timings = []
function run(label, sys, disc; kw...)
    a = @elapsed prob = discretize(sys, disc)
    b = @elapsed sol = solve(prob; kw...)
    push!(timings, (label, a, @elapsed(discretize(sys, disc)), b))
    return prob, sol
end

# Final state of a hand-written core problem started from the same initial data.
reference(prob, hand; dt, tf) = solve(hand, prob.initial, (0.0, tf); dt, alg = ModesOnManifolds.default_algorithm(prob)).u[end]
# Time is the first axis of a solution field.
final(sol, f) = copy(selectdim(sol[f], 1, length(sol.t)))
final(sol) = final(sol, only(sol.dvs))

U, V = u(t, x, y), v(t, x, y)
S = u(t, θ, φ)
lap2(f) = Dx(Dx(f)) + Dy(Dy(f))

@testset "ModesOnManifolds" begin

@testset "heat" begin
    sys = PDESystem([Dt(u(t, x)) ~ κ * Dx(Dx(u(t, x)))], [u(0, x) ~ sin(3x) + cos(8x)],
        [x ∈ FlatTorus(2π), t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)], [κ => 0.1]; name = :heat1)
    prob, sol = run("heat 1D", sys, SpectralDiscretization(FlatTorus(2π), t; n = 16); dt = 1.0)
    X = sol[x]
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, u(t, x)), @.(exp(-0.9) * sin(3X) + exp(-6.4) * cos(8X))) < 1e-12
    @test sol(1.0, 0.123; dv = u(t, x)) ≈ exp(-0.9) * sin(0.369) + exp(-6.4) * cos(0.984) atol = 1e-12

    # cos(8x) is the Nyquist mode of a 16-point grid.
    sys = torus_system([Dt(U) ~ κ * lap2(U)], [u(0, x, y) ~ cos(8x) + sin(2y)], [U], [κ => 0.1])
    prob, sol = run("heat 2D", sys, SpectralDiscretization(T2, t; n = 16); dt = 1.0)
    X, Y = sol[x], sol[y]'
    @test maxdiff(final(sol, U), @.(exp(-6.4) * cos(8X) + exp(-0.4) * sin(2Y))) < 1e-12
    @test keys(prob.exact[(1, 1)]) == Set([(1, 0, 0)])

    sys = sphere_system([Dt(S) ~ κ * Δ(S)], [u(0, θ, φ) ~ cos(θ)], [S], [κ => 0.1])
    prob, sol = run("heat sphere", sys, SpectralDiscretization(S2, t; L = 15); dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, S), exp(-0.2) .* cos.(sol[θ]) .* one.(sol[φ]')) < 1e-12
    @test sol(1.0, 0.7, 2.0; dv = S) ≈ exp(-0.2) * cos(0.7) atol = 1e-12

    # ambient coordinates of the sphere
    a, b, z = @variables a b z
    w = u(t, a, b, z)
    sys = PDESystem([Dt(w) ~ Δ(w)], [u(0, a, b, z) ~ a * b], [(a, b, z) ∈ S2, t ∈ Interval(0.0, 0.1)],
        [t, a, b, z], [w]; name = :xyz)
    prob, sol = run("heat sphere xyz", sys, SpectralDiscretization(S2, t; L = 7); dt = 0.1)
    @test maxdiff(final(sol, w), exp(-0.6) .* sol[a] .* sol[b]) < 1e-12
    @test sol(0.1, 0.6, 0.0, 0.8; dv = w) ≈ 0 atol = 1e-12
end

@testset "constant-velocity advection is exact" begin
    sys = torus_system([Dt(U) ~ κ * lap2(U) - 2 * Dx(U) + 0.5 * Dy(U)], [u(0, x, y) ~ sin(x) * cos(2y)], [U], [κ => 0.1])
    prob, sol = run("advection-diffusion", sys, SpectralDiscretization(T2, t; n = 16); dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    X, Y = sol[x], sol[y]'
    @test maxdiff(final(sol, U), @.(exp(-0.5) * sin(X - 2) * cos(2 * (Y + 0.5)))) < 1e-12

    sys = sphere_system([Dt(S) ~ -2 * Dφ(S)], [u(0, θ, φ) ~ sin(θ) * cos(φ)], [S])
    prob, sol = run("rotation on sphere", sys, SpectralDiscretization(S2, t; L = 7); dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, S), sin.(sol[θ]) .* cos.(sol[φ]' .- 2)) < 1e-12
end

allen_cahn_hand(p) = SpectralProblem(p, 1; symbol = (λ, ds, q) -> (0.01 .* λ .+ 1,),
    nonlinear! = (dU, U, ctx, q, t) -> (dU[1] .= .-U[1] .^ 3))

@testset "Allen-Cahn" begin
    sys = torus_system([Dt(U) ~ ε^2 * lap2(U) + U - U^3], [u(0, x, y) ~ 0.3 * sin(2x) * cos(3y)], [U], [ε => 0.1])
    prob, sol = run("Allen-Cahn torus", sys, SpectralDiscretization(T2, t; n = 64); dt = 0.05)
    @test prob.oversample == 2
    @test maxdiff(final(sol, U), reference(prob, allen_cahn_hand(prob.plan); dt = 0.05, tf = 1.0)[1]) < 1e-12

    sys = sphere_system([Dt(S) ~ ε^2 * Δ(S) + S - S^3], [u(0, θ, φ) ~ 0.5 * sin(θ)^2 * cos(2φ) + 0.2 * cos(θ)], [S], [ε => 0.1])
    prob, sol = run("Allen-Cahn sphere", sys, SpectralDiscretization(S2, t; L = 31); dt = 0.05)
    @test maxdiff(final(sol, S), reference(prob, allen_cahn_hand(prob.plan); dt = 0.05, tf = 1.0)[1]) < 1e-12
end

@testset "Gray-Scott" begin
    @parameters Du Dv F k
    T128 = FlatTorus(128, 128)
    blob = exp(-((x - 64)^2 + (y - 64)^2) / 50)
    sys = PDESystem(
        [Dt(U) ~ Du * lap2(U) - U * V^2 + F * (1 - U), Dt(V) ~ Dv * lap2(V) + U * V^2 - (F + k) * V],
        [u(0, x, y) ~ 1 - 0.5 * blob, v(0, x, y) ~ 0.25 * blob],
        [(x, y) ∈ T128, t ∈ Interval(0.0, 200.0)], [t, x, y], [U, V],
        [Du => 0.16, Dv => 0.08, F => 0.035, k => 0.06]; name = :gs)
    prob, sol = run("Gray-Scott", sys, SpectralDiscretization(T128, t; n = 64); dt = 1.0, saveat = 100.0)
    hand = SpectralProblem(prob.plan, 2; symbol = (λ, ds, q) -> (0.16 .* λ .- 0.035, 0.08 .* λ .- 0.095),
        nonlinear! = (dU, (a, b), ctx, q, t) -> begin
            dU[1] .= 0.035 .- a .* b .^ 2
            dU[2] .= a .* b .^ 2
        end)
    ref = reference(prob, hand; dt = 1.0, tf = 200.0)
    @test sol.t == [0.0, 100.0, 200.0]
    @test maxdiff(final(sol, U), ref[1]) < 1e-12
    @test maxdiff(final(sol, V), ref[2]) < 1e-12
    @test maximum(final(sol, V)) > 0.2
end

@testset "wave, second order in time" begin
    sys = torus_system([Dt(Dt(U)) ~ κ^2 * lap2(U)],
        [u(0, x, y) ~ cos(x) * cos(y), Dt(u(0, x, y)) ~ sin(2x)], [U], [κ => 1.5])
    prob, sol = run("wave", sys, SpectralDiscretization(T2, t; n = 16); dt = 1.0)
    X, Y = sol[x], sol[y]'
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, U), @.(cos(1.5 * sqrt(2)) * cos(X) * cos(Y) + sin(3.0) / 3 * sin(2X))) < 1e-12
    @test maxdiff(final(sol, Dt(U)), @.(-1.5 * sqrt(2) * sin(1.5 * sqrt(2)) * cos(X) * cos(Y) + cos(3.0) * sin(2X))) < 1e-12

    # damping: the first time derivative on the right is linear too
    sys = torus_system([Dt(Dt(U)) ~ lap2(U) - 0.4 * Dt(U)], [u(0, x, y) ~ cos(x), Dt(u(0, x, y)) ~ 0], [U])
    prob, sol = run("damped wave", sys, SpectralDiscretization(T2, t; n = 8); dt = 1.0)
    ω = sqrt(1 - 0.04)
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, U), exp(-0.2) * (cos(ω) + 0.2 / ω * sin(ω)) .* cos.(sol[x])) < 1e-12
end

@testset "variable coefficient and explicit source" begin
    sys = PDESystem([Dt(u(t, x)) ~ Dx((2 + cos(x)) * Dx(u(t, x))) + exp(-t) * (sin(x) + sin(2x))],
        [u(0, x) ~ sin(x)], [x ∈ FlatTorus(2π), t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)]; name = :vc)
    prob, sol = run("variable diffusion", sys, SpectralDiscretization(FlatTorus(2π), t; n = 16); dt = 0.002)
    @test maxdiff(final(sol, u(t, x)), exp(-0.5) .* sin.(sol[x])) < 1e-8
    @test prob.exact[(1, 1)] == Dict((1, 0) => 2.0)
end

@testset "Burgers against a fine reference" begin
    sys = PDESystem([Dt(u(t, x)) ~ 0.1 * Dx(Dx(u(t, x))) - u(t, x) * Dx(u(t, x))], [u(0, x) ~ sin(x)],
        [x ∈ FlatTorus(2π), t ∈ Interval(0.0, 1.5)], [t, x], [u(t, x)]; name = :burgers)
    prob, sol = run("Burgers", sys, SpectralDiscretization(FlatTorus(2π), t; n = 96); dt = 0.01)
    @test prob.oversample == 1.5
    fine = plan(TorusDomain((2π,), (512,); oversample = 3 // 2))
    hand = SpectralProblem(fine, 1; symbol = (λ, ds, q) -> (0.1 .* λ,),
        nonlinear! = (dU, U, ctx, q, t) -> (dU[1] .= .-U[1] .* gradient(ctx.plan, ctx.a[1])[1]))
    ref = solve(hand, (sin.(nodes(fine)[1]),), (0.0, 1.5); dt = 0.001).u[end][1]
    @test maxdiff(sol(1.5, vec(nodes(fine)[1]); dv = u(t, x)), ref) < 1e-6
end

@testset "operators on nonlinear and coordinate-free terms" begin
    # Cahn-Hilliard-like: Δ of a nonlinear expression
    sys = torus_system([Dt(U) ~ Δ(U^3 - U - 0.01 * Δ(U))], [u(0, x, y) ~ 0.2 * cos(2x) * cos(y)], [U]; T = 0.1)
    prob, sol = run("Cahn-Hilliard", sys, SpectralDiscretization(T2, t; n = 32); dt = 1e-3)
    hand = SpectralProblem(prob.plan, 1; symbol = (λ, ds, q) -> (.-λ .- 0.01 .* λ .^ 2,),
        nonlinear! = (dU, U, ctx, q, t) -> (dU[1] .= synthesize(ctx.plan, laplacian(ctx.plan, analyze(ctx.plan, U[1] .^ 3)))))
    @test maxdiff(final(sol, U), reference(prob, hand; dt = 1e-3, tf = 0.1)[1]) < 1e-12
    @test prob.oversample == 2

    ic = [u(0, θ, φ) ~ 0.3 * sin(θ) * cos(φ) + 0.2 * cos(θ)^2]
    sys = sphere_system([Dt(S) ~ 0.2 * Δ(S) + ∇(S) ⋅ ∇(S)], ic, [S]; T = 0.2)
    prob, sol = run("KPZ sphere", sys, SpectralDiscretization(S2, t; L = 21); dt = 0.01)
    hand = SpectralProblem(prob.plan, 1; symbol = (λ, ds, q) -> (0.2 .* λ,),
        nonlinear! = (dU, U, ctx, q, t) -> begin
            g = gradient(ctx.plan, ctx.a[1])
            dU[1] .= g[1] .^ 2 .+ g[2] .^ 2
        end)
    @test maxdiff(final(sol, S), reference(prob, hand; dt = 0.01, tf = 0.2)[1]) < 1e-12

    sys = sphere_system([Dt(S) ~ div((1 + 0.5 * cos(θ)) * ∇(S)) * 0.1 + 0.1 * Dθ(S) * sin(θ)], ic, [S]; T = 0.2)
    prob, sol = run("div(a∇u) sphere", sys, SpectralDiscretization(S2, t; L = 21); dt = 0.002)
    # (1/10) div(a∇u) + (sin θ/10) ∂θu with a = 1 + cos θ/2: the two ∂θ terms are 0.05 and 0.1.
    colatitude, _ = nodes(prob.plan)
    hand = SpectralProblem(prob.plan, 1; symbol = (λ, ds, q) -> (0 .* λ,),
        nonlinear! = (dU, U, ctx, q, t) -> begin
            Δu = synthesize(ctx.plan, laplacian(ctx.plan, ctx.a[1]))
            gθ = gradient(ctx.plan, ctx.a[1])[1]
            dU[1] .= 0.1 .* (1 .+ 0.5 .* cos.(colatitude)) .* Δu .+ 0.05 .* sin.(colatitude) .* gθ
        end)
    @test maxdiff(final(sol, S), reference(prob, hand; dt = 0.002, tf = 0.2)[1]) < 1e-9
end

@testset "steady problems" begin
    sys = PDESystem(lap2(u(x, y)) ~ -2 * sin(x) * cos(y), Equation[], [(x, y) ∈ T2], [x, y], [u(x, y)]; name = :p)
    prob, sol = run("Poisson torus", sys, SpectralDiscretization(T2; n = 16))
    @test maxdiff(sol[u(x, y)], sin.(sol[x]) .* cos.(sol[y]')) < 1e-12
    @test sol(0.3, 0.4; dv = u(x, y)) ≈ sin(0.3) * cos(0.4) atol = 1e-12

    p2 = (3 * cos(θ)^2 - 1) / 2
    sys = PDESystem(Δ(u(θ, φ)) ~ -6 * p2, Equation[], [(θ, φ) ∈ S2], [θ, φ], [u(θ, φ)]; name = :p)
    prob, sol = run("Poisson sphere", sys, SpectralDiscretization(S2; L = 15))
    @test maxdiff(sol[u(θ, φ)], [(3 * cos(a)^2 - 1) / 2 for a in sol[θ], _ in sol[φ]]) < 1e-12

    sys = PDESystem(-Δ(u(θ, φ)) + u(θ, φ) ~ 3 * cos(θ), Equation[], [(θ, φ) ∈ S2], [θ, φ], [u(θ, φ)]; name = :h)
    prob, sol = run("screened Poisson sphere", sys, SpectralDiscretization(S2; L = 15))
    @test maxdiff(sol[u(θ, φ)], cos.(sol[θ]) .* one.(sol[φ]')) < 1e-12
end

blob(a, b) = 1 + 0.2 * sin(a)^2 * cos(2b)

@testset "curved surface" begin
    unit = CurvedSurface(cartesian_nodes)
    sys = sphere_system([Dt(S) ~ 0.1 * Δ(S)], [u(0, θ, φ) ~ cos(θ)], [S]; Ω = unit)
    prob, sol = run("heat unit surface", sys, SpectralDiscretization(unit, t; L = 15); dt = 0.1)
    @test maxdiff(final(sol, S), exp(-0.2) .* cos.(sol[θ]) .* one.(sol[φ]')) < 1e-6

    Ω = CurvedSurface(p -> radial_embedding(p, blob))
    ic = [u(0, θ, φ) ~ 0.5 * sin(θ) * cos(φ) + 0.2]
    sys = sphere_system([Dt(S) ~ 0.05 * Δ(S) + S - S^3], ic, [S]; Ω)
    prob, sol = run("Allen-Cahn blob", sys, SpectralDiscretization(Ω, t; L = 31); dt = 0.02)
    hand = surface_problem(prob.surface, 1; diffusion = (0.05,), linear = (1.0,),
        reaction! = (dU, U, ctx, q, t) -> (dU[1] .= .-U[1] .^ 3))
    @test maxdiff(final(sol, S), reference(prob, hand; dt = 0.02, tf = 1.0)[1]) < 1e-12

    f = surface_laplacian(prob.surface, analyze(prob.plan, cartesian_nodes(prob.plan)[3]))
    sys = PDESystem(Δ(u(θ, φ)) ~ 2 * cos(θ), Equation[], [(θ, φ) ∈ Ω], [θ, φ], [u(θ, φ)]; name = :sp)
    steady, ssol = run("Poisson blob", sys, SpectralDiscretization(Ω; L = 31))
    rhs = 2 .* cos.(ssol[θ]) .* one.(ssol[φ]')
    mean = surface_mean(steady.surface, rhs)
    residual = surface_laplacian(steady.surface, analyze(steady.plan, ssol[u(θ, φ)]))
    @test maxdiff(residual, rhs .- mean) < 1e-4
end

rejects(f, fragment) = try
    f()
    false
catch e
    e isa ArgumentError && occursin(fragment, e.msg) || (showerror(stdout, e); println(); false)
end

@testset "rejections" begin
    disc = SpectralDiscretization(T2, t; n = 16)
    ic = u(0, x, y) ~ sin(x)
    heat(bcs) = discretize(torus_system([Dt(U) ~ lap2(U)], bcs, [U]), disc)
    @test rejects(() -> heat([ic, u(t, 0, y) ~ 0]), "closed domain has no boundary")
    @test rejects(() -> heat([ic, Dx(u(t, 0, y)) ~ 0]), "closed domain has no boundary")
    @test rejects(() -> heat([ic, u(t, 0, y) ~ u(t, 2π, y)]), "periodicity is built into")
    @test rejects(() -> heat(Equation[]), "missing initial condition")
    @parameters unset
    @test rejects(() -> discretize(torus_system([Dt(U) ~ unset * lap2(U)], [ic], [U], [unset]), disc), "no value")
    onsphere(rhs, Ω = S2) = discretize(sphere_system([Dt(S) ~ rhs], [u(0, θ, φ) ~ cos(θ)], [S]; Ω), SpectralDiscretization(Ω, t; L = 7))
    @test rejects(() -> onsphere(Dθ(Dθ(S))), "write second derivatives with Δ")
    @test rejects(() -> onsphere(Δ(Δ(S)), CurvedSurface(cartesian_nodes)), "Δ once")
    sys = PDESystem(Δ(u(θ, φ)) ~ u(θ, φ)^2, Equation[], [(θ, φ) ∈ S2], [θ, φ], [u(θ, φ)]; name = :n)
    @test rejects(() -> discretize(sys, SpectralDiscretization(S2; L = 7)), "linearly with constant coefficients")
    @test rejects(() -> SpectralDiscretization(S2; n = 8), "harmonic degree")
    @test_logs (:warn, r"not polynomial") match_mode = :any discretize(torus_system([Dt(U) ~ lap2(U) + sin(U)], [ic], [U]), disc)
    @test_logs (:warn, r"not polynomial") match_mode = :any discretize(torus_system([Dt(U) ~ Δ(sin(U))], [ic], [U]), disc)
end

# Behind a function barrier, as in the stepper: the fields of a problem are untyped.
measure(f!, dU, U, ctx, q) = @allocated f!(dU, U, ctx, q, 0.0)

function allocations(prob)
    p = prob.plan
    U = prob.initial
    dU = map(zero, U)
    a = map(w -> analyze(p, w), U)
    f! = prob.problem.nonlinear!
    ctx = (; plan = p, a)
    measure(f!, dU, U, ctx, prob.p)      # compile
    return measure(f!, dU, U, ctx, prob.p)
end

@testset "nonlinear! is allocation free, isbits and runs on JLArray" begin
    @variables x1 x2 x3 x4
    T4 = FlatTorus(2π, 3, 4, 5)
    W = u(t, x1, x2, x3, x4)
    burgers4 = PDESystem([Dt(W) ~ Δ(W) - W * Differential(x4)(W)], [u(0, x1, x2, x3, x4) ~ sin(x1) * cos(2π * x4 / 5)],
        [(x1, x2, x3, x4) ∈ T4, t ∈ Interval(0.0, 0.01)], [t, x1, x2, x3, x4], [W]; name = :b4)
    cases = [
        ("Burgers-like 4D", burgers4, T4, (; n = 6)),
        ("Burgers-like", torus_system([Dt(U) ~ lap2(U) - U * Dx(U) + sin(x) * cos(t)], [u(0, x, y) ~ sin(x) * cos(y)], [U]; T = 0.1), T2, (; n = 32)),
        ("Cahn-Hilliard", torus_system([Dt(U) ~ Δ(U^3 - U - 0.01 * Δ(U))], [u(0, x, y) ~ 0.2 * cos(2x) * cos(y)], [U]; T = 0.01), T2, (; n = 32)),
        ("sphere Δ", sphere_system([Dt(S) ~ 0.1 * Δ(S) + (1 + cos(θ)) * Δ(S) * 0.1 - S^3], [u(0, θ, φ) ~ cos(θ)], [S]; T = 0.1), S2, (; L = 15)),
    ]
    for (name, sys, Ω, resolution) in cases
        cpu = discretize(sys, SpectralDiscretization(Ω, t; resolution..., plan_kwargs = Ω isa RoundSphere ? (; threaded = false) : (;)))
        bytes = allocations(cpu)
        @info "nonlinear! allocations" name bytes
        @test bytes == 0
        kernels = [s.kernel for s in cpu.problem.nonlinear!.steps if hasproperty(s, :kernel)]
        @test all(k -> isbits(k.f), kernels)
        gpu = discretize(sys, SpectralDiscretization(Ω, t; resolution..., arraytype = JLArray))
        a = final(solve(cpu; dt = 1e-3))
        b = final(solve(gpu; dt = 1e-3))
        @test b isa JLArray
        @test maxdiff(a, Array(b)) < 1e-12
    end
    # sphere gradient on the backend
    sys = sphere_system([Dt(S) ~ 0.2 * Δ(S) + ∇(S) ⋅ ∇(S)], [u(0, θ, φ) ~ cos(θ)], [S]; T = 0.05)
    a = final(solve(discretize(sys, SpectralDiscretization(S2, t; L = 15)); dt = 0.01))
    b = final(solve(discretize(sys, SpectralDiscretization(S2, t; L = 15, arraytype = JLArray)); dt = 0.01))
    @test maxdiff(a, Array(b)) < 1e-12
end


@testset "surface operators beyond the exact part" begin
    Ω = CurvedSurface(p -> radial_embedding(p, blob))
    ic = [u(0, θ, φ) ~ 0.3 * sin(θ) * cos(φ) + 0.2 * cos(θ)]
    sys = sphere_system([Dt(S) ~ 0.05 * Δ(S) + 0.02 * cos(θ) * Δ(S) + 0.1 * ∇(S) ⋅ ∇(S) + 0.01 * Δ(S^3)], ic, [S]; T = 0.1, Ω)
    prob = discretize(sys, SpectralDiscretization(Ω, t; L = 21))
    colatitude, _ = nodes(prob.plan)
    hand = surface_problem(prob.surface, 1; diffusion = (0.05,),
        reaction! = (dU, U, ctx, q, t) -> begin
            g = surface_gradient(ctx.surface, ctx.a[1])
            dU[1] .= 0.02 .* cos.(colatitude) .* surface_laplacian(ctx.surface, ctx.a[1]) .+
                0.1 .* (g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) .+
                0.01 .* surface_laplacian(ctx.surface, analyze(ctx.plan, U[1] .^ 3))
        end)
    sol = solve(prob; dt = 0.005)
    @test maxdiff(final(sol, S), reference(prob, hand; dt = 0.005, tf = 0.1)[1]) < 1e-12

    unit = CurvedSurface(cartesian_nodes)
    sys = sphere_system([Dt(Dt(S)) ~ Δ(S)], [u(0, θ, φ) ~ cos(θ), Dt(u(0, θ, φ)) ~ 0], [S]; Ω = unit)
    prob, sol = run("wave unit surface", sys, SpectralDiscretization(unit, t; L = 11); dt = 0.01)
    @test maxdiff(final(sol, S), cos(sqrt(2)) .* cos.(sol[θ]) .* one.(sol[φ]')) < 1e-6

    # a torus of revolution over the flat torus
    ring(p) = ((a, b) = nodes(p); ((2 .+ cos.(b)) .* cos.(a), (2 .+ cos.(b)) .* sin.(a), sin.(b)))
    donut = CurvedSurface(ring; model = T2)
    sys = PDESystem([Dt(U) ~ Δ(U)], [u(0, x, y) ~ sin(x) * cos(y)], [(x, y) ∈ donut, t ∈ Interval(0.0, 0.1)],
        [t, x, y], [U]; name = :donut)
    prob, sol = run("heat donut", sys, SpectralDiscretization(donut, t; n = 32); dt = 0.01)
    hand = surface_problem(prob.surface, 1; diffusion = (1.0,))
    @test maxdiff(final(sol, U), reference(prob, hand; dt = 0.01, tf = 0.1)[1]) < 1e-12
    @test sol(0.1, :, :; dv = U) ≈ final(sol, U) atol = 1e-10
end

@testset "ambient coordinates and model coordinates of surfaces" begin
    Ω = CurvedSurface(p -> radial_embedding(p, blob))
    a, b, z = @variables a b z
    w = u(t, a, b, z)
    sys = PDESystem([Dt(w) ~ Δ(w) + z], [u(0, a, b, z) ~ z], [(a, b, z) ∈ Ω, t ∈ Interval(0.0, 0.1)],
        [t, a, b, z], [w]; name = :amb)
    prob = discretize(sys, SpectralDiscretization(Ω, t; L = 15))
    @test prob.initial[1] == prob.surface.positions[3]
    sol = solve(prob; dt = 0.01)
    @test maxdiff(sol(0.1, nodes(prob.plan)...; dv = w), final(sol, w)) < 1e-3
    @test rejects(() -> sol(0.1, 0.0, 0.0, 1.0), "model domain")

    ring(p) = ((a, b) = nodes(p); ((2 .+ cos.(b)) .* cos.(a), (2 .+ cos.(b)) .* sin.(a), sin.(b)))
    donut = CurvedSurface(ring; model = T2)
    sys = PDESystem([Dt(U) ~ Δ(U) + 0.3 * Dy(U) + 0.1 * Dx(Dx(U))], [u(0, x, y) ~ sin(x) * cos(y)],
        [(x, y) ∈ donut, t ∈ Interval(0.0, 0.1)], [t, x, y], [U]; name = :donut)
    prob = discretize(sys, SpectralDiscretization(donut, t; n = 32))
    hand = surface_problem(prob.surface, 1; diffusion = (1.0,),
        reaction! = (dU, U, ctx, q, t) -> begin
            ds = derivative_symbols(ctx.plan)
            kx = [i - 1 for i in axes(ctx.a[1], 1), j in axes(ctx.a[1], 2)]
            dU[1] .= 0.3 .* synthesize(ctx.plan, ds.∂y .* ctx.a[1]) .-
                0.1 .* synthesize(ctx.plan, kx .^ 2 .* ctx.a[1])
        end)
    @test maxdiff(final(solve(prob; dt = 0.005)), reference(prob, hand; dt = 0.005, tf = 0.1)[1]) < 1e-10
end

@testset "3D torus, coupled linear fields, Float32" begin
    z, = @variables z
    T3 = FlatTorus(2π, 2π, 2π)
    w = u(t, x, y, z)
    Dz = Differential(z)
    sys = PDESystem([Dt(w) ~ Dx(Dx(w)) + Dy(Dy(w)) + Dz(Dz(w)) - Dz(w)], [u(0, x, y, z) ~ sin(x + y + z)],
        [(x, y, z) ∈ T3, t ∈ Interval(0.0, 0.5)], [t, x, y, z], [w]; name = :three)
    prob, sol = run("heat 3D", sys, SpectralDiscretization(T3, t; n = 8); dt = 0.5)
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, w), exp(-1.5) .* [sin(a + b + c - 0.5) for a in sol[x], b in sol[y], c in sol[z]]) < 1e-12
    @test sol(0.5, 0.1, 0.2, 0.3; dv = w) ≈ exp(-1.5) * sin(0.1) atol = 1e-12

    # u + iv decays like heat and rotates
    sys = torus_system([Dt(U) ~ lap2(U) - 2 * V, Dt(V) ~ lap2(V) + 2 * U],
        [u(0, x, y) ~ cos(x), v(0, x, y) ~ 0], [U, V])
    prob, sol = run("coupled linear", sys, SpectralDiscretization(T2, t; n = 8); dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    @test maxdiff(final(sol, U), exp(-1) * cos(2.0) .* cos.(sol[x])) < 1e-12
    @test maxdiff(final(sol, V), exp(-1) * sin(2.0) .* cos.(sol[x])) < 1e-12

    sys = torus_system([Dt(U) ~ 0.01 * lap2(U) + U - U^3], [u(0, x, y) ~ 0.3 * sin(2x) * cos(3y)], [U])
    single = solve(discretize(sys, SpectralDiscretization(T2, t; n = 32, precision = Float32)); dt = 0.05)
    double = solve(discretize(sys, SpectralDiscretization(T2, t; n = 32)); dt = 0.05)
    @test eltype(single[U]) == Float32
    @test maxdiff(final(single, U), final(double, U)) < 1e-5
    gpu = solve(discretize(sys, SpectralDiscretization(T2, t; n = 32, precision = Float32, arraytype = JLArray)); dt = 0.05)
    @test maxdiff(Array(final(gpu, U)), final(single, U)) < 1e-5
end

# Reported, not asserted: core `gradient` and the surface operators allocate.
function bytes_per_call(prob)
    allocations(prob)          # compile
    return allocations(prob)
end

function time_nonlinear(f!, prob)
    p, U = prob.plan, prob.initial
    dU, a = map(zero, U), map(w -> analyze(p, w), U)
    ctx = (; plan = p, a)
    f!(dU, U, ctx, prob.p, 0.0)
    return minimum(@elapsed(f!(dU, U, ctx, prob.p, 0.0)) for _ in 1:200)
end

@testset "costs" begin
    sys = sphere_system([Dt(S) ~ 0.2 * Δ(S) + ∇(S) ⋅ ∇(S)], [u(0, θ, φ) ~ cos(θ)], [S])
    kpz = discretize(sys, SpectralDiscretization(S2, t; L = 63, plan_kwargs = (; threaded = false)))
    Ω = CurvedSurface(p -> radial_embedding(p, blob))
    sys = sphere_system([Dt(S) ~ 0.05 * Δ(S) + S - S^3], [u(0, θ, φ) ~ cos(θ)], [S]; Ω)
    surface = discretize(sys, SpectralDiscretization(Ω, t; L = 63, plan_kwargs = (; threaded = false)))
    @info "allocating paths, bytes per nonlinear! call (L = 63)" KPZ_sphere = bytes_per_call(kpz) AllenCahn_surface = bytes_per_call(surface)

    sys = torus_system([Dt(U) ~ 0.16 * lap2(U) - U * V^2 + 0.035 * (1 - U), Dt(V) ~ 0.08 * lap2(V) + U * V^2 - 0.095 * V],
        [u(0, x, y) ~ 1 - 0.5 * sin(x), v(0, x, y) ~ 0.25 * cos(y)], [U, V])
    prob = discretize(sys, SpectralDiscretization(T2, t; n = 128))
    hand!(dU, (a, b), ctx, q, t) = begin
        dU[1] .= 0.035 .- a .* b .^ 2
        dU[2] .= a .* b .^ 2
        nothing
    end
    generated, written = time_nonlinear(prob.problem.nonlinear!, prob), time_nonlinear(hand!, prob)
    @info "Gray-Scott pointwise kernel" grid = gridsize(prob.plan) generated written ratio = generated / written
    @test generated < 3 * written
end

# An octahedron refined `levels` times with its vertices on the unit sphere.
function octasphere(levels)
    V = [[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    F = [(1, 3, 5), (3, 2, 5), (2, 4, 5), (4, 1, 5), (3, 1, 6), (2, 3, 6), (4, 2, 6), (1, 4, 6)]
    for _ in 1:levels
        middle = Dict{Tuple{Int,Int},Int}()
        mid(i, j) = get!(middle, minmax(i, j)) do
            m = V[i] .+ V[j]
            push!(V, m ./ sqrt(sum(abs2, m)))
            length(V)
        end
        F = reduce(vcat, map(F) do (a, b, c)
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        end)
    end
    return reduce(hcat, V), [f[k] for k in 1:3, f in F]
end

@testset "triangle mesh through the CurvedSurface callback" begin
    V, F = octasphere(4)
    Ω = CurvedSurface(p -> (m = sphere_map(p, V, F; bandlimit = 8); (m.X, m.Y, m.Z)))
    sys = sphere_system([Dt(S) ~ 0.1 * Δ(S)], [u(0, θ, φ) ~ cos(θ)], [S]; Ω)
    prob, sol = run("heat on a mesh", sys, SpectralDiscretization(Ω, t; L = 15); dt = 0.1)
    # The mesh is the unit sphere up to its discretisation and the parameterisation.
    @test surface_area(prob.surface) ≈ 4π rtol = 0.02
    @test maximum(abs, final(sol, S)) ≈ exp(-0.2) rtol = 0.02
end

@testset "PDEBase interface" begin
    disc = SpectralDiscretization(T2, t; n = 16)
    ic = u(0, x, y) ~ sin(x)
    sys = torus_system([Dt(U) ~ lap2(U)], [ic], [U])
    system, tspan = symbolic_discretize(sys, disc)
    @test tspan == (0.0, 1.0)
    @test occursin("d/dt u(t, x, y)", sprint(show, system))
    prob = discretize(sys, disc)
    @test prob.problem isa SpectralProblem
    @test prob.metadata isa SciMLBase.AbstractDiscretizationMetadata{Val(true)}
    @test disc isa PDEBase.AbstractEquationSystemDiscretization
    @test PDEBase.supported_conditions(disc).dirichlet == false
    boundarymap = PDEBase.parsed_boundary_map(sys, disc).boundarymap
    @test length(only(values(boundarymap))[Symbolics.unwrap(t)]) == 1

    # parameters, a coefficient on the time derivative, any side of the equation
    sys = torus_system([2 * Dt(U) - lap2(U) ~ κ * U], [ic], [U], [κ => 0.5])
    sol = solve(discretize(sys, disc); dt = 1.0)
    @test maxdiff(final(sol, U), exp(-0.25) .* sin.(sol[x])) < 1e-12

    # a later initial time
    late = PDESystem([Dt(U) ~ lap2(U)], [u(2, x, y) ~ sin(x)], [(x, y) ∈ T2, t ∈ Interval(2.0, 3.0)], [t, x, y], [U]; name = :late)
    sol = solve(discretize(late, disc); dt = 1.0)
    @test sol.t == [2.0, 3.0]
    @test maxdiff(final(sol, U), exp(-1) .* sin.(sol[x])) < 1e-12

    # Symbolics' Cartesian vector operators are expanded by PDEBase
    lap = Symbolics.Laplacian([x, y])
    sys = torus_system([Dt(U) ~ lap(U)], [ic], [U])
    sol = solve(discretize(sys, disc); dt = 1.0)
    @test maxdiff(final(sol, U), exp(-1) .* sin.(sol[x])) < 1e-12
    donut = CurvedSurface(p -> ((a, b) = nodes(p); ((2 .+ cos.(b)) .* cos.(a), (2 .+ cos.(b)) .* sin.(a), sin.(b))); model = T2)
    sys = PDESystem([Dt(U) ~ lap(U)], [ic], [(x, y) ∈ donut, t ∈ Interval(0.0, 1.0)], [t, x, y], [U]; name = :donut)
    @test rejects(() -> discretize(sys, SpectralDiscretization(donut, t; n = 16)), "are Cartesian")

    @test rejects(() -> discretize(torus_system([Dt(U) ~ lap2(U)], [ic], [U]), SpectralDiscretization(T2; n = 16)), "give a time variable")
    steady = PDESystem(lap2(u(x, y)) ~ sin(x), Equation[], [(x, y) ∈ T2], [x, y], [u(x, y)]; name = :p)
    @test rejects(() -> discretize(steady, disc), "for a steady problem")
    sys = torus_system([Dt(U) + Dt(V) ~ lap2(U), Dt(V) ~ lap2(V)], [ic, v(0, x, y) ~ 0], [U, V])
    @test rejects(() -> discretize(sys, disc), "mass matrices")
    @test rejects(() -> discretize(torus_system([Dt(U) ~ lap2(U)], [ic], [U]), SpectralDiscretization(FlatTorus(1, 1), t; n = 16)), "not the domain")
    one = FlatTorus(2π)
    sys = PDESystem([Dt(u(t, x)) ~ Dx(Dx(u(t, x)))], [u(0, x) ~ sin(x), u(t, 0) ~ 0],
        [x ∈ one, t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)]; name = :bc)
    @test rejects(() -> discretize(sys, SpectralDiscretization(one, t; n = 16)), "closed domain has no boundary")
    for bc in (2 * u(0, x, y) ~ sin(x), Dt(Dt(u(0, x, y))) ~ 0)
        sys = torus_system([Dt(Dt(U)) ~ lap2(U)], [u(0, x, y) ~ 0, Dt(u(0, x, y)) ~ 0, bc], [U])
        @test rejects(() -> discretize(sys, disc), "unsupported initial condition")
    end
end

@testset "SciML interface" begin
    disc = SpectralDiscretization(T2, t; n = 16)
    ic = u(0, x, y) ~ sin(x)
    sys = torus_system([Dt(U) ~ 0.5 * lap2(U) + U - U^3], [ic], [U])
    prob = discretize(sys, disc)
    @test prob isa SciMLBase.AbstractPDEProblem
    @test prob.tspan == (0.0, 1.0) && size(prob.u0, ndims(prob.u0)) == 1
    @test occursin("SpectralPDEProblem", sprint(show, MIME"text/plain"(), prob))

    sol = solve(prob, SpectralETDRK4(); dt = 0.1)
    @test sol isa SciMLBase.PDETimeSeriesSolution
    @test sol.retcode == ReturnCode.Success
    @test SciMLBase.successful_retcode(sol)
    @test sol.t ≈ 0:0.1:1                  # every step is saved by default
    @test size(sol[U]) == (11, length(sol[x]), length(sol[y]))
    @test sol[x] isa Vector && sol[t] === sol.t
    @test sol[U, 11, :, :] == final(sol, U)
    @test rejects(() -> sol[U, end, :, :], "cannot be resolved")
    @test sol[U][end, :, :] == final(sol, U)
    @test length(sol) == 11 && lastindex(sol) == 11
    @test sol.original_sol isa SciMLBase.AbstractODESolution
    @test sol.prob === sol.disc_data.problem
    @test occursin("PDESolution", sprint(show, MIME"text/plain"(), sol))

    # calls: tensor grids, `:`, every dependent variable without `dv`
    xs, ys = range(0, 1; length = 3), range(0, 2; length = 4)
    @test size(sol(1.0, xs, ys; dv = U)) == (3, 4)
    @test size(sol([0.2, 0.9], xs, 0.5; dv = U)) == (2, 3)
    @test sol(1.0, xs, ys; dv = U)[2, 3] ≈ sol(1.0, xs[2], ys[3]; dv = U)
    @test sol(sol.t, :, :; dv = U) ≈ sol[U]
    @test sol(1.0, 0.1, 0.2) == [sol(1.0, 0.1, 0.2; dv = U)]

    # saveat as elsewhere in SciML
    @test solve(prob; dt = 0.1, saveat = 0.25).t == 0:0.25:1
    @test solve(prob; dt = 0.1, saveat = [0.3, 0.7]).t == [0.3, 0.7]
    @test solve(prob; dt = 0.1, save_everystep = false).t == [0.0, 1.0]

    @test solve(prob; dt = 0.1).alg isa SpectralETDRK4K
    integrator = init(prob, SpectralETDRK4(); dt = 0.1)
    @test integrator isa SciMLBase.DEIntegrator
    step!(integrator)
    @test integrator.t ≈ 0.1 && integrator.retcode == ReturnCode.Default
    stepped = solve!(integrator)
    @test stepped.retcode == ReturnCode.Success && stepped[U] == sol[U]
    @test final(solve(prob, SpectralETD1(); dt = 0.001), U) ≈ final(sol, U) rtol = 1e-2

    krogstad = solve(prob, SpectralETDRK4K(); dt = 0.1)
    @test krogstad.retcode == ReturnCode.Success && krogstad.alg isa SpectralETDRK4K
    @test maxdiff(krogstad[U], sol[U]) < 1e-5
    @test krogstad[U] != sol[U]                  # other stages than ETDRK4

    longer = remake(prob; tspan = (0.0, 2.0))
    @test solve(longer; dt = 0.1).t[end] == 2.0
    @test solve(prob; dt = 0.1).t[end] == 1.0

    blow = discretize(torus_system([Dt(U) ~ U^3], [u(0, x, y) ~ 2 + 0 * x], [U]), disc)
    @test solve(blow; dt = 0.1).retcode == ReturnCode.Unstable

    steady = PDESystem(lap2(u(x, y)) ~ sin(x), Equation[], [(x, y) ∈ T2], [x, y], [u(x, y)]; name = :p)
    ssol = solve(discretize(steady, SpectralDiscretization(T2; n = 16)))
    @test ssol isa SciMLBase.PDENoTimeSolution
    @test ssol.retcode == ReturnCode.Success
    @test size(ssol(xs, ys; dv = u(x, y))) == (3, 4)
    @test ssol(:, :; dv = u(x, y)) ≈ ssol[u(x, y)]
end

@testset "OrdinaryDiffEq solves the same problem" begin
    disc = SpectralDiscretization(T2, t; n = 16)
    sys = torus_system([Dt(U) ~ 0.05 * lap2(U) + U - U^3], [u(0, x, y) ~ 0.3 * sin(x) * cos(2y)], [U]; T = 0.5)
    prob = discretize(sys, disc)
    reference = solve(prob, SpectralETDRK4(); dt = 0.01, saveat = 0.25)
    other = solve(prob, OrdinaryDiffEqExponentialRK.ETDRK4(); dt = 0.01, saveat = 0.25)
    @test other isa SciMLBase.PDETimeSeriesSolution && other.retcode == ReturnCode.Success
    @test other.original_sol.prob.f isa SciMLBase.SplitFunction
    @test other.t == reference.t
    @test maxdiff(other[U], reference[U]) < 1e-7

    # second order in time couples the fields: a plain ODEProblem
    wave = torus_system([Dt(Dt(U)) ~ lap2(U) - U^3], [u(0, x, y) ~ 0.3 * cos(x), Dt(u(0, x, y)) ~ 0], [U])
    prob = discretize(wave, disc)
    reference = solve(prob; dt = 0.002, saveat = 0.5)
    other = solve(prob, OrdinaryDiffEqTsit5.Tsit5(); abstol = 1e-10, reltol = 1e-10, saveat = 0.5)
    @test maxdiff(other[U], reference[U]) < 1e-6
    @test maxdiff(other[Dt(U)], reference[Dt(U)]) < 1e-6
end

@testset "hypersphere S^3" begin
    S3 = RoundSphere(3)
    @variables θ1 θ2 x1 x2 x3 x4 w(..)
    W = w(t, θ1, θ2, φ)
    system(rhs, u0; T = 1.0) = PDESystem([Dt(W) ~ rhs], [w(0, θ1, θ2, φ) ~ u0],
        [(θ1, θ2, φ) ∈ S3, t ∈ Interval(0.0, T)], [t, θ1, θ2, φ], [W]; name = :s3)
    disc = SpectralDiscretization(S3, t; L = 7)
    # x4 = cos θ1 has degree 1, λ = -3; x1 x2 has degree 2, λ = -8
    prob, sol = run("heat S^3", system(Δ(W), cos(θ1) + sin(θ1)^2 * sin(θ2)^2 * cos(φ) * sin(φ)), disc; dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    exact(t, a, b, c) = exp(-3t) * cos(a) + exp(-8t) * sin(a)^2 * sin(b)^2 * cos(c) * sin(c)
    points = (0.7, 1.1, 2.0)
    @test sol(1.0, points...; dv = W) ≈ exact(1.0, points...) atol = 1e-12
    A, B, C = sol[θ1], sol[θ2], sol[φ]
    @test maxdiff(final(sol, W), [exact(1.0, a, b, c) for a in A, b in B, c in C]) < 1e-12
    @test size(sol(1.0, [0.3, 0.4], 1.1, [0.0, 1.0, 2.0]; dv = W)) == (2, 3)

    # ∂φ is exact; the polar derivatives go through the gradient, with their scale factors
    sol = solve(discretize(system(Dφ(W), sin(θ1) * sin(θ2) * cos(φ)), disc); dt = 1.0)
    @test sol(1.0, points...; dv = W) ≈ sin(0.7) * sin(1.1) * cos(3.0) atol = 1e-12
    Dθ1, Dθ2 = Differential(θ1), Differential(θ2)
    still(rhs, u0) = (p = discretize(system(Δ(W) + 3W + rhs, u0; T = 0.2), SpectralDiscretization(S3, t; L = 7, oversample = 2));
        s = solve(p; dt = 0.02); maxdiff(final(s, W), selectdim(s[W], 1, 1)))
    @test still(Dθ1(W) + sin(θ1), cos(θ1)) < 1e-10
    @test still(Dθ2(W) + sin(θ1) * sin(θ2), sin(θ1) * cos(θ2)) < 1e-10
    @test still(∇(W) ⋅ ∇(W) - sin(θ1)^2, cos(θ1)) < 1e-10

    # ambient coordinates of R^4, and a steady problem
    a = w(t, x1, x2, x3, x4)
    sys = PDESystem([Dt(a) ~ Δ(a)], [w(0, x1, x2, x3, x4) ~ x1 * x2], [(x1, x2, x3, x4) ∈ S3, t ∈ Interval(0.0, 0.1)],
        [t, x1, x2, x3, x4], [a]; name = :s3)
    sol = solve(discretize(sys, disc); dt = 0.1)
    @test maxdiff(final(sol, a), exp(-0.8) .* sol[x1] .* sol[x2]) < 1e-12
    @test sol(0.1, 0.5, 0.5, 0.5, 0.5; dv = a) ≈ exp(-0.8) / 4 atol = 1e-12
    b = w(θ1, θ2, φ)
    sys = PDESystem(Δ(b) ~ cos(θ1), Equation[], [(θ1, θ2, φ) ∈ S3], [θ1, θ2, φ], [b]; name = :s3)
    sol = solve(discretize(sys, SpectralDiscretization(S3; L = 7)))
    @test sol(0.7, 1.1, 2.0; dv = b) ≈ -cos(0.7) / 3 atol = 1e-12
    @test rejects(() -> CurvedSurface(cartesian_nodes; model = S3), "2-sphere")
end

# `Dt(W) ~ rhs` with initial value `u0`, on coordinates `xs` of `Ω`.
closed_system(Ω, xs, w, rhs, u0; T = 1.0) = PDESystem([Dt(w(t, xs...)) ~ rhs], [w(0, xs...) ~ u0],
    [Tuple(xs) ∈ Ω, t ∈ Interval(0.0, T)], [t; xs], [w(t, xs...)]; name = :closed)
# How far the solution moves from initial data that should be stationary.
function drift(sys, disc, W)
    sol = solve(discretize(sys, disc); dt = 0.02)
    return maxdiff(final(sol, W), selectdim(sol[W], 1, 1))
end

@testset "flat torus in $(length(lengths)) dimensions" for (lengths, n) in (
        ((2π, 3, 4, 5), (6, 8, 6, 10)), ((2π, 3, 4, 5, 7), (6, 4, 6, 4, 8)))
    d = length(lengths)
    @variables x1 x2 x3 x4 x5 w(..)
    xs = [x1, x2, x3, x4, x5][1:d]
    ∂ = Differential.(xs)
    W = w(t, xs...)
    Ω = FlatTorus(lengths...)
    disc = SpectralDiscretization(Ω, t; n)
    # different in every direction, so that a lost or exchanged coordinate shows
    k = [2π * (1 + isodd(j)) / lengths[j] for j in 1:d]
    k[4] = 2π / lengths[4]
    κ, c = [0.01j for j in 1:d], [0.3j for j in 1:d]
    phase = sum(k .* xs)

    linear = sum(κ[j] * ∂[j](∂[j](W)) - c[j] * ∂[j](W) for j in 1:d)
    prob, sol = run("linear $(d)D", closed_system(Ω, xs, w, linear, sin(phase)), disc; dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    decay = exp(-sum(κ .* k .^ 2))
    grid = Iterators.product((sol[xi] for xi in xs)...)
    @test maxdiff(final(sol, W), [decay * sin(sum(k .* (X .- c))) for X in grid]) < 1e-12
    point = 0.1 .* (1:d)
    @test sol(1.0, point...; dv = W) ≈ decay * sin(sum(k .* (point .- c))) atol = 1e-12

    # Σ ∂j² is recognised as Δ, and only the full sum is
    operator(rhs) = only(values(discretize(closed_system(Ω, xs, w, rhs, sin(phase)), disc).exact))
    @test operator(sum(∂[j](∂[j](W)) for j in 1:d)) == Dict((1, zeros(Int, d)...) => 1.0)
    @test length(operator(sum(∂[j](∂[j](W)) for j in 1:d-1))) == d - 1
    @test occursin("∂_$(xs[d])^1", sprint(show, first(symbolic_discretize(closed_system(Ω, xs, w, ∂[d](W), sin(phase)), disc))))

    balance = Δ(W) + sum(abs2, k) * W           # vanishes for the initial data
    still(rhs) = drift(closed_system(Ω, xs, w, balance + rhs, sin(phase); T = 0.2), disc, W)
    @test still(W * ∂[d](W) - k[d] * sin(phase) * cos(phase)) < 1e-10
    @test still(∂[d](W)^2 - k[d]^2 * cos(phase)^2) < 1e-10
    @test still(∇(W) ⋅ ∇(W) - sum(abs2, k) * cos(phase)^2) < 1e-10
    @test still(∂[d](W^2) - 2W * ∂[d](W)) < 1e-10
end

@testset "coordinates from an array variable" begin
    @variables x1 x2 x3 x4 y[1:4] w(..)
    Ω = FlatTorus(2π, 3, 4, 5)
    function solved(xs)
        W = w(t, xs...)
        rhs = 0.1 * Δ(W) - cos(2π * xs[4] / 5) * W * Differential(xs[4])(W) + 0.1 * sin(xs[1])
        prob = discretize(closed_system(Ω, xs, w, rhs, sin(xs[1]) * cos(2π * xs[4] / 5); T = 0.1), SpectralDiscretization(Ω, t; n = 6))
        return prob, final(solve(prob; dt = 0.02))
    end
    (named, a), (entries, b) = solved([x1, x2, x3, x4]), solved(collect(y))
    @test named.oversample == entries.oversample == 2     # the coordinate counts as a degree
    @test maxdiff(a, b) < 1e-12
end

@testset "skew torus" begin
    lattice = 2π .* [1.0 0.5; 0.2 0.9]
    Ω = FlatTorus(lattice)
    disc = SpectralDiscretization(Ω, t; n = (12, 16))
    k = 2π * (lattice' \ [1, 2])
    c = [0.7, -0.3]
    phase = k[1] * x + k[2] * y
    system(rhs; T = 1.0) = closed_system(Ω, [x, y], u, rhs, sin(phase); T)
    prob, sol = run("skew torus", system(0.1 * Dx(Dx(U)) + 0.04 * Dx(Dy(U)) + 0.2 * Dy(Dy(U)) - c[1] * Dx(U) - c[2] * Dy(U)), disc; dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    @test size(sol[x]) == gridsize(prob.plan)
    decay = exp(-0.1 * k[1]^2 - 0.04 * k[1] * k[2] - 0.2 * k[2]^2)
    @test maxdiff(final(sol, U), @.(decay * sin(k[1] * (sol[x] - c[1]) + k[2] * (sol[y] - c[2])))) < 1e-12
    @test sol(1.0, 0.3, 0.4; dv = U) ≈ decay * sin(k[1] * (0.3 - c[1]) + k[2] * (0.4 - c[2])) atol = 1e-12
    rhs = lap2(U) + sum(abs2, k) * U + U * Dy(U) - k[2] * sin(phase) * cos(phase)
    @test drift(system(rhs; T = 0.2), disc, U) < 1e-10
end

@testset "hypersphere S^4" begin
    S4 = RoundSphere(4)
    @variables θ1 θ2 θ3 z1 z2 z3 z4 z5 w(..)
    angles = [θ1, θ2, θ3, φ]
    W = w(t, angles...)
    disc = SpectralDiscretization(S4, t; L = 5)
    ring = sin(θ1) * sin(θ2) * sin(θ3)
    # degree 1 has λ = -4, degree 2 has λ = -10; ∂φ turns the harmonics in φ
    system(rhs, u0; T = 1.0) = closed_system(S4, angles, w, rhs, u0; T)
    prob, sol = run("heat S^4", system(0.1 * Δ(W) - 0.5 * Dφ(W), cos(θ1) + ring^2 * cos(φ) * sin(φ)), disc; dt = 1.0)
    @test prob.problem.nonlinear! === nothing
    exact(a, b, c, f) = exp(-0.4) * cos(a) + exp(-1) * (sin(a) * sin(b) * sin(c))^2 * sin(2f - 1) / 2
    @test maxdiff(final(sol, W), [exact(X...) for X in Iterators.product((sol[a] for a in angles)...)]) < 1e-12
    @test sol(1.0, 0.7, 1.1, 0.4, 2.0; dv = W) ≈ exact(0.7, 1.1, 0.4, 2.0) atol = 1e-12

    still(rhs, u0) = drift(system(Δ(W) + 4W + rhs, u0; T = 0.2), SpectralDiscretization(S4, t; L = 5, oversample = 2), W)
    @test still(Differential(θ3)(W) + ring, sin(θ1) * sin(θ2) * cos(θ3)) < 1e-10
    @test still(W * Dφ(W) + ring^2 * sin(φ) * cos(φ), ring * cos(φ)) < 1e-10
    @test still(∇(W) ⋅ ∇(W) - sin(θ1)^2, cos(θ1)) < 1e-10

    # ambient coordinates of R^5
    zs = [z1, z2, z3, z4, z5]
    a = w(t, zs...)
    sol = solve(discretize(closed_system(S4, zs, w, 0.1 * Δ(a), z1 * z2 + z5), disc); dt = 1.0)
    @test maxdiff(final(sol, a), exp(-1) .* sol[z1] .* sol[z2] .+ exp(-0.4) .* sol[z5]) < 1e-12
end

@testset "user symbols named like placeholders" begin
    @parameters q1 q2
    disc = SpectralDiscretization(T2, t; n = 8)
    sys = torus_system([Dt(U) ~ -q1 * U^2 + 0 * q2 * U], [u(0, x, y) ~ 1 + 0 * x], [U], [q1 => 2.0, q2 => 5.0])
    prob = discretize(sys, disc)
    @test all(isapprox.(final(solve(prob; dt = 0.002), U), 1 / 3; atol = 1e-8))
    # equal systems share their compiled kernels
    @test typeof(discretize(sys, disc).problem.nonlinear!) === typeof(prob.problem.nonlinear!)
end

@testset "live parameters" begin
    @parameters a ν p A
    disc = SpectralDiscretization(T2, t; n = 16)
    wave = sin(x)
    final_of(prob; dt = 1.0) = (s = solve(prob; dt); (s, final(s, U)))

    # linear symbol: the stepper tables follow `p`
    sys = torus_system([Dt(U) ~ ν * lap2(U) + a * U], [u(0, x, y) ~ wave], [U], [ν => 1.0, a => 0.5])
    prob = discretize(sys, disc)
    @test prob.p == [1.0, 0.5] && prob.problem.nonlinear! === nothing
    sol, v = final_of(prob)
    @test maxdiff(v, exp(-0.5) .* sin.(sol[x])) < 1e-12
    other = remake(prob; p = [2.0, 0.0])
    @test maxdiff(final_of(other)[2], exp(-2) .* sin.(sol[x])) < 1e-12
    @test maxdiff(final_of(remake(prob; p = [a => 2.0]))[2], exp(1) .* sin.(sol[x])) < 1e-12
    @test other.exact[(1, 1)][(1, 0, 0)] == 2.0 && prob.p == [1.0, 0.5]

    # nonlinear term, initial condition; nothing is compiled again
    sys = torus_system([Dt(U) ~ -a * U^2], [u(0, x, y) ~ A], [U], [a => 1.0, A => 1.0])
    prob = discretize(sys, disc)
    other = remake(prob; p = [a => 2.0, A => 3.0])
    @test other.problem.nonlinear! === prob.problem.nonlinear!
    @test all(isapprox.(final_of(prob; dt = 0.01)[2], 1 / 2; atol = 1e-8))
    @test all(isapprox.(final_of(other; dt = 0.001)[2], 3 / 7; atol = 1e-8))
    @test other.initial[1][1] == 3.0
    @test allocations(other) == 0
    sol = solve(other, OrdinaryDiffEqTsit5.Tsit5(); abstol = 1e-10, reltol = 1e-10)
    @test all(isapprox.(final(sol, U), 3 / 7; atol = 1e-8))

    # an exponent is compiled in; unknown names and lengths are rejected
    sys = torus_system([Dt(U) ~ -a * U^p], [u(0, x, y) ~ 1 + 0 * x], [U], [a => 1.0, p => 3])
    prob = discretize(sys, disc)
    @test prob.p == [1.0] && prob.oversample == 2
    @test rejects(() -> remake(prob; p = [p => 2.0]), "not a live parameter")
    @test rejects(() -> remake(prob; p = [1.0, 2.0]), "expected 1 parameter")

    # parameterised kernels on an array backend
    sys = torus_system([Dt(U) ~ ν * lap2(U) - a * U^3], [u(0, x, y) ~ A * sin(x)], [U], [ν => 0.1, a => 1.0, A => 1.0])
    changed(T) = remake(discretize(sys, SpectralDiscretization(T2, t; n = 16, arraytype = T)); p = [0.3, 2.0, 0.5])
    @test maxdiff(final_of(changed(Array); dt = 0.01)[2], Array(final_of(changed(JLArray); dt = 0.01)[2])) < 1e-12

    # block symbol (second order), surface, steady
    sys = torus_system([Dt(Dt(U)) ~ a^2 * lap2(U)], [u(0, x, y) ~ wave, Dt(u(0, x, y)) ~ 0], [U], [a => 1.0])
    prob = discretize(sys, disc)
    sol, v = final_of(remake(prob; p = [3.0]))
    @test maxdiff(v, cos(3.0) .* sin.(sol[x])) < 1e-12
    unit = CurvedSurface(q -> radial_embedding(q, (θ, φ) -> 1.0))
    sys = sphere_system([Dt(S) ~ ν * Δ(S) + a * S], [u(0, θ, φ) ~ cos(θ)], [S], [ν => 0.1, a => 0.0]; Ω = unit)
    prob = discretize(sys, SpectralDiscretization(unit, t; L = 15))
    sol = solve(remake(prob; p = [0.2, 0.5]); dt = 0.01)
    @test maxdiff(final(sol, S), exp(0.1) .* cos.(sol[θ]) .* one.(sol[φ]')) < 1e-5
    steady = PDESystem(lap2(u(x, y)) - a * u(x, y) ~ A * sin(x), Equation[], [(x, y) ∈ T2], [x, y], [u(x, y)],
        [a => 1.0, A => 1.0]; name = :p)
    prob = discretize(steady, SpectralDiscretization(T2; n = 16))
    sol = solve(remake(prob; p = [3.0, 2.0]))
    @test maxdiff(sol[u(x, y)], -0.5 .* sin.(sol[x]) .* one.(sol[y]')) < 1e-12
end

@testset "core names are exported as they are" begin
    core = filter(!=(:ModesOnManifoldsCore), names(ModesOnManifoldsCore))
    @test core ⊆ names(ModesOnManifolds)
    @test all(name -> getglobal(ModesOnManifolds, name) === getglobal(ModesOnManifoldsCore, name), core)
end

@testset "no FFTW is loaded" begin
    @test !any(k -> startswith(k.name, "FFTW"), keys(Base.loaded_modules))
    @test SpectralETDRK4() isa SciMLBase.AbstractODEAlgorithm
end

# The other tests have all of ModelingToolkit loaded.
@testset "ModelingToolkitBase is enough" begin
    code = raw"""
    using ModesOnManifolds, ModelingToolkitBase, DomainSets
    using ModelingToolkitBase: t_nounits as t, D_nounits as Dt
    @variables x y u(..)
    U, Ω = u(t, x, y), FlatTorus(2π, 2π)
    @named heat = PDESystem([Dt(U) ~ Δ(U)], [u(0, x, y) ~ sin(x)],
        [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U])
    sol = solve(discretize(heat, SpectralDiscretization(Ω, t; n = 8)); dt = 1.0)
    print(maximum(abs, sol[U][end, :, :] .- exp(-1) .* sin.(sol[x])) < 1e-12)
    """
    project = dirname(Base.active_project())
    @test read(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $code`, String) == "true"
end

@testset "explicit diffusion: default scheme and check at the start" begin
    T1, X = FlatTorus(2π), u(t, x)
    problem(rhs, ps = []; T = 1.0, n = 32) = discretize(PDESystem([Dt(X) ~ rhs], [u(0, x) ~ exp(sin(2x) + cos(x))],
        [x ∈ T1, t ∈ Interval(0.0, T)], [t, x], [X], ps; name = :sys), SpectralDiscretization(T1, t; n))
    fraction = ModesOnManifolds.implicit_fraction
    scheme(prob) = init(prob; dt = 0.1, warn_explicit = false).alg

    # Krogstad's scheme reaches 2e19 and 3e245 here
    for a in (0.7, 0.9)
        prob = problem(div((1 + a * sin(x)) * ∇(X)); T = 50.0, n = 256)
        sol = @test_logs solve(prob; dt = 0.1, save_everystep = false)
        @test sol.alg isa SpectralETDRK4
        mean = sum(selectdim(sol[X], 1, 1)) / length(sol[x])
        @test maxdiff(final(sol, X), mean) < 1e-6
        @test_logs (:warn, Regex("here $(round(1 / (1 + a); digits = 3)) of its largest value.*Use `SpectralETDRK4")) init(prob, SpectralETDRK4K(); dt = 0.1)
    end

    k = 1 + 0.9 * sin(x)
    for rhs in (div(k * ∇(X)), Dx(k * Dx(X)), k * Δ(X), Δ(k * X), 2 * div(k * ∇(X)) + X^2)
        @test fraction(problem(rhs)) ≈ 1 / 1.9
        @test scheme(problem(rhs)) isa SpectralETDRK4
    end
    # not a function of position alone, or not the leading term
    for rhs in (div((1 + X^2) * ∇(X)), Δ(X) + Δ(X^2), div((1 + sin(x) * cos(t)) * ∇(X)), Δ(sin(x) * X) - Δ(Δ(X)))
        @test fraction(problem(rhs)) === nothing
        @test scheme(problem(rhs)) isa SpectralETDRK4
    end
    for rhs in (Δ(X), Δ(X) + sin(x) * Dx(X) - X^3)
        @test fraction(problem(rhs)) === nothing
        @test scheme(problem(rhs)) isa SpectralETDRK4K
    end

    # too small for either scheme; the parameter is live
    prob = problem(div((κ + sin(x)^2) * ∇(X)), [κ => 0.5])
    @test_logs (:warn, r"here 0\.333 of its largest value.*halving") init(prob; dt = 0.1)
    @test_logs init(prob; dt = 0.1, warn_explicit = false)
    @test_logs init(remake(prob; p = [κ => 2.0]); dt = 0.1)

    # directions of a torus are separate, and the metric of a surface counts
    prob = discretize(torus_system([Dt(U) ~ k * Dx(Dx(U)) + 3 * Dy(Dy(U))], [u(0, x, y) ~ 1], [U]), SpectralDiscretization(T2, t; n = 16))
    @test fraction(prob) ≈ 1 / 1.9
    ellipsoid = CurvedSurface(p -> ((a, b, c) = cartesian_nodes(p); (a, b, 1.5 .* c)))
    on_surface(rhs) = discretize(sphere_system([Dt(S) ~ rhs], [u(0, θ, φ) ~ cos(θ)], [S]; Ω = ellipsoid), SpectralDiscretization(ellipsoid, t; L = 15))
    @test scheme(on_surface(Δ(S))) isa SpectralETDRK4K && fraction(on_surface(Δ(S))) === nothing
    prob = on_surface(div((1 + 0.2 * cos(θ)) * ∇(S)))
    c = reference_coefficient(prob.surface)
    @test scheme(prob) isa SpectralETDRK4 && c / 1.2 / prob.surface.bounds[2] <= fraction(prob) + 1e-12 && fraction(prob) < c
end

include("walls.jl")

@testset "README examples" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    function run_example(containing)
        code = only(m[1] for m in eachmatch(r"```julia\n(.*?)```"s, readme) if occursin(containing, m[1]))
        m = Module()
        Core.eval(m, :(using Base))
        include_string(m, code)
        return m
    end
    spots = Core.eval(run_example("@named gs"), :(selectdim(sol[v(t, x, y, z)], 1, length(sol.t))))
    @test maximum(spots) > 0.2 && minimum(spots) < 0.05
    rod = run_example("SolidCylinder(0.5, 2.0)")
    @test Core.eval(rod, :(sol(1.0, 0.2, 0.0, 0.4; dv = U))) ≈ 1 - cos(3) atol = 1e-8
    @test Core.eval(rod, :(warmer(1.0, 0.0, 1.0, 0.0; dv = U) - sol(1.0, 0.0, 1.0, 0.0; dv = U))) > 0.01
end

end

println("\n", rpad("problem", 26), rpad("discretize (s)", 17), rpad("again (s)", 17), "solve (s)")
for (label, a, w, b) in timings
    println(rpad(label, 26), rpad(round(a; digits = 3), 17), rpad(round(w; digits = 4), 17), round(b; digits = 3))
end
# Second pass over one problem, with everything compiled.
let sys = torus_system([Dt(U) ~ 0.01 * lap2(U) + U - U^3], [u(0, x, y) ~ 0.3 * sin(2x) * cos(3y)], [U])
    disc = SpectralDiscretization(T2, t; n = 64)
    discretize(sys, disc)
    a = @elapsed prob = discretize(sys, disc)
    b = @elapsed solve(prob; dt = 0.05)
    println("Allen-Cahn torus, warm: discretize $(round(a; digits = 3)) s, solve (20 steps) $(round(b; digits = 3)) s")
end
