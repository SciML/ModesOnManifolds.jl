using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra, Random
using OrdinaryDiffEq: OrdinaryDiffEq
using OrdinaryDiffEqBDF: OrdinaryDiffEqBDF
using OrdinaryDiffEqExponentialRK: OrdinaryDiffEqExponentialRK
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

maxdiff(x, y) = maximum(abs, x .- y)
final(prob, U0, T; kw...) = solve(prob, U0, (0.0, T); kw...).u[end]
orders(errors) = log2.(errors[1:end-1] ./ errors[2:end])

heat(p, κ) = SpectralProblem(p, 1; symbol = (λ, ds, κ) -> (κ * λ,), params = κ)
wave(p, c) = SpectralProblem(p, 2; symbol = (λ, ds, c) -> ((0, 1), (c^2 * λ, 0)), params = c)

function allen_cahn(p, ε)
    reaction!(dU, U, ctx, ε, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    SpectralProblem(p, 1; symbol = (λ, ds, ε) -> (ε^2 * λ,), nonlinear! = reaction!, params = ε)
end

function gray_scott(p)
    function reaction!(dU, (u, v), ctx, (; F, k), t)
        dU[1] .= F .* (1 .- u) .- u .* v .^ 2
        dU[2] .= u .* v .^ 2 .- (F + k) .* v
    end
    SpectralProblem(p, 2; symbol = (λ, ds, q) -> (q.Du * λ, q.Dv * λ), nonlinear! = reaction!,
        params = (Du = 0.16, Dv = 0.08, F = 0.035, k = 0.06))
end

@testset "φ functions" begin
    for z in (0.0, 1e-12, -1e-3, 0.999, -1.001, 0.7im, -30.0, 100im, -5 + 2im)
        exact = setprecision(BigFloat, 512) do
            w = iszero(z) ? Complex{BigFloat}(big"1e-40") : Complex{BigFloat}(z)
            φ1 = (exp(w) - 1) / w
            φ2 = (φ1 - 1) / w
            ComplexF64.((exp(w), φ1, φ2, (φ2 - big"0.5") / w))
        end
        for (value, reference) in zip(ModesOnManifolds.phi_functions(ComplexF64(z)), exact)
            @test abs(value - reference) <= 1e-13 * abs(reference)
        end
        block = ModesOnManifolds.block_phi_functions(fill(ComplexF64(z), 1, 1))
        @test all(abs(block[k][1] - exact[k]) <= 1e-11 * max(1, abs(exact[k])) for k in 1:4)
    end
    nilpotent = ModesOnManifolds.block_phi_functions(ComplexF64[0 1; 0 0])
    @test nilpotent[1] ≈ [1 1; 0 1]
    @test nilpotent[2] ≈ [1 1/2; 0 1]
    @test nilpotent[4] ≈ [1/6 1/24; 0 1/6]
    # Large non-normal mode of the wave system.
    ω, h = 400.0, 0.3
    E = ModesOnManifolds.block_phi_functions(ComplexF64[0 h; -ω^2*h 0])[1]
    @test maxdiff(E, [cos(ω * h) sin(ω * h)/ω; -ω*sin(ω * h) cos(ω * h)]) < 1e-9
    V = [1 1; im*ω -im*ω]
    block = ModesOnManifolds.block_phi_functions(ComplexF64[0 h; -ω^2*h 0])
    plus, minus = ModesOnManifolds.phi_functions(im * ω * h), ModesOnManifolds.phi_functions(-im * ω * h)
    for k in 1:4
        reference = V * Diagonal([plus[k], minus[k]]) / V
        @test norm(block[k] - reference) <= 1e-10 * norm(reference)
    end
end

@testset "stepper $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p1 = plan(TorusDomain((1.0,), (64,)), ArrayType)
    p2 = plan(TorusDomain((2π, 2π), (32, 32)), ArrayType)
    x, y = nodes(p2)

    @testset "heat is exact" begin
        rng = MersenneTwister(2)
        u0 = ArrayType(randn(rng, 32, 32))
        for alg in (SpectralETD1(), SpectralETDRK4())
            prob = heat(p2, 0.7)
            u = to_coefficients(p2, (u0,))
            exact = exp.(0.7 * 0.2 .* laplacian_eigenvalues(p2)) .* u[:, :, 1]
            step!(ETDStepper(prob, 0.2; alg), u, 0.0)
            @test maxdiff(u[:, :, 1], exact) < 1e-10
        end
    end

    @testset "constant forcing is exact in one step" begin
        source = 1 .+ cos.(x) .+ sin.(2 .* y)
        forced!(dU, U, ctx, params, t) = (dU[1] .= source)
        prob = SpectralProblem(p2, 1; symbol = (λ, ds, q) -> (λ,), nonlinear! = forced!)
        h = 0.3
        exact = h .* 1 .+ (1 - exp(-h)) .* cos.(x) .+ (1 - exp(-4h)) / 4 .* sin.(2 .* y)
        for alg in (SpectralETD1(), SpectralETDRK4())
            @test maxdiff(final(prob, (zero(x),), h; dt = h, alg)[1], exact) < 1e-12
        end
        # Block case; the constant mode is a Jordan block: u = t²/2, v = t.
        push!(dU, U, ctx, params, t) = (dU[2] .= 1 .+ cos.(x))
        forced_wave = SpectralProblem(p2, 2; symbol = (λ, ds, q) -> ((0, 1), (λ, 0)), nonlinear! = push!)
        for alg in (SpectralETD1(), SpectralETDRK4())
            u, v = final(forced_wave, (zero(x), zero(x)), h; dt = h, alg)
            alg isa SpectralETDRK4 && @test maxdiff(u, h^2 / 2 .+ (1 - cos(h)) .* cos.(x)) < 1e-12
            alg isa SpectralETDRK4 && @test maxdiff(v, h .+ sin(h) .* cos.(x)) < 1e-12
        end
    end

    @testset "time-dependent forcing uses the stage times" begin
        forced!(dU, U, ctx, params, t) = (dU[1] .= cos(t))
        prob = SpectralProblem(p2, 1; symbol = (λ, ds, q) -> (λ,), nonlinear! = forced!)
        errors = [maximum(abs, final(prob, (zero(x),), 2.0; dt)[1] .- sin(2.0)) for dt in (0.2, 0.1, 0.05)]
        @test all(>(3.7), orders(errors))
    end

    @testset "stage coefficients in ctx" begin
        diffusion!(dU, U, ctx, κ, t) = (dU[1] .= synthesize(ctx.plan, κ .* laplacian(ctx.plan, ctx.a[1])))
        # Explicit diffusion, so the grid is coarse enough for it to be stable.
        coarse = plan(TorusDomain((2π, 2π), (8, 8)), ArrayType)
        X, Y = nodes(coarse)
        prob = SpectralProblem(coarse, 1; symbol = (λ, ds, κ) -> (0,), nonlinear! = diffusion!, params = 0.5)
        u0 = cos.(X) .+ sin.(2 .* Y)
        exact = exp(-0.5) .* cos.(X) .+ exp(-2.0) .* sin.(2 .* Y)
        errors = [maxdiff(final(prob, (u0,), 1.0; dt)[1], exact) for dt in (0.1, 0.05, 0.025)]
        @test all(>(3.7), orders(errors))
    end

    @testset "Allen-Cahn order" begin
        prob = allen_cahn(p2, 0.3)
        U0 = (0.6 .* sin.(x) .* cos.(y) .+ 0.2 .* cos.(2 .* x),)
        reference = final(prob, U0, 2.0; dt = 0.0025)[1]
        for (alg, expected) in ((SpectralETDRK4(), 4), (SpectralETD1(), 1))
            errors = [maxdiff(final(prob, U0, 2.0; dt, alg)[1], reference) for dt in (0.2, 0.1, 0.05)]
            @info "Allen-Cahn $ArrayType $alg errors=$(repr(errors)) orders=$(repr(orders(errors)))"
            @test all(o -> abs(o - expected) < 0.4, orders(errors))
        end
    end

    @testset "wave: travelling wave and energy" begin
        c = 2.0
        X = nodes(p1)[1]
        u0 = exp.(sin.(2π .* X))
        v0 = -c .* gradient(p1, analyze(p1, u0))[1]
        energy((u, v)) = integrate(p1, v .^ 2 .+ c^2 .* gradient(p1, analyze(p1, u))[1] .^ 2) / 2
        sol = solve(wave(p1, c), (u0, v0), (0.0, 1 / c); dt = 1 / c / 20, saveat = 1 / c / 4)
        @test sol.t ≈ range(0, 1 / c, 5)
        @test maxdiff(sol.u[end][1], u0) < 1e-8
        @test maxdiff(sol.u[end][2], v0) < 1e-8
        @test maxdiff(sol.u[2][1], exp.(sin.(2π .* (X .- 0.25)))) < 1e-8
        @test all(U -> isapprox(energy(U), energy((u0, v0)); rtol = 1e-10), sol.u)
    end

    @testset "advection is a translation" begin
        v = (0.7, -0.4)
        advect = SpectralProblem(p2, 1;
            symbol = (λ, ds, v) -> (-(v[1] .* ds.∂x .+ v[2] .* ds.∂y),), params = v)
        shape(x, y) = exp(cos(x) / 2 + sin(y) / 2)
        T = 3.0
        u = final(advect, (shape.(x, y),), T; dt = 0.5)[1]
        @test maxdiff(u, shape.(x .- v[1] * T, y .- v[2] * T)) < 1e-10
    end

    @testset "Gray-Scott pattern" begin
        p = plan(TorusDomain((64.0, 64.0), (64, 64)), ArrayType)
        X, Y = nodes(p)
        patch = @. (abs(X - 32) < 4) & (abs(Y - 32) < 4)
        noise = ArrayType(0.02 .* rand(MersenneTwister(3), 64, 64))
        U0 = (1 .- 0.5 .* patch, 0.25 .* patch .+ patch .* noise)
        u, v = final(gray_scott(p), U0, 1500.0; dt = 2.0)
        variance(f) = sum(abs2, f .- sum(f) / length(f)) / length(f)
        @info "Gray-Scott $ArrayType variance of v: $(variance(U0[2])) -> $(variance(v))"
        @test all(isfinite, u) && all(isfinite, v)
        @test variance(v) > 3 * variance(U0[2])
    end

    @testset "symbol errors" begin
        @test_throws DimensionMismatch ETDStepper(SpectralProblem(p2, 2; symbol = (λ, ds, q) -> (λ,)), 0.1)
        @test_throws ArgumentError ETDStepper(SpectralProblem(p2, 1; symbol = (λ, ds, q) -> λ), 0.1)
        # A Matrix is accepted as a block symbol as well as nested tuples.
        M = SpectralProblem(p2, 2; symbol = (λ, ds, q) -> Any[0 1; 0 0])
        u, v = final(M, (zero(x), cos.(x)), 1.0; dt = 1.0)
        @test maxdiff(u, cos.(x)) < 1e-12
    end

    @testset "Float32" begin
        p = plan(TorusDomain((2π, 2π), (32, 32)), ArrayType, Float32)
        X, Y = nodes(p)
        u = to_coefficients(p, (cos.(X),))
        stepper = ETDStepper(allen_cahn(p, 0.3f0), 0.1f0)
        step!(stepper, u, 0.0f0)
        @test eltype(u) == ComplexF32 && all(isfinite, u)
        w = to_coefficients(p, (cos.(X), zero(X)))
        step!(ETDStepper(wave(p, 1.0f0), 0.1f0), w, 0.0f0)
        @test maxdiff(to_grid(p, w)[1], cos(0.1f0) .* cos.(X)) < 1e-4
    end
end

@testset "split_ode_problem with OrdinaryDiffEq solvers" begin
    p = plan(TorusDomain((2π, 2π), (16, 16)))
    x, y = nodes(p)
    prob = allen_cahn(p, 0.3)
    U0 = (0.6 .* sin.(x) .* cos.(y),)
    reference = final(prob, U0, 1.0; dt = 0.005)[1]
    split = split_ode_problem(prob, U0, (0.0, 1.0))
    sol = OrdinaryDiffEq.solve(split, OrdinaryDiffEqBDF.SBDF2(); dt = 0.01, adaptive = false, save_everystep = false)
    u = synthesize(p, reshape(sol.u[end], coeffsize(p)))
    @test maxdiff(u, reference) < 1e-3
    # OrdinaryDiffEq's own ETDRK4 keeps the DiagonalOperator diagonal and is the same scheme.
    integrator = OrdinaryDiffEq.init(split, OrdinaryDiffEqExponentialRK.ETDRK4(); dt = 0.005, adaptive = false, save_everystep = false)
    @test all(op -> op isa Diagonal, integrator.cache.ops)
    OrdinaryDiffEq.solve!(integrator)
    @test maxdiff(synthesize(p, reshape(integrator.u, coeffsize(p))), reference) < 1e-12
    @test_throws ArgumentError split_ode_problem(wave(p, 1.0), (x, y), (0.0, 1.0))
end
