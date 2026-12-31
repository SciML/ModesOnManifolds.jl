# SpectralETDRK4K (Krogstad's stages), the default, against SpectralETDRK4 (Cox–Matthews): the same linear
# part, order 4 on every kind of domain, and the orders at Dirichlet walls. The orders of
# SpectralETDRK4 at the same walls are in test_hypersphere.jl.
# `test/test_krogstad.jl --cuda` runs the JLArray cases on CuArray (bench environment).

using Test, ModesOnManifoldsCore, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")
include("testutils.jl")

module KrogstadTests

using Test, ModesOnManifoldsCore, JLArrays, LinearAlgebra, Printf, Random
using ..TestUtils: DeviceArray, maxdiff, orders

const M = ModesOnManifoldsCore

final(prob, U0, T; alg = SpectralETDRK4K(), kw...) = solve(prob, U0, (0.0, T); alg, kw...).u[end]

# Orders from the errors at the end of [0, 1] against the exact solution.
function convergence(name, prob, exact; steps = (8, 16, 32, 64), kw...)
    errors = [maxdiff(final(prob, exact(0.0), 1.0; dt = 1 / k, kw...), exact(1.0)) for k in steps]
    @printf("    %-52s errors %s  orders %s\n", name, join((@sprintf("%.1e", e) for e in errors), " "),
        join((@sprintf("%.2f", o) for o in orders(errors)), " "))
    return orders(errors)
end

# (plan, w, Δw) with a smooth w, and ∂w/∂r = 0 on the wall of a ball.
function smooth_field(name, ArrayType)
    if name === :torus
        p = plan(TorusDomain((2π, 2π), (24, 24)), ArrayType)
        x, y = nodes(p)
        w = cos.(x) .* sin.(y)
        return p, w, -2 .* w
    elseif name === :sphere || name === :S3
        n = name === :sphere ? 2 : 3
        p = plan(name === :sphere ? SphereDomain(8; oversample = 2) : HypersphereDomain(3, 8; oversample = 2), ArrayType)
        x = cartesian_nodes(p)
        w = 2 .* x[1] .* x[2]
        return p, w, -2 * (n + 1) .* w
    end
    d = name === :ball ? 3 : 4
    p = plan(name === :ball ? BallDomain(6; boundary = :neumann, degree = 20) : HyperballDomain(4, 6; boundary = :neumann, degree = 20), ArrayType)
    x, r² = cartesian_nodes(p), nodes(p)[d] .^ 2
    return p, (3 .- r²) .* x[1] ./ 2, -(d + 2) .* x[1] .* one.(r²)
end

@testset "one step against the tableau" begin
    # The step, written as in Hochbruck & Ostermann (2005), eq. (5.16), stage by stage.
    p = plan(TorusDomain((2π,), (32,)))
    x = nodes(p)[1]
    f!(dU, U, ctx, _, t) = (dU[1] .= cos(t) .* U[1] .- U[1] .^ 3 .+ sin.(x .+ t))
    prob = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (0.4 .* λ .+ 2 .* ds.∂x,), nonlinear! = f!)
    for h in (1e-3, 0.1, 3.0)
        u = to_coefficients(p, (0.5 .* sin.(x) .+ 0.3 .* cos.(3 .* x),))
        s = ETDStepper(prob, h; alg = SpectralETDRK4K())
        z = h .* M.linear_part(prob)
        φ(k, c) = getindex.(M.phi_functions.(ComplexF64.(c .* z)), k + 1)
        N(v, t) = copy(M.nonlinear_term!(zero(v), s, v, t))
        N1 = N(u, 0.0)
        N2 = N(φ(0, 0.5) .* u .+ h .* (φ(1, 0.5) ./ 2 .* N1), h / 2)
        N3 = N(φ(0, 0.5) .* u .+ h .* ((φ(1, 0.5) ./ 2 .- φ(2, 0.5)) .* N1 .+ φ(2, 0.5) .* N2), h / 2)
        N4 = N(φ(0, 1) .* u .+ h .* ((φ(1, 1) .- 2 .* φ(2, 1)) .* N1 .+ 2 .* φ(2, 1) .* N3), h)
        expected = φ(0, 1) .* u .+ h .* ((φ(1, 1) .- 3 .* φ(2, 1) .+ 4 .* φ(3, 1)) .* N1 .+
            (2 .* φ(2, 1) .- 4 .* φ(3, 1)) .* (N2 .+ N3) .+ (4 .* φ(3, 1) .- φ(2, 1)) .* N4)
        @test maxdiff(step!(s, copy(u), 0.0), expected) < 1e-13
    end
end

@testset "the default" begin
    p = plan(TorusDomain((2π,), (16,)))
    prob = SpectralProblem(p, 1; symbol = (λ, _, _) -> (0.1 .* λ,), nonlinear! = (dU, U, _, _, t) -> (dU[1] .= U[1] .- U[1] .^ 3 .+ sin(t)))
    start = (cos.(nodes(p)[1]),)
    @test ETDStepper(prob, 0.1).alg isa SpectralETDRK4K
    default = solve(prob, start, (0.0, 1.0); dt = 0.1).u[end]
    @test default == final(prob, start, 1.0; dt = 0.1) != final(prob, start, 1.0; dt = 0.1, alg = SpectralETDRK4())
end

@testset "linear problems, $(nameof(ArrayType))" for ArrayType in (Array, DeviceArray)
    rng = MersenneTwister(3)
    random(p, n) = ntuple(_ -> ArrayType(randn(rng, gridsize(p))), n)
    nothing!(dU, U, ctx, _, t) = nothing
    wave(p, f!) = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ, 0)), nonlinear! = f!)
    torus = plan(TorusDomain((2π, 2π), (16, 16)), ArrayType)
    ball = plan(BallDomain(6), ArrayType)
    for (p, n, problem) in ((torus, 2, wave), (ball, 2, wave), (torus, 6, (p, _) -> maxwell_problem(p; permittivity = 2.0)))
        U0 = random(p, n)
        for h in (0.1, 10.0)
            # Without an explicit part both schemes apply the same exponential.
            other = final(problem(p, nothing), U0, 3h; dt = h, alg = SpectralETDRK4())
            @test final(problem(p, nothing), U0, 3h; dt = h) == other
            n == 2 && @test final(problem(p, nothing!), U0, 3h; dt = h) == other
        end
    end
    # u_tt = Δu + 1 + cos x from rest, exact in one step of any size: block φ functions.
    x = nodes(torus)[1]
    forced!(dU, U, ctx, _, t) = (dU[2] .= 1 .+ cos.(x))
    zeros_ = ntuple(_ -> fill!(similar(x, gridsize(torus)), 0), 2)
    u, v = final(wave(torus, forced!), zeros_, 5.0; dt = 5.0)
    @test maxdiff(u, 25 / 2 .+ (1 - cos(5.0)) .* cos.(x)) < 1e-11
    @test maxdiff(v, 5 .+ sin(5.0) .* cos.(x)) < 1e-11
end

@testset "order 4, $name, $(nameof(ArrayType))" for (name, ArrayType) in (
        (:torus, Array), (:sphere, Array), (:S3, Array), (:ball, Array), (:B4, Array),
        (:torus, DeviceArray), (:sphere, DeviceArray), (:B4, DeviceArray),
    )
    p, w, Δw = smooth_field(name, ArrayType)
    println("  $name, $(nameof(ArrayType))")

    allen(t) = (cos(t) .* w,)
    function allen_cahn!(dU, U, ctx, _, t)
        e, = allen(t)
        dU[1] .= U[1] .- U[1] .^ 3 .- sin(t) .* w .- 0.1 .* cos(t) .* Δw .- e .+ e .^ 3
    end
    prob = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (0.1 .* λ,), nonlinear! = allen_cahn!)
    @test last(convergence("Allen–Cahn", prob, allen)) > 3.85

    # Gray–Scott kinetics at rates of order one, both fields driven.
    F, k, Du, Dv = 0.4, 0.6, 0.16, 0.08
    gray(t) = (0.6 .+ 0.2 .* cos(t) .* w, 0.3 .+ 0.2 .* sin(2t) .* w)
    kinetics(u, v) = (F .* (1 .- u) .- u .* v .^ 2, u .* v .^ 2 .- (F + k) .* v)
    function gray_scott!(dU, U, ctx, _, t)
        now, exact = kinetics(U...), kinetics(gray(t)...)
        dU[1] .= now[1] .- exact[1] .- 0.2 .* sin(t) .* w .- 0.2Du .* cos(t) .* Δw
        dU[2] .= now[2] .- exact[2] .+ 0.4 .* cos(2t) .* w .- 0.2Dv .* sin(2t) .* Δw
    end
    prob = SpectralProblem(p, 2; symbol = (λ, ds, _) -> (Du .* λ, Dv .* λ), nonlinear! = gray_scott!)
    @test last(convergence("Gray–Scott", prob, gray)) > 3.85

    # Block symbol: u_tt = Δu - u³ + s.
    waves(t) = (cos(2t) .* w, -2 .* sin(2t) .* w)
    function cubic!(dU, U, ctx, _, t)
        e = cos(2t) .* w
        dU[2] .= .-U[1] .^ 3 .- 4 .* e .- cos(2t) .* Δw .+ e .^ 3
    end
    prob = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ, 0)), nonlinear! = cubic!)
    @test last(convergence("cubic wave equation", prob, waves)) > 3.85
end

@testset "order 4, Maxwell with variable permittivity, $(nameof(ArrayType))" for ArrayType in (Array, DeviceArray)
    p = plan(TorusDomain((2π, 2π), (48, 48); oversample = 3 // 2), ArrayType)
    x, y = nodes(p)
    ε = 1 .+ 0.4 .* exp.(sin.(x) .* cos.(y))
    phase(t) = x .+ 2 .* y .- t
    exact(t) = (c = cos.(phase(t)); (-0.4 .* ε .* c, 0.2 .* ε .* c, ε .* c, 2 .* c, .-c, c))     # as in test_vector.jl
    function current!(J, ctx, _, t)
        s = sin.(phase(t))
        J[1] .= (0.4 .* ε .- 2) .* s
        J[2] .= (1 .- 0.2 .* ε) .* s
        J[3] .= (5 .- ε) .* s
    end
    prob = maxwell_problem(p; permittivity = ε, current!)
    @test last(convergence("Maxwell, $(nameof(ArrayType))", prob, exact; steps = (10, 20, 40, 80))) > 3.7
end

# The walls of test_hypersphere.jl, "order reduction at Dirichlet walls": u = cos(t) w with an
# explicit term whose wall value varies in time. Returns the plan, w, Δw, r ∂w/∂r and the
# factor of the eigenvalues, which contain the conductivity on the cylinder and the ring.
κ = 0.09
function wall_field(name, ArrayType)
    if name === :cylinder
        p = plan(CylinderDomain(2, 40, 20; height = 2.0, k_r = κ, h_side = Inf), ArrayType)
        r, z, θ = nodes(p)
        c = cos.(π / 2 .* z) .* one.(θ)                  # insulated ends
        g = 0.6 .+ 0.3 .* c
        return p, (1 .- r .^ 2) .* g, -4 .* g .- (1 .- r .^ 2) .* 0.3 * (π / 2)^2 .* c, -2 .* r .^ 2 .* g, 1
    elseif name === :ring
        R = 2.5
        p = plan(SolidTorusDomain(40, 2; major_radius = R, k_r = κ, h_side = Inf), ArrayType)
        r, θ, φ = nodes(p)
        return p, (1 .- r .^ 2) .* one.(θ .+ φ), (-4 .- 2 .* r .* cos.(θ) ./ (R .+ r .* cos.(θ))) .* one.(φ), -2 .* r .^ 2 .* one.(θ .+ φ), 1
    end
    d = name === :ball ? 3 : 4
    p = plan(name === :ball ? BallDomain(4; degree = 40) : HyperballDomain(4, 4; degree = 40), ArrayType)
    x, r² = cartesian_nodes(p), nodes(p)[d] .^ 2
    return p, (1 .- r²) .* (0.6 .+ 0.4 .* r² .+ 0.5 .* x[1]), -0.4d .- 1.6 * (d + 2) .* r² .- (d + 2) .* x[1],
    -0.4 .* r² .- 1.6 .* r² .^ 2 .+ 0.5 .* x[1] .- 1.5 .* r² .* x[1], κ
end

@testset "Dirichlet wall, $name, $(nameof(ArrayType))" for (name, ArrayType) in (
        (:ball, Array), (:B4, Array), (:cylinder, Array), (:ring, Array), (:B4, DeviceArray),
    )
    p, w, Δw, x∇w, diffusion = wall_field(name, ArrayType)
    println("  wall value varying in time, $name, $(nameof(ArrayType))")
    exact(t) = (cos(t) .* w,)
    function reaction!(dU, U, ctx, _, t)
        e, = exact(t)
        dU[1] .= U[1] .- U[1] .^ 3 .- sin(t) .* w .- κ .* cos(t) .* Δw .- e .+ e .^ 3
    end
    symbol(λ, ds, _) = (diffusion .* λ,)
    prob = SpectralProblem(p, 1; symbol, nonlinear! = reaction!)
    @test all(>(3.9), convergence("reaction", prob, exact; steps = (32, 64, 128)))

    # ½ r ∂u/∂r: about 3, against 2.5 for SpectralETDRK4.
    r = nodes(p)[name === :ball ? 3 : name === :B4 ? 4 : 1]
    advection!(dU, U, ctx, _, t) =
        (dU[1] .= 0.5 .* r .* gradient(ctx.plan, ctx.a[1])[1] .- sin(t) .* w .- cos(t) .* (κ .* Δw .+ 0.5 .* x∇w))
    prob = SpectralProblem(p, 1; symbol, nonlinear! = advection!)
    @test all(o -> 2.7 < o < 3.3, convergence("gradient term", prob, exact; steps = (16, 32, 64)))
end

end
