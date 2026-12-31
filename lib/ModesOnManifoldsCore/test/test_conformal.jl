using Test, ModesOnManifoldsCore, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")
include("testutils.jl")

module ConformalTests

using Test, ModesOnManifoldsCore, JLArrays
using ..TestUtils: final, maxdiff

sphere(L, ArrayType = Array; oversample = 2) = plan(SphereDomain(L; oversample), ArrayType)

# Spherical harmonics of the embedding coordinates, so they are exact
# eigenfunctions of the round unit sphere however it is parameterised.
Y2(X, Y, Z) = X .* Y .+ (3 .* Z .^ 2 .- 1) ./ 4
Y3(X, Y, Z) = (5 .* Z .^ 3 .- 3 .* Z) ./ 2 .+ X .* Z .* Y
exact_u(P, t = 0.0, κ = 1.0) = exp(-6κ * t) .* Y2(P...) .+ exp(-12κ * t) .* Y3(P...)
exact_f(P) = -6 .* Y2(P...) .- 12 .* Y3(P...)      # Δ of exact_u(P)

# Errors of Laplacian, Poisson and heat against the exact solutions.
function errors(S; κ = 0.1, T = 0.5, dt = 0.01)
    P, p = S.positions, S.plan
    u0 = exact_u(P)
    lap = maxdiff(surface_laplacian(S, analyze(p, u0)), exact_f(P))
    solution = surface_poisson(S, exact_f(P))
    heat = surface_problem(S, 1; diffusion = (κ,))
    etd = maxdiff(final(heat, (u0,), T; dt)[1], exact_u(P, T, κ))
    return (; lap, poisson = maxdiff(solution.u, u0), heat = etd, iterations = solution.iterations)
end

function stretched(p; a = 0.2, b = 0.5)
    θ, φ = nodes(p)
    θ′ = θ .+ a .* sin.(2 .* θ)
    φ′ = φ .+ b .* cos.(θ)
    return sin.(θ′) .* cos.(φ′), sin.(θ′) .* sin.(φ′), cos.(θ′) .* one.(φ′)
end

bump(x, y, z) = 0.25 * (x^3 - 3x * y^2) + 0.3 * y * z + 0.2 * z^3
∇bump(x, y, z) = (0.75 * (x^2 - y^2), -1.5x * y + 0.3z, 0.3y + 0.6z^2)
radius(θ, φ) = 1 + bump(sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ))
blob(p) = ParametricSurface(p, radial_embedding(p, radius)...)

# Area element of r(n) n over the unit sphere: r sqrt(r² + |∇_s r|²).
function blob_density(x, y, z)
    r, g = 1 + bump(x, y, z), ∇bump(x, y, z)
    radial = g[1] * x + g[2] * y + g[3] * z
    return r * sqrt(r^2 + sum(abs2, g) - radial^2)
end

@testset "identity and radius $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = sphere(12, ArrayType)
    x, y, z = cartesian_nodes(p)
    a = analyze(p, exact_u((x, y, z)))
    model = synthesize(p, laplacian(p, a))
    g = gradient(p, a)
    for tol in (nothing, -1)          # conformal and general formula
        S = ParametricSurface(p, x, y, z; conformal_tol = tol)
        @test S.conformal == (tol === nothing)
        @test conformality_defect(S) < 1e-10
        @test maxdiff(area_factor(S), 1) < 1e-10
        @test surface_area(S) ≈ 4π
        @test maximum(abs, S.normal[1] .- x) < 1e-10
        @test maxdiff(surface_laplacian(S, a), model) < 1e-9
        V = surface_gradient(S, a)
        @test maxdiff(V[1] .^ 2 .+ V[2] .^ 2 .+ V[3] .^ 2, g[1] .^ 2 .+ g[2] .^ 2) < 1e-9
        @test maxdiff(surface_divergence(S, V), model) < 1e-9
        @test maxdiff(surface_poisson(S, exact_f((x, y, z))).u, exact_u((x, y, z))) < 1e-10
    end
    R = 2.5
    for tol in (nothing, -1)
        S = ParametricSurface(p, R .* x, R .* y, R .* z; conformal_tol = tol)
        @test surface_area(S) ≈ 4π * R^2
        @test maxdiff(surface_laplacian(S, a), model ./ R^2) < 1e-9
        @test maxdiff(surface_poisson(S, exact_f((x, y, z)) ./ R^2).u, exact_u((x, y, z))) < 1e-10
        @test reference_coefficient(S) ≈ 1 / R^2
    end
end

# The split heat solve loses accuracy with area contrast (e^{4s}), hence the smaller dt.
@testset "Möbius-warped sphere, strength $s" for (s, Ls, dt) in ((0.5, (8, 16, 32), 0.01), (1.5, (32, 64, 96), 5e-4))
    results = map(Ls) do L
        p = sphere(L)
        S = ParametricSurface(p, mobius_embedding(p; strength = s, axis = (1, 2, 2))...)
        e = errors(S; dt)
        area = abs(surface_area(S) - 4π)
        @info "Möbius s=$s L=$L conformal=$(S.conformal)" conformality_defect(S) area e.lap e.poisson e.heat e.iterations
        (; e..., S.conformal, area, defect = conformality_defect(S))
    end
    last_ = results[end]
    @test last_.conformal && last_.iterations == 0
    @test last_.defect < 1e-8
    @test last_.area < 1e-9
    @test last_.lap < 1e-6
    @test last_.poisson < 1e-8
    @test last_.heat < 1e-6
    @test results[2].poisson < results[1].poisson / 10
end

@testset "non-conformal reparameterisation" begin
    results = map((12, 24, 48)) do L
        S = ParametricSurface(sphere(L), stretched(sphere(L))...)
        e = errors(S)
        @info "stretched L=$L" conformality_defect(S) e.lap e.poisson e.heat e.iterations
        @test !S.conformal
        @test surface_area(S) ≈ 4π rtol = 1e-3
        e
    end
    @test results[end].lap < 1e-7
    @test results[end].poisson < 1e-9
    @test results[end].heat < 1e-6
    @test results[2].lap < results[1].lap / 10

    S = ParametricSurface(sphere(32), stretched(sphere(32))...)
    P = S.positions
    imex = [maxdiff(surface_imex(S, (exact_u(P),), (0.0, 0.5); dt, diffusion = (0.1,)).u[1], exact_u(P, 0.5, 0.1))
            for dt in (0.05, 0.025, 0.0125)]
    orders = log2.(imex[1:end-1] ./ imex[2:end])
    @info "SBDF2 heat on stretched sphere" imex orders
    @test all(>(1.8), orders)
end

@testset "non-conformal, $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = sphere(12, ArrayType)
    S = ParametricSurface(p, stretched(p; a = 0.1, b = 0.2)...)
    host = sphere(12)
    reference = errors(ParametricSurface(host, stretched(host; a = 0.1, b = 0.2)...); dt = 0.05)
    e = errors(S; dt = 0.05)
    @test e.lap ≈ reference.lap rtol = 1e-4
    @test e.poisson < 1e-3 && e.heat < 1e-3
    u = surface_imex(S, (exact_u(S.positions),), (0.0, 0.1); dt = 0.05, diffusion = (0.1,)).u[1]
    @test u isa ArrayType && all(isfinite, u)
    w = surface_second_order(S, u, zero(u), (0.0, 0.1); dt = 0.05, diffusion = 0.5).u
    @test w isa ArrayType && all(isfinite, w)

    M = ParametricSurface(p, mobius_embedding(p; strength = 0.1)...; conformal_tol = Inf)
    @test maxdiff(surface_poisson(M, exact_f(M.positions) .- surface_mean(M, exact_f(M.positions))).u,
        exact_u(M.positions) .- surface_mean(M, exact_u(M.positions))) < 1e-6
    @test surface_area(blob(p)) ≈ surface_area(blob(host))
end

@testset "wave on the Möbius sphere" begin
    S = ParametricSurface(sphere(24), mobius_embedding(sphere(24); strength = 0.5)...)
    u0, c, T = Y2(S.positions...), 0.7, 2.0
    wave = surface_problem(S, 2; diffusion = [0 0; c^2 0], linear = [0 1; 0 0])
    errs = [maxdiff(final(wave, (u0, zero(u0)), T; dt)[1], cos(sqrt(6) * c * T) .* u0) for dt in (0.02, 0.01)]
    @info "wave errors" errs
    @test errs[2] < 1e-5
end

@testset "implicit second order: exact solution and energy" begin
    S = ParametricSurface(sphere(24), stretched(sphere(24))...)
    u0, c, T = Y2(S.positions...), 0.7, 2.0
    runs = [surface_second_order(S, u0, zero(u0), (0.0, T); dt, diffusion = c^2) for dt in (0.04, 0.02, 0.01)]
    errs = [maxdiff(r.u, cos(sqrt(6) * c * T) .* u0) for r in runs]
    orders = log2.(errs[1:end-1] ./ errs[2:end])
    @info "implicit midpoint wave" errs orders [r.iterations for r in runs]
    @test all(o -> abs(o - 2) < 0.1, orders)

    # A step of 20/ω_max: inaccurate, but bounded and energy conserving.
    energy(u, v) = (g = surface_gradient(S, analyze(S.plan, u));
        surface_integrate(S, v .^ 2 .+ c^2 .* (g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2)) / 2)
    X, Y, Z = S.positions
    w0 = exp.(X .+ Y .* Z)
    long = surface_second_order(S, w0, zero(w0), (0.0, 100.0); dt = 1.0, diffusion = c^2)
    drift = abs(energy(long.u, long.v) / energy(w0, zero(w0)) - 1)
    @info "implicit midpoint energy drift at dt = 1" drift long.iterations
    @test drift < 1e-6

    forced!(dU, U, ctx, params, t) = (dU[1] .= -U[1])
    r = surface_second_order(S, u0, zero(u0), (0.0, T); dt = 0.01, diffusion = c^2, reaction! = forced!)
    @test maxdiff(r.u, cos(sqrt(6 * c^2 + 1) * T) .* u0) < 1e-3
end

@testset "splitting stability threshold" begin
    S = ParametricSurface(sphere(16), mobius_embedding(sphere(16); strength = 0.75)...; conformal_tol = Inf)
    u0 = exp.(S.positions[1] .+ S.positions[2] .* S.positions[3])
    run(c, alg) = maximum(abs, final(surface_problem(S, 1; diffusion = (1.0,), c), (u0,), 20.0; dt = 0.5, alg)[1])
    # The remainder is -ρ c Δ_0 with ρ >= 1 - S.bounds[2] / c. On stiff modes a step multiplies by 2ρ⁴ - ρ² with
    # SpectralETDRK4 and by 4ρ⁴ - 2ρ³ - ρ² with SpectralETDRK4K: at most 1 for ρ >= -1 and for ρ >= -0.676.
    midway = (S.bounds[1] + S.bounds[2]) / 2
    @test midway < 0.55 * S.bounds[2] && reference_coefficient(S) ≈ 0.65 * S.bounds[2]
    for alg in (SpectralETDRK4(), SpectralETDRK4K())
        @test run(reference_coefficient(S), alg) <= maximum(u0)
        @test !(run(S.bounds[2] / 4, alg) <= 1e3)
    end
    @test run(midway, SpectralETDRK4()) <= maximum(u0)
    @test !(run(midway, SpectralETDRK4K()) <= 1e3)
end

@testset "ellipsoid and blob area" begin
    axes = (1.0, 1.4, 0.7)
    ellipsoid(θ, φ) = 1 / hypot(sin(θ) * cos(φ) / axes[1], sin(θ) * sin(φ) / axes[2], cos(θ) / axes[3])
    fine = sphere(96)
    θ, φ = nodes(fine)
    a, b, c = axes
    density = @. sqrt((b * c * sin(θ) * cos(φ))^2 + (a * c * sin(θ) * sin(φ))^2 + (a * b * cos(θ))^2)
    reference = integrate(fine, density)
    errs = [abs(surface_area(ParametricSurface(sphere(L), radial_embedding(sphere(L), ellipsoid)...)) - reference) for L in (16, 32, 64)]
    @info "ellipsoid area" reference errs
    @test errs[3] < 1e-8 && errs[3] < errs[1]

    reference = integrate(fine, blob_density.(cartesian_nodes(fine)...))
    errs = [abs(surface_area(blob(sphere(L))) - reference) for L in (8, 16, 32)]
    @info "blob area" reference errs
    @test errs[3] < 1e-8
end

@testset "heat self-convergence, $name" for (name, r) in
        (("blob", radius), ("ellipsoid", (θ, φ) -> 1 / hypot(sin(θ) * cos(φ), sin(θ) * sin(φ) / 1.4, cos(θ) / 0.7)))
    # No closed form: compare at fixed points against the finest run.
    points = ([0.3, 1.1, 1.9, 2.6], [0.4, 2.0, 3.9, 5.5])
    values = map((16, 24, 32, 48)) do L
        S = ParametricSurface(sphere(L), radial_embedding(sphere(L), r)...)
        X, Y, Z = S.positions
        u = final(surface_problem(S, 1; diffusion = (0.2,)), (sin.(3 .* X) .+ Y .* Z,), 0.3; dt = 0.01)[1]
        evaluate(S.plan, analyze(S.plan, u), points...)
    end
    errs = [maxdiff(v, values[end]) for v in values[1:end-1]]
    @info "$name heat self-convergence L=16,24,32 against 48: $(repr(errs))"
    @test errs[3] < errs[1] / 10
    @test errs[3] < 1e-6
end

@testset "blob conservation" begin
    S = blob(sphere(24))
    X, Y, Z = S.positions
    u0 = 1 .+ sin.(3 .* X) .+ Y .* Z
    mass0 = surface_integrate(S, u0)
    imex = surface_imex(S, (u0,), (0.0, 1.0); dt = 0.05, diffusion = (0.2,))
    drift = abs(surface_integrate(S, imex.u[1]) - mass0) / abs(mass0)
    heat = surface_problem(S, 1; diffusion = (0.2,))
    etd = [abs(surface_integrate(S, final(heat, (u0,), 1.0; dt)[1]) - mass0) / abs(mass0) for dt in (0.1, 0.05, 0.025)]
    @info "relative mass drift sbdf2=$(repr(drift)) etdrk4(dt=0.1,0.05,0.025)=$(repr(etd)) iterations=$(imex.iterations)"
    @test drift < 1e-11
    # The split scheme conserves only to its time-stepping error.
    @test etd[3] < etd[1] / 4 && etd[3] < 1e-4
end

@testset "Allen-Cahn and Gray-Scott on the blob" begin
    S = blob(sphere(32))
    X, Y, Z = S.positions
    reaction!(dU, U, ctx, ε, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    ε = 0.1
    allen = surface_problem(S, 1; diffusion = (ε^2,), reaction!, params = ε)
    u0 = 0.3 .* sin.(4 .* X) .* cos.(3 .* Y) .+ 0.2 .* Z
    energy(u) = (g = surface_gradient(S, analyze(S.plan, u));
        surface_integrate(S, ε^2 / 2 .* (g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) .+ (1 .- u .^ 2) .^ 2 ./ 4))
    sol = solve(allen, (u0,), (0.0, 10.0); dt = 0.1, saveat = 1.0)
    energies = [energy(U[1]) for U in sol.u]
    @info "Allen-Cahn energy" energies
    @test all(diff(energies) .< 0)
    @test maximum(abs, sol.u[end][1]) < 1.1

    function gray_scott!(dU, (u, v), ctx, (; F, k), t)
        dU[1] .= F .* (1 .- u) .- u .* v .^ 2
        dU[2] .= u .* v .^ 2 .- (F + k) .* v
    end
    gs = surface_problem(S, 2; diffusion = (4e-4, 2e-4), reaction! = gray_scott!, params = (F = 0.035, k = 0.06))
    patch = @. exp(-4 * ((X - 0.9)^2 + Y^2 + (Z - 0.3)^2))
    u, v = final(gs, (1 .- 0.5 .* patch, 0.5 .* patch), 2000.0; dt = 1.0)
    @info "Gray-Scott" extrema(u) extrema(v) surface_mean(S, v)
    @test all(isfinite, u) && all(isfinite, v)
    @test -0.05 < minimum(v) && maximum(v) < 1
    @test maximum(v) - minimum(v) > 0.1
end

@testset "surface_imex with a reaction" begin
    S = blob(sphere(24))
    X, Y, Z = S.positions
    reaction!(dU, U, ctx, params, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    u0 = 0.3 .* sin.(2 .* X) .+ 0.2 .* Z
    reference = final(surface_problem(S, 1; diffusion = (0.05,), reaction!), (u0,), 1.0; dt = 0.002)[1]
    errs = [maxdiff(surface_imex(S, (u0,), (0.0, 1.0); dt, diffusion = (0.05,), reaction!).u[1], reference)
            for dt in (0.05, 0.025, 0.0125)]
    orders = log2.(errs[1:end-1] ./ errs[2:end])
    @info "SBDF2 Allen-Cahn against split ETDRK4 errs=$(repr(errs)) orders=$(repr(orders))"
    @test all(>(1.8), orders)
end

@testset "Float32 plan, Float64 embedding $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = plan(SphereDomain(12; oversample = 2), ArrayType, Float32)
    host = sphere(12)
    S = ParametricSurface(p, radial_embedding(host, radius)...)
    @test eltype(area_factor(S)) == Float32 && S.positions[1] isa ArrayType{Float32}
    @test surface_area(S) ≈ surface_area(blob(host)) rtol = 1e-5
    X, Y, Z = S.positions
    u = final(surface_problem(S, 1; diffusion = (0.2f0,)), (X .* Y .+ Z,), 0.1f0; dt = 0.05f0)[1]
    @test eltype(u) == Float32 && all(isfinite, u)
    s = surface_poisson(S, Z .- surface_mean(S, Z))
    @test eltype(s.u) == Float32 && s.iterations < 100
end

@testset "torus model domain" begin
    p = plan(TorusDomain((2π, 2π), (64, 64); oversample = 3 // 2))
    θ, φ = nodes(p)
    R, r = 2.0, 0.7
    S = ParametricSurface(p, (R .+ r .* cos.(θ)) .* cos.(φ), (R .+ r .* cos.(θ)) .* sin.(φ), r .* sin.(θ))
    @test !S.conformal
    @test surface_area(S) ≈ 4π^2 * R * r
    # u = sin θ: Δ_g u = (1/(r (R + r cos θ))) ∂θ((R + r cos θ)/r ∂θ u).
    exact = @. -(R * sin(θ) + 2r * sin(θ) * cos(θ)) / (r^2 * (R + r * cos(θ)))
    @test maxdiff(surface_laplacian(S, analyze(p, sin.(θ))), exact) < 1e-8
    u = sin.(θ) .+ cos.(φ)
    f = surface_laplacian(S, analyze(p, u))
    solution = surface_poisson(S, f)
    @info "torus Poisson" solution.iterations
    @test maxdiff(solution.u, u .- surface_mean(S, u)) < 1e-8
end

end # module
