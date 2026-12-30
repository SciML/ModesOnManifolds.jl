using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

module SolidTorusTests

using Test, ModesOnManifolds, LinearAlgebra, Printf
using ModesOnManifolds: ModesOnManifolds as MM
using JLArrays: JLArray

BLAS.set_num_threads(min(4, Threads.nthreads()))   # be modest on shared machines

maxdiff(x, y) = maximum(abs, x .- y)
orders(errs) = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
show_errors(errs) = join((@sprintf("%.1e", e) for e in errs), "  ")
show_orders(errs) = join((@sprintf("%.2f", o) for o in orders(errs)), "  ")

# Squares of the zeros of J_m, by power series in extended precision and bisection.
function besselj(m, x)
    term = (x / 2)^m / factorial(big(m))
    total = term
    for k in 1:120
        term *= -(x / 2)^2 / (k * (k + m))
        total += term
    end
    return total
end
function bessel_squares(m, below)
    found, x, step = Float64[], big"0.5", big"0.1"
    while x^2 < below
        lo, hi = x, x + step
        if sign(besselj(m, lo)) != sign(besselj(m, hi))
            s = sign(besselj(m, lo))
            for _ in 1:80
                mid = (lo + hi) / 2
                sign(besselj(m, mid)) == s ? (lo = mid) : (hi = mid)
            end
            push!(found, lo^2)
        end
        x += step
    end
    return found
end

# a/R0 = 0.38, all scales different from 1.
const A0, R0, KR, C = 0.5, 1.3, 2.0, 3.0
function ring(N, K; Bi, ArrayType = Array, T = Float64, k_φ = KR, major_radius = R0, kw...)
    return plan(SolidTorusDomain(N, K; major_radius, radius = A0, k_r = KR, k_φ, heat_capacity = C, h_side = Bi * KR / A0, kw...), ArrayType, T)
end

function some_coefficients(p)
    a = analyze(p, zero(p.grid))
    host = [k == 1 ? complex(sin(7.0i)) : cis(1.0 * (i + 5k)) for i in axes(a, 1), k in axes(a, 2)]
    return copyto!(a, host)
end

# Wall data for a temperature with the Cartesian gradient ∇T: `side` for Bi > 0, else `flux`.
function normal_derivative(p, ∇T)
    _, θ, φ = nodes(p)
    g = ∇T.(cartesian_nodes(p)...)
    return (cos.(θ) .* (cos.(φ) .* getindex.(g, 1) .+ sin.(φ) .* getindex.(g, 2)) .+ sin.(θ) .* getindex.(g, 3))[end, :, :]
end
function walls(p, T, ∇T)
    flux = KR .* normal_derivative(p, ∇T)
    h, values = p.domain.h_side, T.(cartesian_nodes(p)...)[end, :, :]
    h == 0 && return (; flux)
    return (; side = isinf(h) ? values : values .+ flux ./ h)
end
const WALLS = ("Neumann" => 0.0, "Robin Bi = 0.5" => 0.5, "Dirichlet" => Inf)
remove_mean(p, T) = p.domain.h_side == 0 ? T .- integrate(p, T) / integrate(p, one.(T)) : T

@testset "transform and quadratic form, Bi = $Bi $(nameof(ArrayType))" for (_, Bi) in WALLS, ArrayType in (Array, JLArray)
    # The form has the factor 1/h, which the grid of `oversample = 1` does not integrate exactly.
    p = ring(9, 5; Bi, ArrayType, k_φ = 7.0, oversample = 3)
    a = some_coefficients(p)
    u = synthesize(p, a)
    @test u isa ArrayType
    @test maxdiff(analyze(p, u), a) < 1e-12
    coarse = ring(9, 5; Bi, ArrayType)
    @test maxdiff(analyze(coarse, synthesize(coarse, a)), a) < 1e-12
    @test integrate(p, one.(u)) ≈ 2π^2 * A0^2 * R0
    count = [k == 0 ? 1 : 2 for k in 0:5]'
    @test integrate(p, u .^ 2) ≈ sum(count .* abs2.(Array(a)))
    gr, gθ, gφ = gradient(p, a)
    energy = integrate(p, KR .* (gr .^ 2 .+ gθ .^ 2) .+ 7 .* gφ .^ 2)
    wall = Array(u)[end, :, :]
    area = A0 * R0 * (2π)^2 / length(wall) .* Array(p.h)[end, :, 1]
    @test sum(area .* one.(wall)) ≈ 4π^2 * A0 * R0
    isinf(Bi) ? (@test maximum(abs, wall) < 1e-12) : (energy += p.domain.h_side * sum(area .* wall .^ 2))
    @test energy ≈ -C * sum(count .* Array(laplacian_eigenvalues(p)) .* abs2.(Array(a))) rtol = 1e-11
end

@testset "eigenvalues: Bessel roots at k = 1/2, at any curvature" begin
    # With u = ψ/√h the Dirichlet problem is -Δψ + (k² - 1/4)(ε/h)² ψ = λψ on the flat disc, so
    # for k = 1/2 (fields that change sign after one turn) λ are the squared zeros of J_m.
    println("\nDirichlet ring, k = 1/2, lowest 8 eigenvalues of each parity against squared Bessel zeros, worst relative error")
    zeros_ = [bessel_squares(m, 130) for m in 0:9]
    for ε in (0.1, 0.5, 0.8, 0.9)
        errs = map((12, 16, 20, 24, 28)) do N
            d = SolidTorusDomain(N, 0; major_radius = 1 / ε, radius = 1, h_side = Inf)
            disc = MM._ring_disc(d)
            maximum((1, 2)) do parity
                exact = sort(reduce(vcat, zeros_[parity:end]))[1:8]
                forms = MM._ring_forms(d, disc, parity)
                λ, _ = MM._ring_modes(forms.A .+ (ε / 2)^2 .* forms.B, forms.M; conserved = false)
                maximum(abs.(λ[1:8] ./ exact .- 1))
            end
        end
        @printf("  a/R0 = %.1f  N = 12, 16, 20, 24, 28:  %s\n", ε, show_errors(errs))
        @test errs[end] < 1e-10
    end
end

@testset "eigenvalues: self-convergence only (no exact values)" begin
    println("\nlowest 8 even eigenvalues for k = 0:3, worst relative difference from N = 36 (SELF-convergence)")
    for (name, Bi) in WALLS, ratio in (0.38, 0.8)
        low(N) = laplacian_eigenvalues(ring(N, 3; Bi, major_radius = A0 / ratio))[1:8, :]
        reference = low(36)
        errs = map((12, 16, 20, 24, 28)) do N
            maximum(abs.((low(N) .- reference) ./ min.(reference, -1e-300))[reference .!= 0])
        end
        @printf("  %-15s a/R0 = %.2f  N = 12, 16, 20, 24, 28:  %s\n", name, ratio, show_errors(errs))
        @test errs[end] < 1e-10
        @test count(==(0), laplacian_eigenvalues(ring(12, 3; Bi))) == (Bi == 0)
    end
end

@testset "eigenvalues: thin ring against the flat solid torus" begin
    println("\nthin ring, a/R0 = 0.2, 0.1, 0.05, 0.025: worst relative difference from the flat torus, lowest 6 even modes")
    ratios = (0.2, 0.1, 0.05, 0.025)
    for (name, Bi) in WALLS, fixed_wavelength in (false, true)
        errs = map(ratios) do ε
            k = fixed_wavelength ? round(Int, 0.4 / ε) : 2          # kε = 0.4, or k = 2
            d = SolidTorusDomain(20, k; major_radius = 1 / ε, radius = 1, k_φ = 3, h_side = Bi)
            flat = CylinderDomain(6, 20, k; radius = 1, height = 2π / ε, k_z = 3, h_side = Bi, periodic = true)
            λ = sort(laplacian_eigenvalues(plan(d))[1:6, k + 1]; rev = true)
            μ = sort(vec(laplacian_eigenvalues(plan(flat))[:, 2k, :]); rev = true)
            maximum(abs.(λ ./ filter(!=(0), μ)[1:6] .- 1))
        end
        @printf("  %-15s %-9s %s  orders %s\n", name, fixed_wavelength ? "kε = 0.4" : "k = 2", show_errors(errs), show_orders(errs))
        @test 1.9 < orders(errs)[end] < 2.1
    end
    # For Dirichlet the coefficient is known, from the potential (k² - 1/4)(ε/h)² above.
    ε = 0.01
    λ = -laplacian_eigenvalues(plan(SolidTorusDomain(20, 3; major_radius = 1 / ε, radius = 1, h_side = Inf)))[1, :]
    shift = (λ .- bessel_squares(0, 10)[1]) ./ ε^2
    @printf("  Dirichlet, (λ - j²)/ε² at ε = 0.01 for k = 0:3:  %s   (k² - 1/4 in the limit)\n", join((@sprintf("%.4f", s) for s in shift), "  "))
    @test maxdiff(shift, (0:3) .^ 2 .- 1 / 4) < 5e-3
end

@testset "harmonic functions of space" begin
    # Polynomials are in the discrete space, so a small basis has to give them to round-off.
    polynomials = (
        "X² - Y² + XZ" => ((X, Y, Z) -> X^2 - Y^2 + X * Z, (X, Y, Z) -> (2X + Z, -2Y, X)),
        "Re (X + iY)⁴ + 2Z² - X² - Y²" => ((X, Y, Z) -> real((X + im * Y)^4) + 2Z^2 - X^2 - Y^2,
            (X, Y, Z) -> (real(4 * (X + im * Y)^3) - 2X, real(4im * (X + im * Y)^3) - 2Y, 4Z)),
    )
    println("\nharmonic functions from wall data alone, max errors")
    for (name, (T, ∇T)) in polynomials, (wall, Bi) in WALLS, major_radius in (R0, A0 / 0.9)
        p = ring(5, 4; Bi, major_radius)
        exact = remove_mean(p, T.(cartesian_nodes(p)...))
        err = maxdiff(solve_poisson(p, zero(p.grid); walls(p, T, ∇T)...), exact) / maximum(abs, exact)
        @printf("  %-29s %-15s a/R0 = %.2f  N = 5, K = 4:  %.1e\n", name, wall, A0 / major_radius, err)
        @test err < 1e-11
    end
    # A point charge in the hole of the ring, 0.8 from its axis' centre plane.
    charge(X, Y, Z) = 1 / sqrt(X^2 + (Y - 0.1)^2 + (Z - 0.8)^2)
    ∇charge(X, Y, Z) = -charge(X, Y, Z)^3 .* (X, Y - 0.1, Z - 0.8)
    for (wall, Bi) in WALLS
        errs = map((6, 12, 18, 24, 30)) do N
            p = ring(N, N; Bi)
            maxdiff(solve_poisson(p, zero(p.grid); walls(p, charge, ∇charge)...), remove_mean(p, charge.(cartesian_nodes(p)...)))
        end
        @printf("  point charge, %-15s N = K = 6, 12, 18, 24, 30:  %s\n", wall, show_errors(errs))
        @test errs[end] < 1e-8 && errs[3] < errs[1] / 100
    end
end

# Isotropic: Δ from Cartesian coordinates. Anisotropic: Δ = k_r Δ + (k_φ - k_r) ∂φφ/R².
smooth(X, Y, Z) = exp(0.8X - 0.6Y) * cos(2Z + X)
∇smooth(X, Y, Z) = (exp(0.8X - 0.6Y) * (0.8 * cos(2Z + X) - sin(2Z + X)), -0.6 * smooth(X, Y, Z), -2 * exp(0.8X - 0.6Y) * sin(2Z + X))
Δsmooth(X, Y, Z) = exp(0.8X - 0.6Y) * ((1 - 5) * cos(2Z + X) - 1.6 * sin(2Z + X))
twisted(X, Y, Z) = (X^2 - Y^2) * exp(Z) + X * cos(Z)
∇twisted(X, Y, Z) = (2X * exp(Z) + cos(Z), -2Y * exp(Z), (X^2 - Y^2) * exp(Z) - X * sin(Z))
Δtwisted(X, Y, Z) = (X^2 - Y^2) * exp(Z) - X * cos(Z)
∂φφtwisted(X, Y, Z) = -4 * (X^2 - Y^2) * exp(Z) - X * cos(Z)

@testset "manufactured fields: gradient, evaluate, Poisson" begin
    points = ([R0, 0.0, -1.0, 0.6, 0.9], [0.0, R0, 0.5, -1.1, 0.0], [0.0, 0.2, -0.3, 0.1, 0.0])
    println("\nmanufactured fields, max errors for N = K = 4, 8, 12, 16, 20")
    table = map((4, 8, 12, 16, 20)) do N
        p = ring(N, N; Bi = 0.5)
        x = cartesian_nodes(p)
        _, θ, φ = nodes(p)
        a = analyze(p, smooth.(x...))
        gx, gy, gz = ntuple(i -> getindex.(∇smooth.(x...), i), 3)
        outward = cos.(φ) .* gx .+ sin.(φ) .* gy
        exact = (cos.(θ) .* outward .+ sin.(θ) .* gz, cos.(θ) .* gz .- sin.(θ) .* outward, cos.(φ) .* gy .- sin.(φ) .* gx)
        maximum(maxdiff.(gradient(p, a), exact)), maxdiff(evaluate(p, a, points...), smooth.(points...))
    end
    println("  gradient                        ", show_errors(first.(table)))
    println("  evaluate, centre circle and wall included  ", show_errors(last.(table)))
    @test table[end][1] < 1e-9 && table[end][2] < 1e-11
    for (wall, Bi) in WALLS, (k_φ, shift) in ((KR, 0), (KR, 7), (40.0, 0))
        T, ∇T, name = k_φ == KR ? (smooth, ∇smooth, "isotropic") : (twisted, ∇twisted, "k_φ/k_r = 20")
        errs = map((4, 8, 12, 16, 20)) do N
            p = ring(N, N; Bi, k_φ)
            x = cartesian_nodes(p)
            exact = T.(x...)
            conduction = k_φ == KR ? KR .* Δsmooth.(x...) :
                KR .* Δtwisted.(x...) .+ (k_φ - KR) .* ∂φφtwisted.(x...) ./ (R0 .* p.h) .^ 2
            shift == 0 && (exact = remove_mean(p, exact))
            maxdiff(solve_poisson(p, conduction ./ C .- shift .* T.(x...); shift, walls(p, T, ∇T)...), exact)
        end
        @printf("  Poisson %-15s %-13s shift %d  %s\n", wall, name, shift, show_errors(errs))
        @test errs[end] < 1e-10 && errs[3] < errs[1] / 1e3
    end
    p = ring(6, 4; Bi = 0.0)
    @test_logs (:warn,) solve_poisson(p, zero(p.grid); flux = 1.0)
    # The far side at one temperature: so is the ring.
    for Bi in (0.5, Inf)
        p = ring(6, 4; Bi)
        @test maxdiff(solve_poisson(p, zero(p.grid); side = 2.5), 2.5) < 1e-12
    end
end

@testset "heat" begin
    println("\nheat equation")
    for (wall, Bi) in WALLS
        # The discrete solution is exact in time: any step gives exp(λt) and the same field.
        p = ring(10, 6; Bi)
        a = some_coefficients(p)
        tf = 0.01
        run(n) = solve(solid_torus_problem(p), (synthesize(p, a),), (0.0, tf); dt = tf / n).u[end][1]
        one_step, exact = run(1), synthesize(p, exp.(tf .* laplacian_eigenvalues(p)) .* a)
        @test maxdiff(one_step, exact) < 1e-12 && maxdiff(run(37), exact) < 1e-12
        # A solution of the heat equation in space, with its values on the wall as moving data.
        κ = KR / C
        T(t) = (X, Y, Z) -> exp(-2κ * t) * cos(X + 0.3) * cos(Z) + exp(-κ * t) * sin(Y)
        ∇T(t) = (X, Y, Z) -> (-exp(-2κ * t) * sin(X + 0.3) * cos(Z), exp(-κ * t) * cos(Y), -exp(-2κ * t) * cos(X + 0.3) * sin(Z))
        p = ring(14, 12; Bi)
        data = Bi == 0 ? (; flux = t -> walls(p, T(t), ∇T(t)).flux) : (; side = t -> walls(p, T(t), ∇T(t)).side)
        lift = Bi == 0 ? 0 : wall_lift(p; side = data.side(1.0))
        errs = map((10, 20, 40, 80)) do n
            u = solve(solid_torus_problem(p; data...), (T(0.0).(cartesian_nodes(p)...),), (0.0, 1.0); dt = 1 / n).u[end][1]
            maxdiff(u .+ lift, T(1.0).(cartesian_nodes(p)...))
        end
        @printf("  %-15s solution of space, moving wall data, 10, 20, 40, 80 steps:  %s  orders %s\n", wall, show_errors(errs), show_orders(errs))
        @test errs[end] < 1e-6 && orders(errs)[end] > 2.8
    end
end

@testset "Allen–Cahn, generic stepper" begin
    # c ∂t T = k ΔT + 30 (T - T³) from data with both phases, dealiased.
    println("\nAllen–Cahn in the ring to t = 0.1, max error against 640 steps")
    reaction!(q, T, ctx, _, t) = (q .= 30 .* (T .- T .^ 3))
    # Zero with its gradient on the wall.
    initial(X, Y, Z) = (s = 1 - ((hypot(X, Y) - R0)^2 + Z^2) / A0^2; s^2 * (X + 0.5Y * X - 2Z))
    start(p, ArrayType = Array) = ArrayType(initial.(map(Array, cartesian_nodes(p))...))
    ringk(N, K; Bi, ArrayType = Array) = plan(SolidTorusDomain(N, K; major_radius = R0, radius = A0, k_r = 1, heat_capacity = C, h_side = Bi / A0, oversample = 2), ArrayType)
    run(p, n; u = start(p)) = solve(solid_torus_problem(p; source! = reaction!), (u,), (0.0, 0.1); dt = 0.1 / n).u[end][1]
    points = ([R0, 0.0, -1.0, 0.6, 0.9], [0.0, R0, 0.5, -1.1, 0.0], [0.0, 0.2, -0.3, 0.1, 0.0])
    for (wall, Bi) in WALLS
        p = ringk(12, 12; Bi)
        reference = run(p, 640)
        errs = [maxdiff(run(p, n), reference) for n in (10, 20, 40, 80)]
        @printf("  %-15s 10, 20, 40, 80 steps:  %s  orders %s;  T from %.2f to %.2f\n", wall, show_errors(errs), show_orders(errs), extrema(reference)...)
        values = map(((8, 8), (12, 14), (16, 20), (20, 26), (26, 34))) do (N, K)
            q = ringk(N, K; Bi)
            evaluate(q, analyze(q, run(q, 80)), points...)
        end
        space = [maxdiff(v, values[end]) for v in values[1:4]]
        @printf("  %-15s N = 8, 12, 16, 20 and K = 8, 14, 20, 26 against N = 26, K = 34:  %s\n", "", show_errors(space))
        @test 3.7 < orders(errs)[end] < 4.3
        @test space[end] < 1e-5 && space[end] < space[1] / 1e3
        @test minimum(reference) < -0.5 && maximum(reference) > 0.5
        host, device = ringk(8, 6; Bi), ringk(8, 6; Bi, ArrayType = JLArray)
        @test maxdiff(Array(run(device, 5; u = start(device, JLArray))), run(host, 5)) < 1e-12
    end
end

@testset "wall data on JLArray, Float32, arguments" begin
    for (_, Bi) in WALLS
        host, device = ring(6, 4; Bi), ring(6, 4; Bi, ArrayType = JLArray)
        data = walls(host, smooth, ∇smooth)
        f = KR / C .* Δsmooth.(cartesian_nodes(host)...)
        u = solve_poisson(device, JLArray(f); map(JLArray, data)...)
        @test u isa JLArray && maxdiff(Array(u), solve_poisson(host, f; data...)) < 1e-12
        single = ring(12, 10; Bi, T = Float32)
        v = synthesize(single, some_coefficients(single))
        @test eltype(v) == Float32 && maxdiff(synthesize(single, analyze(single, v)), v) < 1e-3
    end
    @test derivative_symbols(ring(4, 3; Bi = 0.0)).∂φ[2, :] == im .* (0:3)
    @test_throws ArgumentError SolidTorusDomain(4, 4; major_radius = 1, radius = 1)
    @test_throws ArgumentError SolidTorusDomain(4, 4; h_side = -1)
    p = ring(4, 3; Bi = Inf)
    @test_throws ArgumentError wall_load(p; flux = 1.0)
    @test_throws DimensionMismatch wall_load(p; side = zeros(2, 2))
end

@testset "threaded, serial and generic products agree, Bi = $Bi" for (_, Bi) in WALLS
    d = SolidTorusDomain(13, 7; major_radius = R0, radius = A0, h_side = Bi)
    p = plan(d; threaded = false)
    a = some_coefficients(p)
    u, g = synthesize(p, a), gradient(p, a)
    for q in (plan(d; threaded = true), plan(d, JLArray))
        host(x) = Array(x)
        b = copyto!(similar(q.dφ), a)
        @test maxdiff(host(synthesize(q, b)), u) < 1e-12 && maximum(maxdiff.(host.(gradient(q, b)), g)) < 1e-10
        @test maxdiff(host(analyze(q, copyto!(similar(q.grid), u))), a) < 1e-12
    end
end

@testset "timings" begin
    println("\nplan and transforms, 4 BLAS threads")
    for (N, K) in ((16, 16), (32, 32), (48, 32))
        d = SolidTorusDomain(N, K; h_side = 1)
        plan(SolidTorusDomain(4, 4; h_side = 1))
        seconds = @elapsed p = plan(d)
        u = synthesize(p, some_coefficients(p))
        a, v = analyze(p, u), similar(u)
        forward = minimum(@elapsed(analyze!(a, p, u)) for _ in 1:10)
        backward = minimum(@elapsed(synthesize!(v, p, a)) for _ in 1:10)
        @printf("  N = %d K = %d  grid %-14s plan %.2f s, %4.0f MB; analyze %.2f ms, synthesize %.2f ms\n", N, K, gridsize(p), seconds, Base.summarysize(p) / 1e6, 1e3forward, 1e3backward)
        @test maxdiff(v, u) < 1e-11 * maximum(abs, u)
    end
end

end
