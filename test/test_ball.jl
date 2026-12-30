using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")


module BallTests

using Test, ModesOnManifolds, JLArrays, LinearAlgebra, Printf

maxdiff(x, y) = maximum(abs, x .- y)
ball(L, boundary = :dirichlet; ArrayType = Array, T = Float64, kw...) =
    plan(BallDomain(L; boundary, kw...), ArrayType, T)
final(prob, U0, T; kw...) = solve(prob, U0, (0.0, T); kw...).u[end]
orders(errs) = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]

# Spherical Bessel functions by upward recurrence, in extended precision because
# the recurrence loses digits below the turning point. Independent of src/ball.jl.
function sphericalbessel(l, x)
    x = big(x)
    previous, current = sin(x) / x, sin(x) / x^2 - cos(x) / x
    l == 0 && return previous
    for n in 1:(l - 1)
        previous, current = current, (2n + 1) / x * current - previous
    end
    return current
end
dsphericalbessel(l, x) = l / big(x) * sphericalbessel(l, x) - sphericalbessel(l + 1, x)

# First `count` positive roots of f by scanning and bisection.
function roots(f, count)
    found, x, step = BigFloat[], big"0.3", big"0.05"
    while length(found) < count
        lo, hi = x, x + step
        if sign(f(lo)) != sign(f(hi))
            for _ in 1:100
                mid = (lo + hi) / 2
                sign(f(mid)) == sign(f(lo)) ? (lo = mid) : (hi = mid)
            end
            push!(found, lo)
        end
        x += step
    end
    return found
end

wall_function(l, α) = isinf(α) ? x -> sphericalbessel(l, x) : x -> x * dsphericalbessel(l, x) + α * sphericalbessel(l, x)

# Smooth fields with exact derivatives.
smooth(x, y, z) = exp(x) * cos(2y + z)
∇smooth(x, y, z) = (exp(x) * cos(2y + z), -2exp(x) * sin(2y + z), -exp(x) * sin(2y + z))
Δsmooth(x, y, z) = -4 * smooth(x, y, z)

# Real solid harmonics of degree 1, 2, 3 and their radial profiles.
Y2(x, y, z) = x * y + (2z^2 - x^2 - y^2) / 4
Y3(x, y, z) = x * y * z + (2z^3 - 3z * (x^2 + y^2)) / 2

function to_frame(p, v)
    θ, φ, r = nodes(p)
    x, y, z = v
    return (sin.(θ) .* (cos.(φ) .* x .+ sin.(φ) .* y) .+ cos.(θ) .* z,
        cos.(θ) .* (cos.(φ) .* x .+ sin.(φ) .* y) .- sin.(θ) .* z,
        cos.(φ) .* y .- sin.(φ) .* x)
end

# Mode l of the ball with wavenumber k: j_l(k r)/r^l times a solid harmonic.
function bessel_mode(p, l, k)
    x, y, z = cartesian_nodes(p)
    r = nodes(p)[3]
    solid = l == 0 ? one.(x) : l == 2 ? Y2.(x, y, z) : Y3.(x, y, z)
    return Float64.(sphericalbessel.(l, k .* r) ./ big.(r) .^ l) .* solid
end

@testset "transform and derivatives, $boundary $(nameof(ArrayType))" for boundary in (:dirichlet, :neumann, 1.5), ArrayType in (Array, JLArray)
    p = ball(12, boundary; ArrayType)
    λ = Array(laplacian_eigenvalues(p))
    unknown = findall(!iszero, λ)
    boundary === :neumann && push!(unknown, CartesianIndex(1, 1, 1))
    a = zeros(ComplexF64, coeffsize(p))
    for I in unknown
        a[I] = I[2] == 1 ? sin(1.0 * sum(Tuple(I))) : cis(1.0 * sum(Tuple(I)))
    end
    a = ArrayType(a)
    u = synthesize(p, a)
    @test u isa ArrayType
    @test maxdiff(analyze(p, u), a) < 1e-12
    @test integrate(p, one.(u)) ≈ 4π / 3
    # Parseval: the basis is orthonormal in L² of the ball.
    weights = [m == 1 ? 1 : 2 for l in axes(λ, 1), m in axes(λ, 2), n in axes(λ, 3)]
    @test integrate(p, u .^ 2) ≈ sum(weights .* abs2.(Array(a)))
    boundary === :dirichlet && @test maximum(abs, view(u, :, :, gridsize(p)[3])) < 1e-12

    # Weak Laplacian = divergence of gradient with the wall term of the condition.
    g = gradient(p, a)
    weak = divergence(p, g; noflux = true)
    boundary isa Real && (weak .-= boundary .* ModesOnManifolds.analyze(p, wall_source(p, Array(u)[:, :, end] |> ArrayType)))
    @test maxdiff(weak, laplacian(p, a)) < 1e-9 * maximum(abs, laplacian(p, a))
end

@testset "round trip at higher resolution" begin
    println("\nround trip of random coefficients, and ∫u² against Parseval")
    for L in (32, 64, 128)
        p = ball(L, :neumann)
        λ = laplacian_eigenvalues(p)
        a = [λ[I] == 0 ? 0.0im : complex(sin(7.0 * I[1] + 3I[2] + 5I[3]), I[2] == 1 ? 0.0 : cos(I[1] + 2.0 * I[3])) for I in CartesianIndices(λ)]
        u = synthesize(p, a)
        norm² = sum((I[2] == 1 ? 1 : 2) * abs2(a[I]) for I in CartesianIndices(a))
        round_trip, parseval = maxdiff(analyze(p, u), a), abs(integrate(p, u .^ 2) / norm² - 1)
        @printf("  L=%3d  round trip %.1e  Parseval %.1e\n", L, round_trip, parseval)
        @test round_trip < 1e-10 && parseval < 1e-11
    end
end

@testset "generic kernels agree with the loops" begin
    fast = ball(20, :neumann)
    generic = plan(BallDomain(20; boundary = :neumann), Array, Float64; kernels = :generic)
    u = smooth.(cartesian_nodes(fast)...)
    a = analyze(fast, u)
    @test maxdiff(a, analyze(generic, u)) < 1e-13
    @test maxdiff(synthesize(fast, a), synthesize(generic, a)) < 1e-13
    single = plan(BallDomain(20; boundary = :neumann), Array, Float32)
    @test maxdiff(synthesize(single, analyze(single, Float32.(u))), u) < 1e-4
end

@testset "gradient, divergence, evaluate on a smooth field" begin
    table = map((8, 12, 16, 24)) do L
        p = ball(L, :neumann)
        X = cartesian_nodes(p)
        u = smooth.(X...)
        a = analyze(p, u)
        exact = to_frame(p, ntuple(i -> getindex.(∇smooth.(X...), i), 3))
        points = ([0.0, 0.3, -0.5, 0.6], [0.0, 0.1, 0.7, -0.8], [0.0, -0.4, 0.2, 0.0])
        (; L, value = maxdiff(synthesize(p, a), u),
            gradient = maximum(maxdiff.(gradient(p, a), exact)),
            divergence = maxdiff(synthesize(p, divergence(p, exact)), Δsmooth.(X...)),
            evaluate = maxdiff(evaluate(p, a, points...), smooth.(points...)))
    end
    println("\nsmooth field exp(x)cos(2y+z), max errors")
    foreach(t -> @printf("  L=%2d  value %.1e  gradient %.1e  divergence %.1e  evaluate %.1e\n", t...), table)
    @test table[end].value < 1e-12
    @test table[end].gradient < 1e-10
    @test table[end].divergence < 1e-8
    @test table[end].evaluate < 1e-12
end

@testset "eigenvalues are Bessel zeros, α = $α" for α in (Inf, 0.0, 1.5)
    boundary = isinf(α) ? :dirichlet : α
    exact = [Float64.(roots(wall_function(l, α), 4)) .^ 2 for l in 0:5]
    degrees = (12, 16, 20, 24, 32, 48)
    println("\nLaplacian eigenvalues, α = $α: worst relative error over l = 0:5, by radial mode")
    errs = map(degrees) do degree
        λ = laplacian_eigenvalues(ball(5, boundary; degree))
        first_mode = α == 0 ? 2 : 1       # skip the constant for l = 0
        e = [maximum(abs(-λ[l + 1, 1, n + (l == 0 ? first_mode - 1 : 0)] / exact[l + 1][n] - 1) for l in 0:5) for n in 1:4 if n + 1 <= (degree - 5) ÷ 2]
        @printf("  degree %2d (N = %2d):  %s\n", degree, size(λ, 3), join((@sprintf("%.1e", x) for x in e), "  "))
        e
    end
    λ = laplacian_eigenvalues(ball(5, boundary; degree = 48))
    absolute = maximum(abs(-λ[l + 1, 1, n + (l == 0 && α == 0)] - exact[l + 1][n]) for l in 0:5, n in 1:4)
    @printf("  degree 48: worst absolute error %.1e; first eigenvalues %s\n", absolute,
        join((@sprintf("%.12f", exact[l + 1][1]) for l in 0:2), ", "))
    @test absolute < 1e-10
    @test errs[2][1] < errs[1][1] / 1e3
end

@testset "heat: Bessel modes decay exactly in one step, $boundary" for (boundary, α) in ((:dirichlet, Inf), (:neumann, 0.0))
    # The mode is not a polynomial, so the error is the truncation of its initial
    # data; it reaches roundoff with resolution while the step stays the same.
    for l in (2, 3)
        k = Float64(roots(wall_function(l, α), 2)[2])
        errs = map((16, 24, 36)) do L
            p = ball(L, boundary)
            u0 = bessel_mode(p, l, k)
            heat = SpectralProblem(p, 1; symbol = (λ, ds, κ) -> (κ .* λ,), params = 0.3)
            maxdiff(final(heat, (u0,), 0.1; dt = 0.1)[1], exp(-0.03 * k^2) .* u0) / maximum(abs, u0)
        end
        @printf("  heat %-10s l=%d k=%.6f  one-step relative error, L = 16, 24, 36:  %.1e  %.1e  %.1e\n", boundary, l, k, errs...)
        @test errs[end] < 1e-12
    end
end

@testset "Poisson" begin
    # u = (1 - r²) q is zero on the wall; Δu from the product rule.
    polynomial(x, y, z) = (1 - x^2 - y^2 - z^2) * (1 + x * y + z^3)
    Δpolynomial(x, y, z) = -6 * (1 + x * y + z^3) - 4 * (2x * y + 3z^3) + (1 - x^2 - y^2 - z^2) * 6z
    p = ball(8)
    X = cartesian_nodes(p)
    err = maxdiff(solve_poisson(p, Δpolynomial.(X...)), polynomial.(X...))
    @printf("\nPoisson, degree-5 polynomial solution, L=8: error %.1e\n", err)
    @test err < 1e-13

    println("Poisson with u = exp(x)cos(2y+z) and inhomogeneous wall data, max errors")
    results = map((8, 12, 16, 20, 24)) do L
        errs = map((:dirichlet, :neumann, 1.5)) do boundary
            p = ball(L, boundary)
            X = cartesian_nodes(p)
            u, f = smooth.(X...), Δsmooth.(X...)
            slope = to_frame(p, ntuple(i -> getindex.(∇smooth.(X...), i), 3))[1][:, :, end]
            g = boundary === :dirichlet ? u[:, :, end] : boundary === :neumann ? slope : slope .+ boundary .* u[:, :, end]
            computed = solve_poisson(p, f; boundary = g)
            boundary === :neumann && (computed .+= integrate(p, u .- computed) / integrate(p, one.(u)))
            maxdiff(computed, u)
        end
        @printf("  L=%2d  Dirichlet %.1e  Neumann %.1e  Robin %.1e\n", L, errs...)
        errs
    end
    @test maximum(results[end]) < 1e-10
    @test all(results[3] .< results[1] ./ 1e3)

    # Helmholtz: Δu - 7u = f.
    p = ball(24)
    X = cartesian_nodes(p)
    u = smooth.(X...)
    @test maxdiff(solve_poisson(p, Δsmooth.(X...) .- 7 .* u; boundary = u[:, :, end], shift = 7), u) < 1e-10
end

@testset "harmonic extension of wall data" begin
    p = ball(8)
    X = cartesian_nodes(p)
    g = Y3.(X...)[:, :, end]
    @test maxdiff(harmonic_extension(p, g), Y3.(X...)) < 1e-13
    @test maxdiff(solve_poisson(p, zero(X[1]); boundary = g), Y3.(X...)) < 1e-13
    neumann = ball(8, :neumann)
    @test maxdiff(harmonic_extension(neumann, 3 .* g), Y3.(X...)) < 1e-13
    @test maxdiff(solve_poisson(neumann, zero(X[1]); boundary = 3 .* g), Y3.(X...)) < 1e-12
end

@testset "heat with constant wall data reaches the harmonic steady state" begin
    heat(p, s) = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (λ,), nonlinear! = (dU, U, ctx, _, t) -> (dU[1] .= s))
    p = ball(12, 1.5)
    X = cartesian_nodes(p)
    g = (2 + 1.5) .* Y2.(X...)[:, :, end]        # ∂r Y2 = 2 Y2 at the wall
    u = final(heat(p, wall_source(p, g)), (zero(X[1]),), 20.0; dt = 1.0)[1]
    @test maxdiff(u, Y2.(X...)) < 1e-11
end

@testset "Allen–Cahn with Neumann walls" begin
    ε = 0.2
    p = ball(24, :neumann; oversample = 2)
    x, y, z = cartesian_nodes(p)
    reaction!(dU, U, ctx, _, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    allen = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (ε^2 .* λ,), nonlinear! = reaction!)
    # Neumann-compatible start: ∂r vanishes at the wall.
    r² = x .^ 2 .+ y .^ 2 .+ z .^ 2
    u0 = @. 0.5 * (3 - 2r²) * r² * Y2(x, y, z) + 0.4 * z * (3 - r²)
    reference = final(allen, (u0,), 2.0; dt = 1 / 256)[1]
    dts = (1 / 4, 1 / 8, 1 / 16, 1 / 32)
    errs = [maxdiff(final(allen, (u0,), 2.0; dt)[1], reference) for dt in dts]
    println("\nAllen–Cahn, Neumann, ETDRK4 errors against dt = 1/256: ", join((@sprintf("%.1e", e) for e in errs), "  "),
        "   orders ", join((@sprintf("%.2f", o) for o in orders(errs)), "  "))
    @test orders(errs)[end] > 3.7

    energy(u) = (g = gradient(p, analyze(p, u));
        integrate(p, ε^2 / 2 .* (g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) .+ (1 .- u .^ 2) .^ 2 ./ 4))
    solution = solve(allen, (u0,), (0.0, 20.0); dt = 0.1, saveat = 2.0)
    energies = [energy(U[1]) for U in solution.u]
    println("Allen–Cahn energy: ", join((@sprintf("%.5f", e) for e in energies), "  "))
    @test all(diff(energies) .< 0)
    @test maximum(abs, solution.u[end][1]) < 1.05

    # Pure diffusion conserves the integral with Neumann walls.
    heat = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (λ,))
    @test abs(integrate(p, final(heat, (1 .+ u0,), 1.0; dt = 0.5)[1]) - integrate(p, 1 .+ u0)) < 1e-12
end

@testset "wave equation, Dirichlet standing mode" begin
    p = ball(24)
    c, l = 0.7, 2
    k = Float64(roots(wall_function(l, Inf), 1)[1])
    u0 = bessel_mode(p, l, k)
    wave = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (c^2 .* λ, 0)))
    solution = solve(wave, (u0, zero(u0)), (0.0, 20.0); dt = 0.5, saveat = 5.0)
    err = maximum(maxdiff(U[1], cos(c * k * t) .* u0) for (t, U) in zip(solution.t, solution.u)) / maximum(abs, u0)
    @printf("\nwave: ω = c j_{2,1} = %.8f over %.1f periods, relative error %.1e\n", c * k, 20 * c * k / 2π, err)
    @test err < 1e-10
end

@testset "generic problem on JLArray" begin
    host, device = ball(12, :neumann), ball(12, :neumann; ArrayType = JLArray)
    reaction!(dU, U, ctx, _, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    run(p) = final(SpectralProblem(p, 1; symbol = (λ, ds, _) -> (0.05 .* λ,), nonlinear! = reaction!),
        (sin.(3 .* cartesian_nodes(p)[1]),), 0.5; dt = 0.1)[1]
    u = run(device)
    @test u isa JLArray
    @test maxdiff(Array(u), run(host)) < 1e-12
end

# Smooth solids.

const AXES = (1.0, 1.3, 0.8)
ellipsoid(p) = MappedBall(p, (AXES .* cartesian_nodes(p))...)

# Star-shaped solid with radius 1 + s bump(ω). The map ξ -> (1 + s bump(ξ)) ξ is a
# polynomial, hence smooth at the origin; it folds over near s = 0.7.
bump(x, y, z) = 0.25 * (x^3 - 3x * y^2) + 0.3 * y * z + 0.2 * z^3
function star(p; s)
    X = cartesian_nodes(p)
    scale = 1 .+ s .* bump.(X...)
    return MappedBall(p, map(x -> scale .* x, X)...)
end
# The same solid from its boundary surface alone, by harmonic extension.
star_surface(p; s) = MappedBall(p, map(x -> x[:, :, end], star_positions(p; s))...)
star_positions(p; s) = (X = cartesian_nodes(p); map(x -> (1 .+ s .* bump.(X...)) .* x, X))

normal_derivative(S, ∇u) = sum(S.cofactors[1][i][:, :, end] .* ∇u[i][:, :, end] for i in 1:3) ./ S.wall_area

@testset "mapped solids: geometry and operators" begin
    p = ball(24, :neumann)
    S = ellipsoid(p)
    @test solid_integrate(S, one.(S.jacobian)) ≈ 4π / 3 * prod(AXES)
    @test collect(S.bounds) ≈ [1 / 1.3^2, 1 / 0.8^2]
    @test all(minimum(AXES)^2 .< S.wall_area .< maximum(AXES)^2)
    # Volume of a star-shaped solid is ∮ radius³/3, however the inside is mapped.
    sphere = plan(SphereDomain(24))
    volume = integrate(sphere, (1 .+ 0.6 .* bump.(cartesian_nodes(sphere)...)) .^ 3) / 3
    for T in (star(p; s = 0.6), star_surface(p; s = 0.6))
        @test solid_integrate(T, one.(T.jacobian)) ≈ volume
        X = T.positions
        ∇u = ntuple(i -> getindex.(∇smooth.(X...), i), 3)
        @test maximum(maxdiff.(solid_gradient(T, analyze(p, smooth.(X...))), ∇u)) < 1e-4
    end
    @test_throws ArgumentError star(p; s = 1.0)
    # u with zero normal derivative on the ellipsoid: a function of q².
    q(x, y, z) = 1 - sum(abs2, (x, y, z) ./ AXES)
    ∇q²(x, y, z) = sum(abs2, -2 .* (x, y, z) ./ AXES .^ 2)
    # Degree 4, so exact at any resolution; roundoff grows with the largest eigenvalue.
    S = ellipsoid(ball(8, :neumann))
    X = S.positions
    exact = 2 .* ∇q².(X...) .- 4 * sum(1 ./ AXES .^ 2) .* q.(X...)
    @test maxdiff(solid_laplacian(S, analyze(S.plan, q.(X...) .^ 2)), exact) < 1e-10
end

@testset "mapped Poisson, manufactured solution" begin
    println("\nΔu = f in a solid, u = exp(x)cos(2y+z), inhomogeneous wall data: max error (CG iterations)")
    println("                                 1/σ²(∂Φ) range     Dirichlet        Neumann          Robin")
    geometries = ("ellipsoid (1,1.3,0.8)" => ellipsoid, "star, s = 0.3" => p -> star(p; s = 0.3),
        "star, s = 0.6" => p -> star(p; s = 0.6), "surface only, s = 1" => p -> star_surface(p; s = 1.0))
    for (name, geometry) in geometries
        results = map((8, 16, 24, 32)) do L
            solves = map((:dirichlet, :neumann, 1.5)) do boundary
                S = geometry(ball(L, boundary; oversample = 3 // 2))
                X = S.positions
                u, f = smooth.(X...), Δsmooth.(X...)
                wall, slope = u[:, :, end], normal_derivative(S, ntuple(i -> getindex.(∇smooth.(X...), i), 3))
                g = boundary === :dirichlet ? wall : boundary === :neumann ? slope : slope .+ boundary .* wall
                solution = solid_poisson(S, f; boundary = g)
                v = solution.u
                boundary === :neumann && (v = v .+ solid_integrate(S, u) / solid_integrate(S, one.(u)))
                (; error = maxdiff(v, u), solution.iterations, S.bounds)
            end
            @printf("  %-22s L=%2d   [%.2f, %5.2f]   %s\n", name, L, solves[1].bounds...,
                join((@sprintf("%.1e (%2d)", s.error, s.iterations) for s in solves), "    "))
            solves
        end
        @test all(s -> s.error < (name == "surface only, s = 1" ? 1e-8 : 1e-10), results[end])
        @test all(s -> s.iterations <= 60, results[end])
    end
end

# Smallest nonzero eigenvalue and eigenfunction of -Δ in the solid, by subspace
# iteration with solid_poisson: a reference that involves no time stepping.
function lowest_mode(S; iterations = 25)
    X = S.positions
    neumann = S.plan.domain.α == 0
    volume = solid_integrate(S, one.(X[1]))
    basis = [X[1], X[2], X[3], X[1] .* X[2], X[3] .^ 2, neumann ? X[2] .* X[3] : one.(X[1])]
    inner(u, v) = solid_integrate(S, u .* v)
    local values
    for _ in 1:iterations
        neumann && (basis = [u .- solid_integrate(S, u) / volume for u in basis])
        images = [solid_poisson(S, .-u).u for u in basis]
        F = eigen(Symmetric([inner(u, v) for u in images, v in basis]), Symmetric([inner(u, v) for u in images, v in images]))
        values = F.values
        basis = [sum(F.vectors[j, i] .* images[j] for j in eachindex(images)) for i in eachindex(images)]
    end
    return values[1], basis[1] ./ maximum(abs, basis[1])
end

@testset "mapped heat equation, split ETDRK4" begin
    println("\n∂t u = Δu from the lowest eigenfunction to t = 1/λ, L = 16: max error with n = 4, 16, 64 steps")
    println("                                    max(G⁻¹)   split, c = max(G⁻¹)          split, c = 0.55 max(G⁻¹)")
    cases = (("ellipsoid", ellipsoid), ("star, s = 0.6", p -> star(p; s = 0.6)), ("surface only, s = 1", p -> star_surface(p; s = 1.0)))
    split(S, u0, λ, n, c) = maxdiff(final(solid_problem(S, 1; diffusion = (1.0,), c = c * S.bounds[2]), (u0,), 1 / λ; dt = 1 / (λ * n))[1], exp(-1) .* u0)
    show_errors(errs) = join((@sprintf("%.1e", e) for e in errs), "  ")
    steps = (4, 16, 64)
    for (name, geometry) in cases, boundary in (:dirichlet, :neumann)
        S = geometry(ball(16, boundary; oversample = 3 // 2))
        λ, u0 = lowest_mode(S)
        safe, close = [[split(S, u0, λ, n, c) for n in steps] for c in (1.0, 0.55)]
        @printf("  %-20s %-10s     %5.2f    %s    %s\n", name, boundary, S.bounds[2], show_errors(safe), show_errors(close))
        @test issorted(safe; rev = true) && maximum(safe) < 1
        if geometry === ellipsoid
            # Below c = max(G⁻¹)/2 the explicit remainder outgrows the exact part.
            unstable = split(S, u0, λ, 16, 0.4)
            @printf("  %-20s %-10s     split with c = 0.4 max(G⁻¹), n = 16: %.1e (unstable)\n", name, boundary, unstable)
            @test unstable > 1
        end
    end
end

@testset "why the split loses order" begin
    # u = cos(t) q exp(x) with a source that is not zero at the wall. On the ball itself
    # (G = I) the remainder vanishes for c = 1 and the order is 4; c = 1.5 leaves the
    # remainder -Δ/2, as stiff as the exact part, and the order is 2 without any mapping.
    q(axes, x, y, z) = 1 - sum(abs2, (x, y, z) ./ axes)
    w(axes, x, y, z) = q(axes, x, y, z) * exp(x)
    Δw(axes, x, y, z) = exp(x) * (q(axes, x, y, z) - 4x / axes[1]^2 - 2 * sum(1 ./ axes .^ 2))
    println("\nsplit ETDRK4, u = cos(t) q exp(x) to t = 1, Dirichlet: max error with 10, 20, 40, 80 steps")
    errs = map((((1.0, 1.0, 1.0), 1.0), ((1.0, 1.0, 1.0), 1.5), (AXES, 1 / 0.8^2))) do (axes, c)
        p = ball(14; oversample = 3 // 2)
        S = MappedBall(p, (axes .* cartesian_nodes(p))...)
        W, ΔW = w.(Ref(axes), S.positions...), Δw.(Ref(axes), S.positions...)
        problem = solid_problem(S, 1; diffusion = (1.0,), c,
            reaction! = (dU, U, ctx, _, t) -> (dU[1] .= .-sin(t) .* W .- cos(t) .* ΔW))
        e = [maxdiff(final(problem, (W,), 1.0; dt = 1 / n)[1], cos(1.0) .* W) for n in (10, 20, 40, 80)]
        @printf("  axes %-16s c = %.2f   %s   orders %s\n", axes, c, join((@sprintf("%.1e", x) for x in e), "  "),
            join((@sprintf("%.2f", o) for o in orders(e)), "  "))
        e
    end
    @test orders(errs[1])[end] > 3.7
    @test errs[2][end] > 100 * errs[1][end]
end

@testset "solid_imex: nonlinear, time-dependent wall data" begin
    # u = cos(3t) exp(x)cos(2y+z) solves ∂t u = Δu + u - u³ + source with moving wall data.
    println("\nsolid_imex, u = cos(3t) exp(x)cos(2y+z) to t = 1: max error with 10, 20, 40 steps (CG iterations)")
    cases = (("ellipsoid", ellipsoid, 20, (1, 2, 3, 4)), ("star, s = 0.6", p -> star(p; s = 0.6), 20, (4,)),
        ("surface only, s = 1", p -> star_surface(p; s = 1.0), 24, (4,)))
    for (name, geometry, L, schemes) in cases, boundary in (:dirichlet, :neumann, 1.5)
        name == "ellipsoid" || boundary isa Symbol || continue
        S = geometry(ball(L, boundary; oversample = 3 // 2))
        X = S.positions
        W, ΔW = smooth.(X...), Δsmooth.(X...)
        wall, slope = W[:, :, end], normal_derivative(S, ntuple(i -> getindex.(∇smooth.(X...), i), 3))
        g = boundary === :dirichlet ? wall : boundary === :neumann ? slope : slope .+ boundary .* wall
        function reaction!(dU, U, ctx, _, t)
            exact = cos(3t) .* W
            dU[1] .= U[1] .- U[1] .^ 3 .- exact .+ exact .^ 3 .- 3sin(3t) .* W .- cos(3t) .* ΔW
        end
        for order in (boundary isa Symbol ? schemes : (4,))
            runs = [solid_imex(S, (W,), (0.0, 1.0); dt = 1 / n, diffusion = (1.0,), reaction!, order,
                boundary = (t -> cos(3t) .* g,)) for n in (10, 20, 40)]
            errs = [maxdiff(r.u[1], cos(3.0) .* W) for r in runs]
            @printf("  %-20s %-10s order %d:  %s   orders %s\n", name, boundary, order,
                join((@sprintf("%.1e (%2d)", e, r.iterations) for (e, r) in zip(errs, runs)), "  "),
                join((@sprintf("%.2f", o) for o in orders(errs)), "  "))
            @test orders(errs)[end] > (order == 1 ? 0.95 : order == 3 ? 2.2 : order - 0.2)
        end
    end
end

@testset "solid_second_order: waves" begin
    println("\n∂tt u = Δu, standing mode over 3.3 periods, L = 16: max error with 15, 30, 60 steps; energy drift (CG iterations)")
    cases = (("ellipsoid", ellipsoid, :neumann), ("star, s = 0.6", p -> star(p; s = 0.6), :dirichlet),
        ("surface only, s = 1", p -> star_surface(p; s = 1.0), :neumann))
    for (name, geometry, boundary) in cases
        S = geometry(ball(16, boundary; oversample = 3 // 2))
        λ, mode = lowest_mode(S)
        T = 3.3 * 2π / sqrt(λ)
        energy(u, v) = (g = solid_gradient(S, analyze(S.plan, u));
            solid_integrate(S, (v .^ 2 .+ g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) ./ 2))
        runs = [solid_second_order(S, mode, zero(mode), (0.0, T); dt = T / n, diffusion = 1.0) for n in (15, 30, 60)]
        errs = [maxdiff(r.u, cos(sqrt(λ) * T) .* mode) for r in runs]
        drift = maximum(abs(energy(r.u, r.v) / energy(mode, zero(mode)) - 1) for r in runs)
        @printf("  %-20s %-10s %s   orders %s   energy %.1e  (%d)\n", name, boundary,
            join((@sprintf("%.1e", e) for e in errs), "  "), join((@sprintf("%.2f", o) for o in orders(errs)), "  "),
            drift, maximum(r -> r.iterations, runs))
        @test orders(errs)[end] > 3.8 && drift < 1e-10
    end

    # The modes above are eigenvectors of the same matrices. Independent check: forced
    # and nonlinear, u = cos(3t) q exp(x) on the ellipsoid.
    S = ellipsoid(ball(16; oversample = 3 // 2))
    q(x, y, z) = 1 - sum(abs2, (x, y, z) ./ AXES)
    W = map((x, y, z) -> q(x, y, z) * exp(x), S.positions...)
    ΔW = map((x, y, z) -> exp(x) * (q(x, y, z) - 4x / AXES[1]^2 - 2 * sum(1 ./ AXES .^ 2)), S.positions...)
    function reaction!(dU, U, ctx, _, t)
        exact = cos(3t) .* W
        dU[1] .= exact .^ 3 .- U[1] .^ 3 .- 9 .* exact .- cos(3t) .* ΔW
    end
    errs = [maxdiff(solid_second_order(S, W, zero(W), (0.0, 1.0); dt = 1 / n, diffusion = 1.0, reaction!).u, cos(3.0) .* W) for n in (10, 20, 40)]
    println("  forced nonlinear wave, exact solution: ", join((@sprintf("%.1e", e) for e in errs), "  "), "   orders ",
        join((@sprintf("%.2f", o) for o in orders(errs)), "  "))
    @test orders(errs)[end] > 3.7
end

@testset "mapped Allen–Cahn, conservation, JLArray" begin
    S = star(ball(16, :neumann; oversample = 2); s = 0.3)
    p, X = S.plan, S.positions
    ε = 0.2
    bistable!(dU, U, ctx, _, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    u0 = 0.4 .* sin.(3 .* X[1]) .+ 0.3 .* X[3]
    energy(u) = (g = solid_gradient(S, analyze(p, u));
        solid_integrate(S, ε^2 / 2 .* (g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) .+ (1 .- u .^ 2) .^ 2 ./ 4))
    advance(U, _) = solid_imex(S, U, (0.0, 2.0); dt = 0.1, diffusion = (ε^2,), reaction! = bistable!).u
    states = accumulate(advance, 1:5; init = (u0,))
    energies = [energy(u0); [energy(U[1]) for U in states]]
    println("\nAllen–Cahn energy in the star solid: ", join((@sprintf("%.5f", e) for e in energies), "  "))
    @test all(diff(energies) .< 0)
    split = final(solid_problem(S, 1; diffusion = (ε^2,), reaction! = bistable!), (u0,), 2.0; dt = 0.01)[1]
    @test maxdiff(split, states[1][1]) < 1e-3

    mass(u) = solid_integrate(S, u)
    drift = abs(mass(solid_imex(S, (1 .+ u0,), (0.0, 1.0); dt = 0.1, diffusion = (0.2,)).u[1]) / mass(1 .+ u0) - 1)
    @printf("relative mass drift of solid_imex diffusion, dt = 0.1: %.1e\n", drift)
    @test drift < 1e-11
    # Uncoupled fields, one of them without diffusion: ∂t v = -v.
    decay = [maxdiff(solid_imex(S, (1 .+ u0, u0), (0.0, 1.0); dt, diffusion = (0.2, 0.0),
        reaction! = (dU, U, ctx, _, t) -> (dU[2] .= .-U[2])).u[2], exp(-1) .* u0) for dt in (0.1, 0.05)]
    @test orders(decay)[1] > 3.6
    @test_throws ArgumentError solid_imex(S, (u0,), (0.0, 1.0); dt = 0.1, diffusion = (1.0,), order = 5)

    device = star(ball(10, :neumann; ArrayType = JLArray); s = 0.3)
    host = star(ball(10, :neumann); s = 0.3)
    centred(S) = S.positions[1] .- solid_integrate(S, S.positions[1]) / solid_integrate(S, one.(S.positions[1]))
    runs = (S -> final(solid_problem(S, 1; diffusion = (0.1,)), (sin.(S.positions[1]),), 0.2; dt = 0.1)[1],
        S -> solid_poisson(S, centred(S)).u,
        S -> solid_imex(S, (centred(S),), (0.0, 0.5); dt = 0.1, diffusion = (0.1,), reaction! = bistable!).u[1],
        S -> solid_second_order(S, centred(S), zero(S.positions[1]), (0.0, 0.5); dt = 0.25, diffusion = 1.0, reaction! = bistable!).v)
    for run in runs
        u = run(device)
        @test u isa JLArray
        @test maxdiff(Array(u), run(host)) < 1e-10
    end
end

end # module
