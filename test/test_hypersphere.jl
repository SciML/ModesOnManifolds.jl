# Spheres S^n in R^(n+1) and balls B^d for general dimension.
#
# "Independent" below means: compared with a closed form or a method that shares no code
# or table with src/. Round trip, Gram matrix and Parseval are one algebraic fact (discrete
# orthonormality of the tables) and are not independent of each other.
#
# `test/test_hypersphere.jl --cuda` runs the JLArray cases on CuArray (bench environment).

using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

module HypersphereTests

using Test, ModesOnManifolds, JLArrays, LinearAlgebra, Printf, Random

const USE_CUDA = "--cuda" in ARGS
USE_CUDA && @eval using CUDA
USE_CUDA && CUDA.allowscalar(false)
const DeviceArray = USE_CUDA ? CUDA.CuArray : JLArray

host(x) = Array(x)
maxabs(x) = maximum(abs, host(x))
maxdiff(x, y) = maximum(abs, host(x) .- host(y))
final(prob, U0, T; kw...) = solve(prob, U0, (0.0, T); kw...).u[end]
orders(errors) = log2.(errors[1:(end - 1)] ./ errors[2:end])

sphere(n, L; ArrayType = Array, T = Float64, kernels = :auto, kw...) = plan(HypersphereDomain(n, L; kw...), ArrayType, T; kernels)
ball(d, L, boundary = :dirichlet; ArrayType = Array, T = Float64, kernels = :auto, kw...) =
    plan(HyperballDomain(d, L; boundary, kw...), ArrayType, T; kernels)

area(n) = (n == 1 ? 2π : n == 2 ? 4π : 2π / (n - 1) * area(n - 2))     # S^n in R^(n+1)
volume(d) = area(d - 1) / d

valid(I) = issorted(Tuple(I); rev = true)

# Coefficients of a random real field. Works for spheres and balls: entries are kept where
# the plan has a basis function.
function random_coefficients(p; seed = 1)
    rng = Xoshiro(seed)
    λ, n = host(laplacian_eigenvalues(p)), p isa ModesOnManifolds.HyperballPlan ? ndims(laplacian_eigenvalues(p)) - 1 : ndims(laplacian_eigenvalues(p))
    a = zeros(ComplexF64, size(λ))
    for I in CartesianIndices(a)
        chain = Tuple(I)[1:n]
        issorted(chain; rev = true) || continue
        λ[I] == 0 && any(>(1), Tuple(I)) && continue      # unused radial slot
        λ[I] == 0 && p isa ModesOnManifolds.HyperballPlan && p.domain.α != 0 && continue
        a[I] = chain[n] == 1 ? randn(rng) : randn(rng, ComplexF64)
    end
    return a
end

# Null vector ξ = u + iv, u ⊥ v, |u| = |v| = 1: (ξ·x)^l is a harmonic homogeneous polynomial
# of degree l in R^N, in general position with respect to the polar axes.
function null_vector(N; seed = 1)
    Q = Matrix(qr(randn(Xoshiro(seed), N, N)).Q)
    return ntuple(i -> complex(Q[i, 1], Q[i, 2]), N)
end
linear(ξ, x) = mapreduce((c, y) -> c .* y, (s, t) -> s .+ t, ξ, x)
solid(ξ, l, x) = real.(linear(ξ, x) .^ l)
∇solid(ξ, l, x) = map(c -> real.(l .* c .* linear(ξ, x) .^ (l - 1)), ξ)

dot_product(a, x) = linear(a, x)
direction(N; seed = 7, size = 1.3) = (v = randn(Xoshiro(seed), N); Tuple(size .* v ./ norm(v)))

# Points x(θ1, ..., φ) and the orthonormal frame, written out from the definition: e_θj is the
# point with θ_i = π/2 for i < j and θ_j advanced by π/2.
function point(angles)
    n = length(angles)
    x = zeros(n + 1)
    s = 1.0
    for j in 1:(n - 1)
        x[n + 2 - j] = s * cos(angles[j])
        s *= sin(angles[j])
    end
    x[1], x[2] = s * cos(angles[n]), s * sin(angles[n])
    return x
end
function frame(p)
    angles = map(host, nodes(p))
    n = length(angles)
    size_ = gridsize(p)
    e = [zeros(size_) for _ in 1:n, _ in 1:(n + 1)]
    for I in CartesianIndices(size_)
        θ = [angles[j][ntuple(i -> i == j ? I[i] : 1, n)...] for j in 1:n]
        for j in 1:n
            x = point([i < j ? π / 2 : i == j ? θ[i] + π / 2 : θ[i] for i in 1:n])
            for c in 1:(n + 1)
                e[j, c][I] = x[c]
            end
        end
    end
    return e
end
in_frame(e, v) = ntuple(j -> sum(e[j, c] .* v[c] for c in axes(e, 2)), size(e, 1))

harmonic_count(n, l) = binomial(n + l, n) - (l >= 2 ? binomial(n + l - 2, n) : 0)

# ∫ Π x_i^k_i over S^(N-1).
function monomial_integral(k)
    any(isodd, k) && return 0.0
    ff(m) = prod(m:-2:1; init = 1.0)
    N = length(k)
    return area(N - 1) * prod(ff(j - 1) for j in k) / prod(N:2:(N + sum(k) - 2); init = 1.0)
end

random_points(N, count; seed = 3) = (x = randn(Xoshiro(seed), count, N); x ./= sqrt.(sum(abs2, x; dims = 2)); ntuple(i -> x[:, i], N))

@testset "S^$n transforms, $(nameof(ArrayType)) $kernels" for (n, ArrayType, kernels) in (
        (2, Array, :auto), (3, Array, :auto), (3, Array, :kernel), (3, DeviceArray, :auto),
        (4, Array, :auto), (4, Array, :kernel), (4, DeviceArray, :auto), (5, Array, :auto),
    )
    L = n == 5 ? 4 : 8
    p = sphere(n, L; ArrayType, kernels)
    λ = host(laplacian_eigenvalues(p))
    x = cartesian_nodes(p)

    a = ArrayType(random_coefficients(p))
    u = synthesize(p, a)
    @test u isa ArrayType{Float64, n}
    @test maxdiff(analyze(p, u), a) < 1e-12
    @test integrate(p, one.(u)) ≈ area(n)
    norm² = sum(I -> (I[n] == 1 ? 1 : 2) * abs2(host(a)[I]), CartesianIndices(λ))
    @test integrate(p, u .^ 2) ≈ norm²

    # Padding is ignored on input.
    junk = ArrayType([valid(I) ? 0.0im : complex(1.0, 2.0) for I in CartesianIndices(λ)])
    @test maxdiff(synthesize(p, a .+ junk), u) == 0

    @test maxabs(reduce((s, t) -> s .+ t, map(c -> c .^ 2, x)) .- 1) < 1e-14

    # Independent: a harmonic polynomial of degree l restricted to the sphere.
    ξ = null_vector(n + 1)
    for l in 0:L
        h = solid(ξ, l, x)
        b = analyze(p, h)
        others = [I[1] != l + 1 for I in CartesianIndices(λ)]
        @test maximum(abs, host(b) .* others) < 1e-13
        @test maxdiff(synthesize(p, laplacian(p, b)), -l * (l + n - 1) .* h) < 1e-11
    end

    # The divergence is the discrete adjoint of the gradient, so this is self-consistency.
    @test maxdiff(divergence(p, gradient(p, a)), laplacian(p, a)) < 1e-11 * maximum(abs, λ)
end

@testset "S^$n counts, quadrature and Gram matrix" for (n, L) in ((3, 6), (4, 4), (5, 3))
    p = sphere(n, L)
    λ = laplacian_eigenvalues(p)
    basis = [(I, part) for I in CartesianIndices(λ) if valid(I) for part in (I[n] == 1 ? (1.0,) : (1.0, 1.0im))]
    for l in 0:L
        @test count(b -> b[1][1] == l + 1, basis) == harmonic_count(n, l)
        @test all(λ[b[1]] == -l * (l + n - 1) for b in basis if b[1][1] == l + 1)
    end
    @test count(!iszero, λ) + 1 == count(valid, CartesianIndices(λ))
    n == 3 && @test [harmonic_count(3, l) for l in 0:L] == [(l + 1)^2 for l in 0:L]
    n == 4 && @test [harmonic_count(4, l) for l in 0:L] == [(l + 1) * (l + 2) * (2l + 3) ÷ 6 for l in 0:L]

    values = map(basis) do (I, part)
        a = zeros(ComplexF64, coeffsize(p))
        a[I] = part * (I[n] == 1 ? 1 : 1 / sqrt(2))
        vec(synthesize(p, a) .* sqrt.(quadrature_weights(p)))
    end
    B = reduce(hcat, values)
    @test maxabs(B' * B - I) < 1e-13

    # Independent: moments of the sphere, all monomials up to the exactness degree 2L.
    x = cartesian_nodes(p)
    worst = 0.0
    for k in Iterators.product(ntuple(_ -> 0:3, n + 1)...)
        sum(k) <= 2L || continue
        worst = max(worst, abs(integrate(p, reduce((s, t) -> s .* t, map((y, j) -> y .^ j, x, k))) - monomial_integral(k)))
    end
    @test worst < 1e-13
end

@testset "S^2 agrees with SphereDomain" begin
    # Independent in code (other recurrence, other loops), equal in convention.
    p, q = sphere(2, 24), plan(SphereDomain(24))
    a = random_coefficients(p)
    @test gridsize(p) == gridsize(q) && coeffsize(p) == coeffsize(q)
    @test maxdiff(synthesize(p, a), synthesize(q, a)) < 1e-12
    @test maxdiff(analyze(p, synthesize(q, a)), a) < 1e-12
    @test all(map(maxdiff, gradient(p, a), gradient(q, a)) .< 1e-11)
    @test all(map(maxdiff, cartesian_nodes(p), cartesian_nodes(q)) .< 1e-14)
    @test laplacian_eigenvalues(p) == laplacian_eigenvalues(q)
end

@testset "zonal harmonics of S^3 are U_l(cos θ)/√(2π²)" begin
    p = sphere(3, 10)
    θ = nodes(p)[1]
    for l in 0:10
        a = zeros(ComplexF64, coeffsize(p))
        a[l + 1, 1, 1] = 1
        @test maxabs(synthesize(p, a) .- sin.((l + 1) .* θ) ./ sin.(θ) ./ sqrt(2π^2)) < 1e-13
    end
end

@testset "S^$n evaluate off the grid" for (n, L) in ((3, 12), (4, 8))
    p = sphere(n, L)
    ξ, points = null_vector(n + 1), random_points(n + 1, 40)
    # Independent: the polynomial itself at points off the grid.
    for l in (0, 1, 5, L)
        a = analyze(p, solid(ξ, l, cartesian_nodes(p)))
        @test maxdiff(evaluate(p, a, points...), solid(ξ, l, points)) < 1e-12
    end
    a = random_coefficients(p)
    x = map(y -> y[1:7:min(end, 700)], cartesian_nodes(p))
    @test maxdiff(evaluate(p, a, x...), synthesize(p, a)[1:7:min(end, 700)]) < 1e-11
    grid = map(y -> vec(y .* ones(gridsize(p)))[1:7:min(end, 700)], nodes(p))
    @test maxdiff(evaluate(p, a, grid...), evaluate(p, a, x...)) < 1e-11
    pole = ntuple(i -> [i == n + 1 ? 1.0 : 0.0], n + 1)
    @test all(isfinite, evaluate(p, a, pole...))

    # Independent of the eigenvalue table: Δ_S u is the Laplacian in R^(n+1) of u(x/|x|)
    # at |x| = 1, taken by eighth-order differences of `evaluate`.
    c = (-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560)
    h = 0.02
    a ./= 1 .- laplacian_eigenvalues(p)
    differences = sum(
        c[k + 5] .* evaluate(p, a, ntuple(j -> j == i ? points[j] .+ k * h : points[j], n + 1)...) for i in 1:(n + 1), k in -4:4
    ) ./ h^2
    expected = evaluate(p, laplacian(p, a), points...)
    error = maxdiff(differences, expected) / maxabs(expected)
    @printf("S^%d L=%d: Laplacian by finite differences in R^%d, relative error %.1e\n", n, L, n + 1, error)
    @test error < 1e-6
end

# f = exp(a·x) on S^n: ∇f = f a_T, and div(f b_T) = f (a_T·b_T - n b·x), with a_T the
# tangential part of a. Independent of the package.
@testset "S^$n gradient, divergence and Poisson of exp(a·x)" for (n, Ls) in ((3, (6, 12, 24)), (4, (6, 10, 16)))
    a, b = direction(n + 1), direction(n + 1; seed = 8)
    println("S^$n, u = exp(a·x), |a| = 1.3: max errors against closed forms")
    for L in Ls
        p = sphere(n, L)
        x, e = cartesian_nodes(p), frame(p)
        f = exp.(dot_product(a, x))
        ax, bx = dot_product(a, x), dot_product(b, x)
        ab = sum(a .* b) .- ax .* bx
        gradient_error = maximum(map(maxdiff, gradient(p, analyze(p, f)), map(v -> f .* v, in_frame(e, a))))
        divergence_error = maxdiff(synthesize(p, divergence(p, map(v -> f .* v, in_frame(e, b)))), f .* (ab .- n .* bx))
        Δf = f .* (sum(abs2, a) .- ax .^ 2 .- n .* ax)
        poisson_error = maxdiff(solve_poisson(p, Δf), f .- integrate(p, f) / area(n))
        @printf("  L=%2d  gradient %.1e  divergence %.1e  Poisson %.1e\n", L, gradient_error, divergence_error, poisson_error)
        if L == last(Ls)
            @test gradient_error < 1e-11 && divergence_error < 1e-11 && poisson_error < 1e-12
        end
    end
end

heat(p, κ) = SpectralProblem(p, 1; symbol = (λ, ds, κ) -> (κ .* λ,), params = κ)
wave(p) = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ, 0)))
reaction!(dU, U, ctx, params, t) = (dU[1] .= U[1] .- U[1] .^ 3)
allen_cahn(p, ε) = SpectralProblem(p, 1; symbol = (λ, ds, ε) -> (ε^2 .* λ,), nonlinear! = reaction!, params = ε)

# u_t = ε²Δu + u - u³ + s with s chosen so that u = cos(t) w, Δw given, is exact.
function forced_allen_cahn(p, ε, w, Δw)
    function nonlinear!(dU, U, ctx, params, t)
        exact = cos(t) .* w
        dU[1] .= U[1] .- U[1] .^ 3 .- sin(t) .* w .- ε^2 .* cos(t) .* Δw .- exact .+ exact .^ 3
    end
    return SpectralProblem(p, 1; symbol = (λ, ds, _) -> (ε^2 .* λ,), nonlinear!)
end

function temporal_order(name, p, ε, w, Δw; T = 1.0, steps = (4, 8, 16, 32))
    prob = forced_allen_cahn(p, ε, w, Δw)
    errors = [maxdiff(final(prob, (w,), T; dt = T / k)[1], cos(T) .* w) for k in steps]
    @printf("%s: Allen–Cahn, exact u = cos(t) w(x), errors %s, orders %s\n", name,
        join((@sprintf("%.1e", e) for e in errors), " "), join((@sprintf("%.2f", o) for o in orders(errors)), " "))
    return orders(errors)
end

# u' = u - u³ from a constant u0: the diffusion does not act.
logistic(u0, t) = u0 / sqrt(u0^2 + (1 - u0^2) * exp(-2t))

@testset "equations on S^$n, $(nameof(ArrayType))" for (n, L) in ((3, 10), (4, 6)), ArrayType in (Array, DeviceArray)
    p = sphere(n, L; ArrayType, oversample = 2)
    x = cartesian_nodes(p)
    ξ, η = null_vector(n + 1), null_vector(n + 1; seed = 5)
    modes = ((0, ξ, 0.4), (1, η, 0.7), (3, ξ, 0.5), (5, η, -0.3), (L, ξ, 0.8))
    field(amplitude) = reduce((s, t) -> s .+ t, [c * amplitude(l) .* solid(ζ, l, x) for (l, ζ, c) in modes])
    κ, t = 0.3, 0.5

    # Independent: harmonic polynomials decay with exp(-κ l(l+n-1) t).
    heat_error = maxdiff(final(heat(p, κ), (field(_ -> 1),), t; dt = t)[1], field(l -> exp(-κ * l * (l + n - 1) * t)))
    ω(l) = sqrt(l * (l + n - 1))
    u, v = final(wave(p), (field(_ -> 1), field(l -> 0)), 2.0; dt = 2.0)
    wave_error = max(maxdiff(u, field(l -> cos(2ω(l)))), maxdiff(v, field(l -> -ω(l) * sin(2ω(l)))))
    @printf("S^%d %s: heat in one step %.1e, wave in one step %.1e\n", n, nameof(ArrayType), heat_error, wave_error)
    @test heat_error < 1e-12 && wave_error < 1e-10

    # Independent: rigid rotation in the (x_1, x_2) plane, exact through ∂φ.
    rotation = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (-1 .* ds.∂φ,))
    angle = 0.7
    turned = (cos(angle) .* x[1] .+ sin(angle) .* x[2], cos(angle) .* x[2] .- sin(angle) .* x[1], x[3:end]...)
    @test maxdiff(final(rotation, (solid(ξ, 5, x),), angle; dt = angle)[1], solid(ξ, 5, turned)) < 1e-12

    w = 0.6 .* solid(ξ, 2, x) .+ 0.5 .* solid(η, 1, x)
    Δw = -2 * (n + 1) * 0.6 .* solid(ξ, 2, x) .- n * 0.5 .* solid(η, 1, x)
    @test all(>(3.6), temporal_order("S^$n $(nameof(ArrayType))", p, 0.3, w, Δw))
    constant = final(allen_cahn(p, 0.3), (fill!(similar(w), 0.2),), 1.0; dt = 1 / 64)[1]
    @test maxabs(constant .- logistic(0.2, 1.0)) < 1e-8
end

# ---- balls ----

# f with r^l f(k r) Y_l an eigenfunction, Δ = -k²: f(z) ∝ z^(1-d/2-l) J_(l+d/2-1)(z), by its
# power series in extended precision. Covers integer and half-integer orders alike, and
# is independent of src/hyperball.jl.
function bessel_profile(d, l, z)
    z = big(z)
    term = total = one(z)
    k = 0
    while abs(term) > eps(BigFloat) * abs(total) || k < z
        k += 1
        term *= -(z / 2)^2 / (k * (l + big(d) / 2 + k - 1))
        total += term
    end
    return total
end
dbessel_profile(d, l, z) = -big(z) / (2l + d) * bessel_profile(d, l + 1, z)    # f' of the series
wall_function(d, l, α) = isinf(α) ? z -> bessel_profile(d, l, z) :
    z -> (l + α) * bessel_profile(d, l, z) + z * dbessel_profile(d, l, z)

function roots(f, count)
    found, z, step = BigFloat[], big"0.2", big"0.1"
    while length(found) < count
        lo, hi = z, z + step
        if sign(f(lo)) != sign(f(hi))
            for _ in 1:90
                mid = (lo + hi) / 2
                sign(f(mid)) == sign(f(lo)) ? (lo = mid) : (hi = mid)
            end
            push!(found, lo)
        end
        z += step
    end
    return found
end

@testset "Bessel reference itself" begin
    @test Float64(roots(wall_function(3, 0, Inf), 1)[1]) ≈ π
    @test Float64(roots(wall_function(4, 0, Inf), 1)[1]) ≈ 3.8317059702075123      # j_{1,1}
    @test Float64(roots(wall_function(4, 1, Inf), 1)[1]) ≈ 5.135622301840683       # j_{2,1}
    @test Float64(roots(wall_function(5, 0, Inf), 1)[1]) ≈ 4.493409457909064       # tan z = z
end

@testset "B^3 agrees with BallDomain, $boundary" for boundary in (:dirichlet, :neumann, 1.5)
    p, q = ball(3, 14, boundary), plan(BallDomain(14; boundary))
    x, y, z = cartesian_nodes(q)
    a = analyze(q, exp.(0.7 .* x .+ z) .* cos.(y))
    @test maxdiff(laplacian_eigenvalues(p), laplacian_eigenvalues(q)) < 1e-9
    @test maxdiff(synthesize(p, a), synthesize(q, a)) < 1e-12
    @test all(map(maxdiff, gradient(p, a), gradient(q, a)) .< 1e-11)
    g = gradient(q, a)
    @test maxdiff(divergence(p, g), divergence(q, g)) < 1e-9
end

@testset "B^$d transforms, $boundary, $(nameof(ArrayType)) $kernels" for (d, L) in ((4, 8), (5, 6)), boundary in (:dirichlet, :neumann, 1.5),
        (ArrayType, kernels) in ((Array, :auto), (Array, :kernel), (DeviceArray, :auto))
    p = ball(d, L, boundary; ArrayType, kernels)
    a = ArrayType(random_coefficients(p))
    u = synthesize(p, a)
    @test u isa ArrayType{Float64, d}
    @test maxdiff(analyze(p, u), a) < 1e-12
    @test integrate(p, one.(u)) ≈ volume(d)
    norm² = sum(I -> (I[d - 1] == 1 ? 1 : 2) * abs2(host(a)[I]), CartesianIndices(a))
    @test integrate(p, u .^ 2) ≈ norm²
    boundary === :dirichlet && @test maxabs(selectdim(u, d, gridsize(p)[d])) < 1e-12
    weak = divergence(p, gradient(p, a); noflux = true)
    boundary isa Real && (weak .-= boundary .* analyze(p, wall_source(p, selectdim(u, d, gridsize(p)[d]))))
    @test maxdiff(weak, laplacian(p, a)) < 1e-10 * maxabs(laplacian(p, a))

    x = map(host, cartesian_nodes(p))
    indices = 1:max(1, length(u) ÷ 30):length(u)
    @test maxdiff(evaluate(p, a, map(y -> y[indices], x)...), host(u)[indices]) < 1e-11

    # Independent: radial moments ∫ r^2k over the ball.
    r² = nodes(p)[d] .^ 2
    @test all(abs(integrate(p, r² .^ k .* one.(u)) - area(d - 1) / (2k + d)) < 1e-13 for k in 0:(L ÷ 2))
end

@testset "B^$d eigenvalues against Bessel roots" for d in (4, 5)
    println("B^$d, L = 10, degree 48: relative error of the first four eigenvalues, l = 0:10 step 5")
    for boundary in (:dirichlet, :neumann, 1.5)
        p = ball(d, 10, boundary; degree = 48)
        λ = laplacian_eigenvalues(p)
        for l in (0, 5, 10)
            shift = boundary === :neumann && l == 0      # λ = 0 is not a root k > 0
            shift && @test λ[1] == 0
            exact = -Float64.(roots(wall_function(d, l, p.domain.α), 4)) .^ 2
            computed = [λ[l + 1, ntuple(_ -> 1, d - 2)..., n + shift] for n in 1:4]
            errors = abs.(computed ./ exact .- 1)
            @printf("  %-10s l=%2d  %s\n", boundary, l, join((@sprintf("%.1e", e) for e in errors), " "))
            @test maximum(errors) < 1e-12
        end
    end
end

# u = exp(a·x), Δu = |a|² u, with inhomogeneous walls. Independent of the package.
@testset "B^$d Poisson" for (d, Ls) in ((4, (6, 10, 16)), (5, (6, 10, 14)))
    a = direction(d)
    println("B^$d, Δu - σu = f, u = exp(a·x), |a| = 1.3: max error (Neumann: up to the mean)")
    for L in Ls
        errors = map((:dirichlet, :neumann, 1.5)) do boundary
            p = ball(d, L, boundary)
            x = cartesian_nodes(p)
            u = exp.(dot_product(a, x))
            wall(f) = copy(selectdim(f, d, gridsize(p)[d]))
            uw, un = wall(u), wall(u .* dot_product(a, x))       # ∂u/∂r = (a·x) u at r = 1
            boundary === :neumann && (u = u .- integrate(p, u) / volume(d))
            data = boundary === :dirichlet ? uw : boundary === :neumann ? un : un .+ 1.5 .* uw
            f = sum(abs2, a) .* exp.(dot_product(a, x))
            shifted = boundary === :neumann ? 0.0 : maxdiff(solve_poisson(p, f .- 2 .* u; boundary = data, shift = 2), u)
            max(shifted, maxdiff(solve_poisson(p, f; boundary = data), u))
        end
        @printf("  L=%2d  Dirichlet %.1e  Neumann %.1e  Robin %.1e\n", L, errors...)
        L == last(Ls) && @test maximum(errors) < 1e-11
    end
    # The gradient against a u, in Cartesian components rebuilt from the frame.
    p = ball(d, last(Ls), :neumann)
    x = cartesian_nodes(p)
    u = exp.(dot_product(a, x))
    g = gradient(p, analyze(p, u))
    radial_error = maxdiff(g[1], u .* dot_product(a, x) ./ nodes(p)[d])
    norm_error = maxdiff(reduce((s, t) -> s .+ t, map(c -> c .^ 2, g)), sum(abs2, a) .* u .^ 2)
    @printf("  L=%2d  gradient: radial component %.1e, |∇u|² %.1e\n", last(Ls), radial_error, norm_error)
    @test radial_error < 1e-9 && norm_error < 1e-9
end

@testset "equations in B^$d, $boundary, $(nameof(ArrayType))" for (d, L, boundary, ArrayType) in (
        (4, 8, :dirichlet, Array), (4, 8, :neumann, Array), (5, 6, :dirichlet, Array), (5, 6, :neumann, Array),
        (4, 8, :dirichlet, DeviceArray), (5, 6, :neumann, DeviceArray),
    )
    p = ball(d, L, boundary; degree = 32, ArrayType)
    x, r = cartesian_nodes(p), nodes(p)[d]
    ξ, l = null_vector(d), 2
    k = roots(wall_function(d, l, p.domain.α), 2)
    mode(k) = ArrayType(Float64.(bessel_profile.(d, l, k .* big.(host(r))))) .* solid(ξ, l, x)

    # Independent: two exact eigenmodes.
    u0 = mode(k[1]) .+ 0.5 .* mode(k[2])
    exact(f) = f(Float64(k[1])) .* mode(k[1]) .+ 0.5 * f(Float64(k[2])) .* mode(k[2])
    heat_error = maxdiff(final(heat(p, 0.1), (u0,), 0.3; dt = 0.3)[1], exact(k -> exp(-0.03 * k^2)))
    u, v = final(wave(p), (u0, zero(u0)), 1.0; dt = 0.25)
    wave_error = max(maxdiff(u, exact(cos)), maxdiff(v, exact(k -> -k * sin(k))))

    # Energy of a pulse with every mode excited; ∇u from the grid gradient.
    pulse = (1 .- r .^ 2) .* exp.(-6 .* reduce((s, t) -> s .+ t, map((y, c) -> (y .- c) .^ 2, x, direction(d; size = 0.3))))
    energy(u, v) = integrate(p, (v .^ 2 .+ reduce((s, t) -> s .+ t, map(g -> g .^ 2, gradient(p, analyze(p, u))))) ./ 2)
    states = solve(wave(p), (pulse, zero(pulse)), (0.0, 4.0); dt = 0.25, saveat = 1.0).u
    energies = [energy(s...) for s in states[2:end]]
    initial = energy(synthesize(p, analyze(p, pulse)), zero(pulse))
    drift = maximum(abs, energies ./ initial .- 1)
    @printf("B^%d %s %s: heat %.1e, wave %.1e, energy drift %.1e\n", d, boundary, nameof(ArrayType), heat_error, wave_error, drift)
    @test heat_error < 1e-11 && wave_error < 1e-10 && drift < 1e-11

    # Low-degree w that meet the wall condition. For Dirichlet walls Δw = 0 there too, so
    # that the source vanishes on the wall: see "order reduction" below for what happens
    # if it does not.
    r² = r .^ 2 .* one.(u0)
    if boundary === :dirichlet
        # r^2j Y_l has Laplacian 2j (2l + 2j + d - 2) r^(2j-2) Y_l; D = d + 2l
        profile(D) = 1 .- 2 * (D + 2) / (D + 4) .* r² .+ D / (D + 4) .* r² .^ 2
        Δprofile(D) = 4D * (D + 2) / (D + 4) .* (r² .- 1)
        w, Δw = 0.6 .* profile(d) .+ 0.5 .* x[1] .* profile(d + 2), 0.6 .* Δprofile(d) .+ 0.5 .* x[1] .* Δprofile(d + 2)
    else
        w = 0.3 .* r² .* (2 .- r²) .+ 0.25 .* (3 .- r²) .* x[1]
        Δw = 0.3 .* (4d .- 4 * (d + 2) .* r²) .- 0.25 * (2d + 4) .* x[1]
    end
    @test all(>(3.5), temporal_order("B^$d $boundary $(nameof(ArrayType))", p, 0.3, w, Δw))
end

# Poisson on the device array against the closed form and against the host. solve_poisson
# goes through harmonic_extension for Dirichlet data and the wall load for the others.
@testset "B^$d Poisson, $boundary, $(nameof(DeviceArray))" for d in (4, 5), boundary in (:dirichlet, :neumann, 1.5)
    a = direction(d)
    solutions = map((Array, DeviceArray)) do ArrayType
        p = ball(d, 10, boundary; ArrayType)
        ax = dot_product(a, cartesian_nodes(p))
        u = exp.(ax)
        wall(f) = copy(selectdim(f, d, gridsize(p)[d]))
        data = boundary === :dirichlet ? wall(u) : boundary === :neumann ? wall(u .* ax) : wall(u .* ax .+ 1.5 .* u)
        v = solve_poisson(p, sum(abs2, a) .* u; boundary = data)
        @test v isa ArrayType{Float64, d}
        mean = boundary === :neumann ? integrate(p, u) / volume(d) : 0.0
        @test maxdiff(v, u .- mean) < 1e-8
        shifted = solve_poisson(p, (sum(abs2, a) - 2) .* u; boundary = data, shift = 2)
        @test maxdiff(shifted, u) < 1e-8
        host(v), host(shifted)
    end
    @test maxdiff(solutions[1][1], solutions[2][1]) < 1e-12
    @test maxdiff(solutions[1][2], solutions[2][2]) < 1e-12
end

# Stiff order reduction, docs/NOTES.md, "Order reduction at walls". With Dirichlet walls the
# Cox–Matthews stages lose accuracy when the wall value g(t) of the explicit term varies in
# time: order 3 in the maximum norm for a pointwise reaction, 5/2 for a gradient term
# (Hochbruck & Ostermann, SIAM J. Numer. Anal. 43, 2005, find 3 for a reaction and 5/2 for an
# integral term in 1D). The upper bounds are meant to fail when the stepper improves. Errors
# are against exact solutions.
@testset "order reduction at Dirichlet walls, $name" for (name, p) in (
        "BallPlan" => plan(BallDomain(4; degree = 40)), "B^4" => ball(4, 4; degree = 40),
    )
    d, x, ε = ndims(quadrature_weights(p)), cartesian_nodes(p), 0.3
    r = nodes(p)[d]
    r² = r .^ 2 .* one.(x[1])
    steps = (16, 32, 64)
    order(args...) = temporal_order("$name, " * args[1], p, ε, args[2:end]...; steps)

    w = (1 .- r²) .* (0.6 .+ 0.4 .* r² .+ 0.5 .* x[1])
    Δw = -0.4d .- 1.6 * (d + 2) .* r² .- (d + 2) .* x[1]
    @test maxdiff(solve_poisson(p, Δw), w) < 1e-12
    @test all(o -> 2.8 < o < 3.3, order("g(t) varies", w, Δw))

    # The cure: v = u - z with ε²Δz = -(harmonic extension of g), z = 0 on the wall, leaves
    # an explicit term that vanishes there. Here g(t) = -ε² cos(t) Δw.
    g = harmonic_extension(p, -ε^2 .* copy(selectdim(Δw, d, size(Δw, d))))
    z = solve_poisson(p, .-g ./ ε^2)
    @test maxabs(w .- z) > 0.1                       # v is not trivially zero
    exact(t) = cos(t) .* w
    function lifted!(dV, V, ctx, _, t)
        u, e = V[1] .+ cos(t) .* z, exact(t)
        dV[1] .= u .- u .^ 3 .- sin(t) .* w .- ε^2 .* cos(t) .* Δw .- e .+ e .^ 3 .- cos(t) .* g .+ sin(t) .* z
    end
    linear_part(λ, ds, _) = (ε^2 .* λ,)
    lifted = SpectralProblem(p, 1; symbol = linear_part, nonlinear! = lifted!)
    errors = [maxdiff(final(lifted, (w .- z,), 1.0; dt = 1 / k)[1] .+ cos(1.0) .* z, exact(1.0)) for k in steps]
    @test all(>(3.8), orders(errors))

    # A gradient term, c x·∇u = c r ∂u/∂r. Its wall value depends on the solution, so the
    # lift above does not apply.
    x∇w = -0.4 .* r² .- 1.6 .* r² .^ 2 .+ 0.5 .* x[1] .- 1.5 .* r² .* x[1]
    function advection!(dU, U, ctx, _, t)
        dU[1] .= 0.5 .* r .* gradient(ctx.plan, ctx.a[1])[1] .- sin(t) .* w .- cos(t) .* (ε^2 .* Δw .+ 0.5 .* x∇w)
    end
    advected = SpectralProblem(p, 1; symbol = linear_part, nonlinear! = advection!)
    gradient_errors = [maxdiff(final(advected, (w,), 1.0; dt = 1 / k)[1], exact(1.0)) for k in steps]
    @test all(o -> 2.3 < o < 2.7, orders(gradient_errors))
    @printf("%s: orders with the lift %s, with a gradient term %s\n", name, map(e -> join((@sprintf("%.2f", o) for o in orders(e)), " "), (errors, gradient_errors))...)
end

@testset "Float32, allocations, arguments" begin
    p = sphere(3, 12; T = Float32)
    a = ComplexF32.(random_coefficients(p))
    u = synthesize(p, a)
    @test eltype(u) == Float32 && maxdiff(analyze(p, u), a) < 1e-4

    for q in (plan(HypersphereDomain(4, 8); threaded = false), plan(HyperballDomain(4, 8); threaded = false))
        v, b = randn(gridsize(q)), zeros(ComplexF64, coeffsize(q))
        transform!() = (analyze!(b, q, v); synthesize!(v, q, b); nothing)
        transform!()
        @test (@allocated transform!()) < 2000        # reshape headers only
    end

    @test_throws ArgumentError HypersphereDomain(1, 4)
    @test_throws ArgumentError HypersphereDomain(3, 4; oversample = 0.5)
    @test_throws ArgumentError HyperballDomain(2, 4)
    @test_throws ArgumentError HyperballDomain(4, 4; boundary = :open)
    p = sphere(3, 4)
    @test_throws DimensionMismatch analyze(p, zeros(3, 3, 3))
    @test_throws ArgumentError evaluate(p, zeros(ComplexF64, coeffsize(p)), [0.0], [0.0])
end

end
