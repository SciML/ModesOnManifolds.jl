using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

module CylinderTests

using Test, ModesOnManifolds, LinearAlgebra, Printf
using ModesOnManifolds: gausslegendre
using JLArrays: JLArray
using OrdinaryDiffEq: OrdinaryDiffEq, ODEFunction, ODEProblem
using OrdinaryDiffEqBDF: OrdinaryDiffEqBDF

BLAS.set_num_threads(min(4, Threads.nthreads()))   # be modest on shared machines

# Independent of src/cylinder.jl: Bessel functions by power series in extended
# precision, and the exact Robin conditions of the disc and of the slab.
function besselj(m, x)
    x = big(x)
    term = (x / 2)^m / factorial(big(m))
    total = term
    for k in 1:200
        term *= -(x / 2)^2 / (k * (k + m))
        total += term
    end
    return total
end

function roots(f, count)
    found, x, step = BigFloat[], big"1e-6", big"0.05"
    while length(found) < count
        lo, hi = x, x + step
        if sign(f(lo)) != sign(f(hi))
            for _ in 1:120
                mid = (lo + hi) / 2
                sign(f(mid)) == sign(f(lo)) ? (lo = mid) : (hi = mid)
            end
            push!(found, lo)
        end
        x += step
    end
    return found
end

disc_condition(m, Bi) = isinf(Bi) ? x -> besselj(m, x) : x -> m * besselj(m, x) - x * besselj(m + 1, x) + Bi * besselj(m, x)
function slab_condition(B0, B1)
    isinf(B0) && isinf(B1) && return x -> sin(x) / x
    isinf(B0) && return x -> cos(x) + B1 * sin(x) / x
    isinf(B1) && return x -> cos(x) + B0 * sin(x) / x
    return x -> -x * sin(x) + (B0 + B1) * cos(x) + B0 * B1 * sin(x) / x
end
# Squared wavenumbers on the unit disc and the unit slab, the constant included.
disc_eigenvalues(m, Bi, n) = Float64.(m == 0 && Bi == 0 ? [0; roots(disc_condition(m, Bi), n - 1) .^ 2] : roots(disc_condition(m, Bi), n) .^ 2)
slab_eigenvalues(B0, B1, n) = Float64.(B0 == B1 == 0 ? [0; roots(slab_condition(B0, B1), n - 1) .^ 2] : roots(slab_condition(B0, B1), n) .^ 2)

@testset "the operator separates with three unequal Robin coefficients" begin
    # The weak form assembled over the (r, z) half-plane and its three walls at once,
    # without using any tensor structure and without src/cylinder.jl.
    R, H, k_r, k_z, h_side, h_base, h_top = 0.7, 4.9, 1.3, 130.0, 0.9, 25.0, 0.02
    x, w = gausslegendre(24)
    ρ, wρ, ζ = (x .+ 1) ./ 2, w ./ 2, x
    println("\nweak form assembled in (r, z), lowest 8 eigenvalues of order m against Bessel + slab roots")
    errors = map(Iterators.product(0:3, (4, 6, 8, 11))) do (m, nradial)
        exponents = [(i, j) for i in 0:(nradial - 1) for j in 0:14]
        legendre(j, t) = j == 0 ? (one(t), zero(t)) : begin
            p0, p1, d0, d1 = one(t), t, zero(t), one(t)
            for n in 1:(j - 1)
                p0, p1, d0, d1 = p1, ((2n + 1) * t * p1 - n * p0) / (n + 1), d1, d0 + (2n + 1) * p1
            end
            (p1, d1)
        end
        # r^m P_i(2r²/R² - 1) P_j(z)
        function radial(i, r)
            f, df = legendre(i, 2 * (r / R)^2 - 1)
            return (r / R)^m * f, (m == 0 ? 0.0 : m / R * (r / R)^(m - 1) * f) + (r / R)^m * df * 4r / R^2
        end
        value(e, r, t) = radial(e[1], r)[1] * legendre(e[2], t)[1]
        dr(e, r, t) = radial(e[1], r)[2] * legendre(e[2], t)[1]
        dz(e, r, t) = radial(e[1], r)[1] * legendre(e[2], t)[2] * 2 / H
        n = length(exponents)
        K, M = zeros(n, n), zeros(n, n)
        for (a, r̂) in enumerate(ρ), (b, t) in enumerate(ζ)
            r, W = R * r̂, wρ[a] * R * w[b] * H / 2 * R * r̂
            v, vr, vz = [value(e, r, t) for e in exponents], [dr(e, r, t) for e in exponents], [dz(e, r, t) for e in exponents]
            K .+= W .* (k_r .* (vr .* vr' .+ m^2 / r^2 .* v .* v') .+ k_z .* vz .* vz')
            M .+= W .* v .* v'
        end
        for (b, t) in enumerate(ζ)
            v = [value(e, R, t) for e in exponents]
            K .+= h_side * R * w[b] * H / 2 .* v .* v'
        end
        for (a, r̂) in enumerate(ρ), (t, h) in ((-1.0, h_base), (1.0, h_top))
            v = [value(e, R * r̂, t) for e in exponents]
            K .+= h * wρ[a] * R^2 * r̂ .* v .* v'
        end
        scale = 1 ./ sqrt.(diag(M))
        assembled = eigen(Symmetric(scale .* K .* scale'), Symmetric(scale .* M .* scale')).values[1:8]
        exact = sort(vec(k_r / R^2 .* disc_eigenvalues(m, h_side * R / k_r, 5) .+ k_z / H^2 .* slab_eigenvalues(h_base * H / k_z, h_top * H / k_z, 9)'))[1:8]
        maximum(abs.(assembled ./ exact .- 1))
    end
    for m in 0:3
        @printf("  m = %d  worst relative difference with 4, 6, 8, 11 radial functions: %.1e  %.1e  %.1e  %.1e\n", m, errors[m + 1, :]...)
        @test errors[m + 1, end] < 1e-10
    end
end

maxdiff(x, y) = maximum(abs, x .- y)
orders(errs) = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
show_errors(errs) = join((@sprintf("%.1e", e) for e in errs), "  ")
show_orders(errs) = join((@sprintf("%.2f", o) for o in orders(errs)), "  ")

# The target regime: k_z/k_r = 100, H/R = 7. Biot numbers are h R/k_r on the side and
# h H/k_z on the ends.
const R, H, KR, KZ, C = 0.5, 3.5, 2.0, 200.0, 3.0
function cylinder(M, N, J; Bi, ArrayType = Array, T = Float64, kw...)
    d = CylinderDomain(M, N, J; radius = R, height = H, k_r = KR, k_z = KZ, heat_capacity = C,
        h_side = Bi[1] * KR / R, h_base = Bi[2] * KZ / H, h_top = Bi[3] * KZ / H, kw...)
    return plan(d, ArrayType, T)
end
const TARGET = (0.01, 5.0, 0.05)
const CASES = ("target (0.01, 5, 0.05)" => TARGET, "all Bi = 5" => (5.0, 5.0, 5.0), "fixed base (0.01, Inf, 1)" => (0.01, Inf, 1.0),
    "fixed side (Inf, 1, 0.1)" => (Inf, 1.0, 0.1), "fixed ends (1, Inf, Inf)" => (1.0, Inf, Inf), "all fixed" => (Inf, Inf, Inf))

# Smooth field with exact derivatives, in x/R, y/R, z/H.
smooth(x, y, z) = exp(x / 2R) * cos(y / R + z / H)
∇smooth(x, y, z) = (exp(x / 2R) * cos(y / R + z / H) / 2R, -exp(x / 2R) * sin(y / R + z / H) / R, -exp(x / 2R) * sin(y / R + z / H) / H)
const SMOOTH_RATE = -(3 / 4 * KR / R^2 + KZ / H^2) / C    # 𝓛 smooth = rate * smooth

# Far-side temperatures for which T = smooth satisfies the wall conditions.
function smooth_walls(p)
    d = p.domain
    x, y, z = cartesian_nodes(p)
    T, g = smooth.(x, y, z), ∇smooth.(x, y, z)
    _, _, θ = nodes(p)
    radial = cos.(θ) .* getindex.(g, 1) .+ sin.(θ) .* getindex.(g, 2)
    side = (T .+ d.k_r / d.h_side .* radial)[end, :, :]
    base = (T .- d.k_z / d.h_base .* getindex.(g, 3))[:, 1, :]
    top = (T .+ d.k_z / d.h_top .* getindex.(g, 3))[:, end, :]
    return (; side, base, top)
end

# Coefficients of all modes with |a| about 1.
function some_coefficients(p)
    a = analyze(p, zero(p.grid))
    host = zeros(ComplexF64, size(a))
    for (m, q) in enumerate(p.disc), n in eachindex(q.λ), j in eachindex(p.slab.λ)
        host[n, j, m] = m == 1 ? sin(7.0n + 3j) : cis(1.0 * (n + 2j + 5m))
    end
    return copyto!(a, host)
end

@testset "transform and quadratic form, Bi = $Bi $(nameof(ArrayType))" for Bi in ((0.0, 0.0, 0.0), last.(CASES)...), ArrayType in (Array, JLArray)
    p = cylinder(4, 11, 10; Bi, ArrayType)
    d = p.domain
    a = some_coefficients(p)
    u = synthesize(p, a)
    @test u isa ArrayType
    @test maxdiff(analyze(p, u), a) < 1e-12
    @test integrate(p, one.(u)) ≈ π * R^2 * H
    count = reshape([m == 0 ? 1 : 2 for m in 0:4], 1, 1, :)
    @test integrate(p, u .^ 2) ≈ sum(count .* abs2.(Array(a)))
    # ∫ k|∇u|² + Σ h∮u² = -c Σ λ|a|² for a mixture of all modes: the operator is diagonal.
    gr, gθ, gz = gradient(p, a)
    energy = integrate(p, KR .* (gr .^ 2 .+ gθ .^ 2) .+ KZ .* gz .^ 2)
    host = Array(u)
    for (face, values, h) in ((:side, host[end, :, :], d.h_side), (:base, host[:, 1, :], d.h_base), (:top, host[:, end, :], d.h_top))
        if isinf(h)
            @test maximum(abs, values) < 1e-12 * maximum(abs, host)
        else
            energy += h * sum(face_nodes(p, face)[3] .* vec(values) .^ 2)
        end
    end
    @test energy ≈ -C * sum(count .* Array(laplacian_eigenvalues(p)) .* abs2.(Array(a))) rtol = 1e-12
end

@testset "round trip at higher resolution, Float32" begin
    println("\nround trip of coefficients of size 1 in all modes")
    for (M, N, J) in ((8, 32, 32), (16, 64, 64), (32, 128, 128)), Bi in (TARGET, (Inf, Inf, Inf))
        p = cylinder(M, N, J; Bi)
        a = some_coefficients(p)
        err = maxdiff(analyze(p, synthesize(p, a)), a)
        @printf("  M = %2d N = %3d J = %3d  Bi = %-18s %.1e\n", M, N, J, Bi, err)
        @test err < 1e-10
    end
    single = cylinder(8, 16, 16; Bi = TARGET, T = Float32)
    u = Float32.(smooth.(cartesian_nodes(single)...))
    v = synthesize(single, analyze(single, u))
    @test eltype(v) == Float32 && maxdiff(v, u) < 2e-5
end

@testset "eigenvalues against Bessel and slab roots" begin
    println("\neigenvalues -λ c = k_r x²/R² + k_z β²/H²: worst relative error over m = 0:3, radial 1:4, axial 1:4")
    biots = ((0.0, 0.0, 0.0), (0.01, 0.01, 0.01), (5.0, 5.0, 5.0), (Inf, Inf, Inf), TARGET, (Inf, 0.0, 5.0), (0.0, Inf, 0.01), (1e-9, 0.0, 0.0))
    for Bi in biots
        discs = [disc_eigenvalues(m, Bi[1], 4) for m in 0:3]
        slabs = slab_eigenvalues(Bi[2], Bi[3], 4)
        errs = map((16, 20, 28, 36)) do N
            λ = laplacian_eigenvalues(cylinder(3, N, N; Bi))
            maximum(0:3) do m
                exact = KR / R^2 .* discs[m + 1] .+ KZ / H^2 .* slabs'
                maximum(abs.((-C .* λ[1:4, 1:4, m + 1] .- exact) ./ max.(exact, 1e-300))[exact .> 0])
            end
        end
        @printf("  Bi = %-20s N = J = 16, 20, 28, 36:  %s\n", Bi, show_errors(errs))
        @test errs[end] < 1e-11
        Bi == (0.0, 0.0, 0.0) && @test laplacian_eigenvalues(cylinder(3, 12, 12; Bi))[1, 1, 1] == 0
    end
end

@testset "values, gradient, evaluate on a smooth field" begin
    points = (R .* [0.0, 0.3, -0.5, 0.6, 0.0], R .* [0.0, 0.1, 0.7, -0.8, 0.0], H .* [0.5, 0.4, 0.0, 1.0, 0.0])
    println("\nsmooth field, max errors (evaluate includes the centre and the axis)")
    table = map((6, 10, 14, 18)) do N
        p = cylinder(N, N, N; Bi = TARGET)
        x, y, z = cartesian_nodes(p)
        θ = nodes(p)[3]
        a = analyze(p, smooth.(x, y, z))
        g = ∇smooth.(x, y, z)
        gx, gy, gz = ntuple(i -> getindex.(g, i), 3)
        exact = (cos.(θ) .* gx .+ sin.(θ) .* gy, cos.(θ) .* gy .- sin.(θ) .* gx, gz)
        row = (; N, value = maxdiff(synthesize(p, a), smooth.(x, y, z)), gradient = maximum(maxdiff.(gradient(p, a), exact)),
            evaluate = maxdiff(evaluate(p, a, points...), smooth.(points...)))
        @printf("  M = N = J = %2d  value %.1e  gradient %.1e  evaluate %.1e\n", row...)
        row
    end
    @test table[end].value < 1e-12 && table[end].gradient < 1e-10 && table[end].evaluate < 1e-12
end

@testset "steady state, inhomogeneous data on all three faces" begin
    println("\nsteady conduction, T = exp(x/2R)cos(y/R + z/H), max error")
    for (name, Bi) in CASES
        errs = map((4, 8, 12, 16, 20)) do N
            p = cylinder(N, N, N; Bi)
            T = smooth.(cartesian_nodes(p)...)
            maxdiff(solve_poisson(p, SMOOTH_RATE .* T; smooth_walls(p)...), T)
        end
        @printf("  %-26s M = N = J = 4, 8, 12, 16, 20:  %s\n", name, show_errors(errs))
        @test errs[end] < 1e-11 && errs[3] < errs[1] / 1e4
    end
    # Helmholtz, and insulated walls.
    p = cylinder(16, 16, 16; Bi = (Inf, 5.0, Inf))
    T = smooth.(cartesian_nodes(p)...)
    @test maxdiff(solve_poisson(p, (SMOOTH_RATE - 7) .* T; shift = 7, smooth_walls(p)...), T) < 1e-11
    p = cylinder(4, 16, 24; Bi = (0.0, 0.0, 0.0))
    _, z, _ = nodes(p)
    T = cos.(π .* z ./ H) .* one.(p.grid)
    @test maxdiff(solve_poisson(p, -(KZ / C * (π / H)^2) .* T), T) < 1e-11
end

# J_m(x r/R) cos(mθ) times the slab eigenfunction, an exact mode of the cylinder.
function exact_mode(p, m, x, β, Bi)
    r, z, θ = map(Array, nodes(p))
    slab = isinf(Bi[2]) ? sin.(β .* z ./ H) : cos.(β .* z ./ H) .+ Bi[2] / β .* sin.(β .* z ./ H)
    return Float64.(besselj.(m, x .* r ./ R)) .* slab .* cos.(m .* θ)
end

@testset "a single mode decays exactly in one step" begin
    println("\nheat decay of one exact mode in one step, relative error")
    for Bi in (TARGET, (5.0, Inf, 0.01), (Inf, 1.0, 5.0)), m in (0, 2)
        x = Float64(roots(disc_condition(m, Bi[1]), 2)[2])
        β = Float64(roots(slab_condition(Bi[2], Bi[3]), 2)[2])
        rate = (KR * x^2 / R^2 + KZ * β^2 / H^2) / C
        errs = map((10, 20, 30)) do N
            p = cylinder(m, N, N; Bi)
            u0 = exact_mode(p, m, x, β, Bi)
            u = solve(cylinder_problem(p), (u0,), (0.0, 1 / rate); dt = 1 / rate).u[end][1]
            maxdiff(u, exp(-1) .* u0) / maximum(abs, u0)
        end
        @printf("  Bi = %-18s m = %d  N = J = 10, 20, 30:  %s\n", Bi, m, show_errors(errs))
        @test errs[end] < 1e-12
    end
end

@testset "time-varying wall data, temporal order" begin
    # T = cos(ωt) smooth, with a source and data on all faces moving. The slowest rate
    # is about 1, the fastest about -λ_max below.
    ω, tf = 3.0, 1.0
    println("\nT = cos(3t) smooth to t = 1, all data moving, M = N = J = 14: max error with 5, 10, 20, 40, 80 steps")
    for (name, Bi) in CASES
        p = cylinder(14, 14, 14; Bi)
        W, walls = smooth.(cartesian_nodes(p)...), smooth_walls(p)
        source!(q, T, ctx, _, t) = (q .= C .* (-ω * sin(ω * t) - SMOOTH_RATE * cos(ω * t)) .* W)
        moving = map(g -> (t -> cos(ω * t) .* g), walls)
        exact = cos(ω * tf) .* W
        final_lift = wall_lift(p; map(g -> g(tf), moving)...)
        steps = (5, 10, 20, 40, 80)
        problem = cylinder_problem(p; source!, moving...)
        etd = [maxdiff(solve(problem, (W,), (0.0, tf); dt = tf / n).u[end][1] .+ final_lift, exact) for n in steps]
        @printf("  %-26s |λ| <= %.0e\n", name, -minimum(laplacian_eigenvalues(p)))
        @printf("      ETDRK4  %s   orders %s\n", show_errors(etd), show_orders(etd))
        for order in 2:4
            errs = [maxdiff(cylinder_imex(p, W, (0.0, tf); dt = tf / n, order, source!, moving...), exact) for n in steps]
            @printf("      BDF%d    %s   orders %s\n", order, show_errors(errs), show_orders(errs))
            # Averaged: the error of BDF3 changes sign in some cases.
            @test sum(orders(errs)[2:4]) / 3 > order - 0.3
        end
        @test orders(etd)[end] > 2.8
    end
    println("  ETDRK4 against resolution (order reduction by the wall load)")
    for (name, Bi) in CASES[[1, 2, 3]], N in (14, 28, 42)
        p = cylinder(14, N, N; Bi)
        W, walls = smooth.(cartesian_nodes(p)...), smooth_walls(p)
        source!(q, T, ctx, _, t) = (q .= C .* (-ω * sin(ω * t) - SMOOTH_RATE * cos(ω * t)) .* W)
        moving = map(g -> (t -> cos(ω * t) .* g), walls)
        final_lift = wall_lift(p; map(g -> g(tf), moving)...)
        errs = [maxdiff(solve(cylinder_problem(p; source!, moving...), (W,), (0.0, tf); dt = tf / n).u[end][1] .+ final_lift, cos(ω * tf) .* W) for n in (10, 20, 40, 80)]
        @printf("      %-26s N = J = %d  |λ| <= %.0e  %s   orders %s\n", name, N, -minimum(laplacian_eigenvalues(p)), show_errors(errs), show_orders(errs))
        @test orders(errs)[end] > 2.8
    end
end

@testset "rim with incompatible data" begin
    println("\nsteady state, side g = 0, base g = 1, top g = 0, axisymmetric: error against N = J = 128 with N = J = 8, 16, 32, 64")
    r, z = R .* [0.0, 0.4, 0.8], H .* [0.2, 0.5, 0.05]
    interior(sys, x, base, w) = temperature_operator(sys, (r, z, zero(r))) * x .+ wall_feedthrough(sys, :base, face_nodes(sys.plan, :base), (r, z, zero(r))) * base
    for (name, Bi) in ("Robin side 1, Robin base 5" => (1.0, 5.0, 0.05), "Robin side 1, fixed base" => (1.0, Inf, 0.05), "fixed side, fixed base" => (Inf, Inf, 0.05))
        solutions = map((8, 16, 32, 64, 128)) do N
            p = cylinder(0, N, N; Bi)
            sys = modal_system(p)
            nodes_ = face_nodes(p, :base)
            base = ones(length(nodes_[1]))
            x = -(wall_operator(sys, :base) * base) ./ sys.D
            flow = face_flow(sys, :base)
            rim = ([R], [0.0], [0.0])
            (; interior = interior(sys, x, base, nodes_[3]), flow = flow.state' * x + flow.base' * base,
                rim = (temperature_operator(sys, rim) * x .+ wall_feedthrough(sys, :base, nodes_, rim) * base)[1])
        end
        reference = solutions[end]
        println("  ", name)
        for (what, error) in ("interior points" => s -> maxdiff(s.interior, reference.interior), "rim temperature" => s -> abs(s.rim - reference.rim),
                "base heat flow, relative" => s -> abs(s.flow / reference.flow - 1))
            errs = [error(s) for s in solutions[1:4]]
            @printf("    %-26s %s   orders in N %s\n", what, show_errors(errs), show_orders(errs))
            what == "interior points" && @test errs[4] < errs[1]
        end
    end
end

# Quadrature on the base with nodes unrelated to the plan: Gauss in r², equispaced in θ
# with an offset.
function foreign_base_points(nr, nθ)
    x, w = gausslegendre(nr)
    r = R .* sqrt.((x .+ 1) ./ 2)
    θ = 2π .* (0:(nθ - 1)) ./ nθ .+ 0.123
    return repeat(r, nθ), repeat(θ; inner = nr), repeat(w .* (R^2 / 4 * 2π / nθ), nθ)
end
foreign_side_points(nz, nθ) = begin
    x, w = gausslegendre(nz)
    θ = 2π .* (0:(nθ - 1)) ./ nθ .+ 0.4
    repeat(H .* (x .+ 1) ./ 2, nθ), repeat(θ; inner = nz), repeat(w .* (H / 2 * R * 2π / nθ), nθ)
end

@testset "export: operators agree with the plan, Bi = $Bi" for (_, Bi) in CASES
    p = cylinder(4, 12, 12; Bi)
    sys = modal_system(p)
    a = some_coefficients(p)
    x = pack_state(sys, a)
    @test maxdiff(unpack_state(sys, x), a) < 1e-14
    @test sum(abs2, x) ≈ integrate(p, synthesize(p, a) .^ 2)
    @test sys.D .* x ≈ pack_state(sys, laplacian(p, a))
    r, z, θ = map(vec, map(q -> Array(q .* one.(p.grid)), nodes(p)))
    grid = (r, z, θ)
    @test temperature_operator(sys, grid) * x ≈ vec(synthesize(p, a))
    walls = smooth_walls(p)
    T = smooth.(cartesian_nodes(p)...)
    @test source_operator(sys, (grid..., vec(p.quadrature .* one.(p.grid)))) * vec(T) ≈ source_load(sys, T)
    @test source_operator(sys) ≈ source_load(sys, one.(T))
    lift = zero(vec(T))
    for face in (:side, :base, :top)
        B = wall_operator(sys, face)
        @test B * vec(walls[face]) ≈ pack_state(sys, wall_load(p; (face => walls[face],)...))
        lift .+= wall_feedthrough(sys, face, face_nodes(p, face), grid) * vec(walls[face])
    end
    @test maxdiff(lift, vec(wall_lift(p; walls...))) < 1e-12

    # Steady state: temperatures, pointwise flux and total flow from the read-outs.
    p = cylinder(12, 18, 18; Bi)
    sys, walls, T = modal_system(p), smooth_walls(p), smooth.(cartesian_nodes(p)...)
    # The same data at foreign points of the base give the same forcing.
    d = p.domain
    s, φ, w = points = foreign_base_points(16, 32)
    slope = getindex.(∇smooth.(s .* cos.(φ), s .* sin.(φ), 0.0), 3)
    g = smooth.(s .* cos.(φ), s .* sin.(φ), 0.0) .- d.k_z / d.h_base .* slope
    forcing = wall_operator(sys, :base) * vec(walls.base)
    @test maxdiff(wall_operator(sys, :base, points) * g, forcing) < 1e-10 * maximum(abs, forcing)

    load = sum(wall_operator(sys, f) * vec(walls[f]) for f in (:side, :base, :top))
    x = -(load .+ source_load(sys, -C * SMOOTH_RATE .* T)) ./ sys.D
    centre = ([0.0, 0.2R], [H / 2, 0.3H], [0.0, 1.0])
    centre_T = temperature_operator(sys, centre) * x .+ sum(wall_feedthrough(sys, face, face_nodes(p, face), centre) * vec(walls[face]) for face in (:side, :base, :top))
    @test maxdiff(centre_T, smooth.(centre[1] .* cos.(centre[3]), centre[1] .* sin.(centre[3]), centre[2])) < 1e-10
    flux = flux_operator(sys, :base, points[1:2]) * x
    if isfinite(d.h_base)
        flux .+= d.h_base .* (sum(wall_feedthrough(sys, face, face_nodes(p, face), (s, zero(s), φ)) * vec(walls[face]) for face in (:side, :base, :top)) .- g)
    else
        flux .+= sum(flux_feedthrough(sys, :base, face, face_nodes(p, face), points[1:2]) * vec(walls[face]) for face in (:side, :base, :top))
    end
    @test maxdiff(flux, KZ .* slope) < 1e-8 * maximum(abs, KZ .* slope)
end

# T = A r² + B z² + z/H + 1 with a uniform source: polynomial, so everything is exact.
@testset "export: total face flows in a steady state" begin
    A, B = 0.7, -0.4
    q = -(4KR * A + 2KZ * B)
    exact = (; side = -KR * 2A * R * 2π * R * H, base = KZ / H * π * R^2, top = -KZ * (2B * H + 1 / H) * π * R^2)
    println("\ntotal flow through side, base, top in a steady state with a uniform source, relative error")
    for (name, Bi) in CASES
        p = cylinder(2, 6, 6; Bi)
        d, sys = p.domain, modal_system(p)
        points = (; side = foreign_side_points(7, 6), base = foreign_base_points(6, 5), top = foreign_base_points(7, 8))
        T(r, z) = A * r^2 + B * z^2 + z / H + 1
        g = (; side = T.(R, points.side[1]) .+ 2KR * A * R / d.h_side, base = T.(points.base[1], 0.0) .- KZ / H / d.h_base,
            top = T.(points.top[1], H) .+ KZ * (2B * H + 1 / H) / d.h_top)
        x = -(sum(wall_operator(sys, f, points[f]) * g[f] for f in keys(g)) .+ source_operator(sys) .* q) ./ sys.D
        errs = map(keys(g)) do face
            flow = face_flow(sys, face; points...)
            Q = flow.state' * x + sum(flow[f]' * g[f] for f in keys(g)) + flow.source * q
            abs(Q / exact[face] - 1)
        end
        @printf("  %-26s %s\n", name, show_errors(errs))
        @test maximum(errs) < 1e-10
    end
end

@testset "export: energy balance" begin
    println("\n|d/dt heat - q V + Σ face flows| relative to the largest term, arbitrary state and data")
    for (name, Bi) in ("insulated" => (0.0, 0.0, 0.0), CASES...), (M, N, J) in ((2, 10, 14), (3, 24, 32))
        p = cylinder(M, N, J; Bi)
        sys = modal_system(p)
        x, q = [sin(1.0 * k^2) / k for k in 1:length(sys)], 1.7
        points = (; side = foreign_side_points(9, 8), base = foreign_base_points(5, 7), top = face_nodes(p, :top))
        g = map(data -> [sin(2.0k) for k in eachindex(data[3])], points)
        dx = sys.D .* x .+ sum(wall_operator(sys, f, points[f]) * g[f] for f in keys(g)) .+ source_operator(sys) .* q
        flows = map(keys(g)) do face
            flow = face_flow(sys, face; points...)
            flow.state' * x + sum(flow[f]' * g[f] for f in keys(g)) + flow.source * q
        end
        e, supply = heat_operator(sys), q * π * R^2 * H
        residual = abs(e' * dx - supply + sum(flows)) / maximum(abs, (e' * dx, supply, flows...))
        @printf("  %-26s M = %d N = %d J = %d (%4d states)  %.1e\n", name, M, N, J, length(sys), residual)
        @test residual < 1e-11
        # The terms are the physical ones: all of the heat, ∮h(T - g), and any source.
        u = synthesize(p, unpack_state(sys, x))
        @test e' * x ≈ C * integrate(p, u)
        if all(isfinite, Bi)
            d, (s, φ, w) = p.domain, face_nodes(p, :base)
            direct = d.h_base * (sum(w .* (face_temperature_operator(sys, :base, (s, φ)) * x)) - sum(points.base[3] .* g.base))
            @test isapprox(flows[2], direct; atol = 1e-11 * supply)
            @test e' * source_load(sys, exp.(u)) ≈ integrate(p, exp.(u))
        end
    end
end

@testset "export: stiff ODE solver against the package's steppers" begin
    # Contact at the base with a moving, slightly non-axisymmetric temperature, weak
    # convection elsewhere, a uniform source switched on smoothly. No exact solution.
    p = cylinder(3, 16, 16; Bi = TARGET)
    sys = modal_system(p)
    s, φ, w = face_nodes(p, :base)
    base(t) = sin(4t) .* (1 .+ 0.1 .* (s ./ R) .* cos.(φ) .+ 0.05 .* (s ./ R) .^ 2 .* sin.(2 .* φ))
    top(t) = 0.3 * t
    q(t) = 20 * t^2
    B, Btop, S = wall_operator(sys, :base), wall_operator(sys, :top) * ones(length(s)), source_operator(sys)
    rhs!(dx, x, _, t) = (dx .= sys.D .* x .+ B * base(t) .+ Btop .* top(t) .+ S .* q(t); nothing)
    jacobian!(J, x, _, t) = (J .= Diagonal(sys.D); nothing)
    f = ODEFunction(rhs!; jac = jacobian!, jac_prototype = Diagonal(copy(sys.D)))
    tf = 1.0
    problem = ODEProblem(f, zeros(length(sys)), (0.0, tf))
    println("\nexport with ", length(sys), " states, |λ| from ", @sprintf("%.2g to %.2g", extrema(abs, sys.D)...), ", against cylinder_imex and ETDRK4")
    reference = OrdinaryDiffEq.solve(problem, OrdinaryDiffEq.Rodas5P(); abstol = 1e-12, reltol = 1e-12)
    states = Dict("Rodas5P, 1e-12" => reference.u[end])
    for tol in (1e-6, 1e-9)
        sol = OrdinaryDiffEq.solve(problem, OrdinaryDiffEqBDF.FBDF(); abstol = tol, reltol = tol)
        states["FBDF, $tol"] = sol.u[end]
        @printf("  FBDF, tolerance %.0e: %d steps\n", tol, sol.stats.naccept)
    end
    shaped(t) = reshape(base(t), gridsize(p)[1], :)
    source!(dU, U, ctx, _, t) = (dU .= q(t))
    drive = (; source!, base = shaped, top)
    everywhere = temperature_operator(sys, map(vec, map(x -> x .* one.(p.grid), nodes(p))))
    T = everywhere * reference.u[end]
    fields = Dict(name => everywhere * x for (name, x) in states)
    for n in (50, 200)
        fields["cylinder_imex BDF4, $n steps"] = vec(cylinder_imex(p, zero(p.grid), (0.0, tf); dt = tf / n, drive...))
        fields["ETDRK4, $n steps"] = vec(solve(cylinder_problem(p; drive...), (zero(p.grid),), (0.0, tf); dt = tf / n).u[end][1])
    end
    for name in sort(collect(keys(fields)))
        @printf("  %-32s max difference from Rodas5P %.1e\n", name, maxdiff(fields[name], T))
    end
    @test maxdiff(fields["cylinder_imex BDF4, 200 steps"], T) < 1e-7
    @test maxdiff(fields["ETDRK4, 200 steps"], T) < 1e-7
end

@testset "export: reduced angular orders" begin
    p = cylinder(8, 16, 12; Bi = TARGET)
    full = modal_system(p)
    s, φ, w = face_nodes(p, :base)
    # Nearly axisymmetric contact: an off-centre warm spot.
    g = 1 .+ 0.2 .* exp.(-4 .* ((s .* cos.(φ) ./ R .- 0.2) .^ 2 .+ (s .* sin.(φ) ./ R) .^ 2))
    grid = map(vec, map(x -> x .* one.(p.grid), nodes(p)))
    steady(sys) = -(wall_operator(sys, :base) * g) ./ sys.D
    x = steady(full)
    T = temperature_operator(full, grid) * x
    centre = (zeros(3), H .* [0.1, 0.5, 1.0], zeros(3))
    println("\nkeeping orders 0:m of an 8-order export, off-centre contact temperature")
    for m in (0, 1, 2, 4)
        sys = modal_system(p; orders = m)
        k = 1:length(sys)
        @test sys.D == full.D[k] && wall_operator(sys, :base) == wall_operator(full, :base)[k, :]
        y = steady(sys)
        err = maxdiff(temperature_operator(sys, grid) * y, T)
        bound = maximum(abs, discarded_orders(sys, reshape(g, gridsize(p)[1], :)))
        axis = maxdiff(temperature_operator(sys, centre) * y, temperature_operator(full, centre) * x)
        flow = abs(face_flow(sys, :base).state' * y - face_flow(full, :base).state' * x)
        @printf("  m = %d  %4d of %d states  max error %.1e <= discarded data %.1e   axis %.1e  base flow %.1e\n", m, length(sys), length(full), err, bound, axis, flow)
        @test err <= bound && axis < 1e-12 && flow < 1e-10
    end
end

# Ports.

port_domain(M, N, J; Bi = (0.05, 0.0, 0.2)) = CylinderDomain(M, N, J; radius = R, height = H, k_r = KR, k_z = KZ, heat_capacity = C,
    h_side = Bi[1] * KR / R, h_base = Bi[2] * KZ / H, h_top = Bi[3] * KZ / H)

# Contact on a strip of the base, |x| <= 0.8R unless given: hat functions of an nx x ny grid of nodes that
# follows the edge of the disc, with Gauss points in each cell.
const STRIP = 0.8R
function strip_ports(nx, ny; k = 5, from = -STRIP, to = STRIP)
    g, w = gausslegendre(k)
    x, y, entries = Float64[], Float64[], Vector{Tuple{Int, Float64}}[]
    for cx in 1:(nx - 1), cy in 1:(ny - 1), a in 1:k, b in 1:k
        s, t = (1 + g[a]) / 2, (1 + g[b]) / 2
        px, η = from + (to - from) * (cx - 1 + s) / (nx - 1), -1 + 2 * (cy - 1 + t) / (ny - 1)
        half = sqrt(R^2 - px^2)
        weight = w[a] * w[b] / ((nx - 1) * (ny - 1)) * (to - from) / 2 * half
        push!(x, px)
        push!(y, half * η)
        push!(entries, [(cx + (cy - 1) * nx, weight * (1 - s) * (1 - t)), (cx + 1 + (cy - 1) * nx, weight * s * (1 - t)),
            (cx + cy * nx, weight * (1 - s) * t), (cx + 1 + cy * nx, weight * s * t)])
    end
    W = zeros(length(x), nx * ny)
    for (q, row) in enumerate(entries), (i, value) in row
        W[q, i] += value
    end
    return x, y, W
end

@testset "ports: relations, energy balance, contact on part of the base" begin
    x, y, W = strip_ports(11, 10)
    d = port_domain(6, 12, 12)
    full, reduced = cylinder_ports(d, x, y, W), cylinder_ports(d, x, y, W; states = 150)
    @test sum(full.area) ≈ 2 * (STRIP * sqrt(R^2 - STRIP^2) + R^2 * asin(STRIP / R))
    @test iszero(full.S) && iszero(full.S_Q) && iszero(full.S_T)
    volume = π * R^2 * H
    println("\nports: |d/dt heat - Q - Σj + loss| relative to the largest term, arbitrary state and inputs")
    for (name, e) in ("full" => full, "reduced" => reduced)
        n, p = length(e.D), length(e.area)
        @test size(e.B) == (n, p) && size(e.C) == (p, n) && size(e.S) == (p, p) && all(<=(0), e.D)
        @test e.C ≈ C * volume .* e.B'
        a, j, Q, T_air = [sin(1.0k^2) / k for k in 1:n], [cos(3.0k) for k in 1:p], 2.3, 0.7
        da = e.D .* a .+ e.B * j .+ e.s .* Q .+ e.b .* T_air
        loss = e.loss.C' * a + e.loss.S' * j + e.loss.S_Q * Q + e.loss.S_T * T_air
        residual = abs(e.heat' * da - Q - sum(j) + loss) / maximum(abs, (e.heat' * da, Q, sum(j), loss))
        @printf("  %-8s %5d states  %.1e\n", name, n, residual)
        @test residual < 1e-12
        # Equilibrium with the ambient, everywhere and in every read-out.
        a = -e.b ./ e.D
        @test maxdiff(e.C * a .+ e.S_T, 1) < 1e-11
        samples = sample_operator(e, [0.0, 0.3R, R], [0.0, 0.2R, 0.0], [H / 2, 0.0, H])
        @test maxdiff(samples.C * a .+ samples.S_T, 1) < 1e-11
    end
    @test reduced.S ≈ reduced.S' && minimum(eigvals(Symmetric(reduced.S))) > -1e-12 * maximum(reduced.S)
    @test length(reduced.D) <= 150
    # The loss is ∮h(T - T_air) of the older read-outs.
    sys = modal_system(d)
    @test full.loss.C ≈ sqrt(volume) .* (face_flow(sys, :side).state .+ face_flow(sys, :top).state)

    # A contact coefficient on the caller's side reproduces a Robin base in the operator.
    d, h = port_domain(2, 8, 8), 5 * KZ / H
    s, φ, w = face_nodes(d, :base)
    e = cylinder_ports(d, s .* cos.(φ), s .* sin.(φ), Matrix(Diagonal(w)))
    contact = e.B * Diagonal(h .* w) * e.C
    robin = modal_system(port_domain(2, 8, 8; Bi = (0.05, 5.0, 0.2)))
    @test eigvals(Symmetric(Matrix(Diagonal(e.D)) .- contact)) ≈ sort(robin.D)
    e = cylinder_ports(d, x, y, W)
    partial = eigvals(Symmetric(Matrix(Diagonal(e.D)) .- e.B * Diagonal(h .* e.area) * e.C))
    @test maximum(e.D) > maximum(partial) > maximum(robin.D)
    @printf("  slowest rate: insulated base %.4f, contact on the strip %.4f, contact on the whole base %.4f\n", maximum(e.D), maximum(partial), maximum(robin.D))
    @test_throws ArgumentError cylinder_ports(port_domain(2, 8, 8; Bi = (1.0, 1.0, 1.0)), x, y, W)
end

@testset "ports: wall temperature under a smooth non-uniform flux, all modes, no static correction" begin
    # Exact steady solution J_m(κr/R) cos(mθ) Z(z) with Robin side and top.
    Bi = (0.8, 0.0, 0.2)
    waves = [(m, Float64(roots(disc_condition(m, Bi[1]), n)[n])) for (m, n) in ((0, 1), (0, 2), (2, 1), (3, 2))]
    γ(κ) = κ * H / R * sqrt(KR / KZ)
    Z(κ, ζ) = cosh(γ(κ) * (1 - ζ)) + Bi[3] / γ(κ) * sinh(γ(κ) * (1 - ζ))
    dZ(κ) = -γ(κ) * sinh(γ(κ)) - Bi[3] * cosh(γ(κ))
    mode(m, κ, r, θ) = Float64(besselj(m, κ * r / R)) * cos(m * θ)
    s, φ, w = face_nodes(port_domain(12, 40, 2), :base)
    X, Y = s .* cos.(φ), s .* sin.(φ)
    flux = sum(-KZ / H .* mode.(m, κ, s, φ) .* (dZ(κ) / Z(κ, 0)) for (m, κ) in waves)
    exact = sum(mode.(m, κ, s, φ) for (m, κ) in waves)
    errs = map((8, 12, 16, 20, 24, 28)) do N
        e = cylinder_ports(port_domain(min(N, 12), N, N; Bi), X, Y, Matrix(Diagonal(w)))
        maxdiff(e.C * (-(e.B * (flux .* w)) ./ e.D), exact) / maximum(abs, exact)
    end
    println("\nsteady wall temperature under a smooth non-uniform flux, all modes, S = 0, relative max error")
    println("  N = J = 8, 12, 16, 20, 24, 28:  ", show_errors(errs))
    @test errs[end] < 1e-11 && errs[4] < errs[1] / 1e5
end

@testset "ports: uniform flux on a strip with sharp edges" begin
    # 140 points across: the rule must resolve the modes, not only the ports.
    x, y, W = strip_ports(11, 10; k = 14)
    line = collect(range(0, 0.999R, 200))
    points = (line, zero(line), zero(line))                                  # across the edge at 0.8R
    solutions = map((8, 16, 32, 64)) do N
        e = cylinder_ports(port_domain(N, N, N), x, y, W)
        a = -(e.B * e.area) ./ e.D
        (; port = e.C * a, wall = sample_operator(e, points...).C * a, centre = (sample_operator(e, [0.0], [0.0], [H / 2]).C * a)[1])
    end
    reference = solutions[end]
    println("\nsteady state, flux only on |x| < 0.8R of the base: relative error against M = N = J = 64 with 8, 16, 32")
    for (name, error) in ("port averages, max" => q -> maxdiff(q.port, reference.port), "wall temperature along y = 0, max" => q -> maxdiff(q.wall, reference.wall),
            "centre of the cylinder" => q -> abs(q.centre - reference.centre))
        errs = [error(q) / maximum(abs, reference.port) for q in solutions[1:3]]
        @printf("  %-34s %s   orders %s\n", name, show_errors(errs), show_orders(errs))
        @test errs[3] < errs[1] / 4
    end
    # The same with 50 points across, against the fine rule.
    port(N, points) = (e = cylinder_ports(port_domain(N, N, N), points...); e.C * (-(e.B * e.area) ./ e.D))
    changes = [maxdiff(port(N, strip_ports(11, 10)), port(N, (x, y, W))) / maximum(abs, reference.port) for N in (16, 24, 32, 48)]
    println("  error from a rule with 50 points across, N = 16, 24, 32, 48: ", show_errors(changes))
    @test changes[2] < 1e-4
end

@testset "ports: dropped modes with and without static correction" begin
    x, y, W = strip_ports(11, 10)
    d = port_domain(12, 16, 16)
    full = cylinder_ports(d, x, y, W)
    τ = C * H^2 / KZ
    # Flow switched on at t = 0, uneven over the ports; a uniform source; everything exact in time.
    j = full.area .* (1 .+ 0.5 .* sin.(1:length(full.area)))
    Q = 0.5 * sum(j)
    grown(e, t) = (F = e.B * j .+ e.s .* Q; isinf(t) ? -F ./ e.D : expm1.(e.D .* t) ./ e.D .* F)
    centre(e) = sample_operator(e, [0.0], [0.0], [H / 2])
    println("\nmax port temperature error relative to the largest port temperature, $(length(full.D)) states in full, after a step in flow and source")
    println("  times in units of c H²/k_z;  each entry: without S / with S")
    times = (0.001, 0.01, 0.1, 1.0, Inf)
    steady = Float64[]
    for states in (25, 50, 100, 200, 400, 800)
        e = cylinder_ports(d, x, y, W; states)
        row = map(times) do t
            u, a = full.C * grown(full, t), grown(e, t)
            without = e.C * a
            maxdiff(without, u) / maximum(abs, u), maxdiff(without .+ e.S * j .+ e.S_Q .* Q, u) / maximum(abs, u)
        end
        push!(steady, row[end][2])
        @printf("  %4d states  %s\n", length(e.D), join((@sprintf("t=%g: %.1e/%.1e", t, e1, e2) for (t, (e1, e2)) in zip(times, row)), "  "))
        T, a = centre(full).C * grown(full, 0.1τ), grown(e, 0.1τ)
        c = centre(e)
        @printf("               centre temperature at t = 0.1: %.1e / %.1e\n", abs.((c.C * a .- T)[1] / T[1]), abs.((c.C * a .+ c.S * j .+ c.S_Q .* Q .- T)[1] / T[1]))
    end
    @test maximum(steady) < 1e-11
    for N in (12, 16, 24)
        seconds = @elapsed e = cylinder_ports(port_domain(N, N, N), x, y, W; states = 200)
        @printf("  building ports from M = N = J = %d (%d states, %d kept, %d points, %d ports): %.2f s\n", N, length(e.system), length(e.D), size(W)..., seconds)
    end
end

@testset "ports: uniform temperature, scaling with the heat capacity" begin
    x, y, W = strip_ports(14, 8; from = -0.7R, to = 0.85R)
    d = port_domain(8, 14, 14)
    ring = [(ρ * cos(φ), ρ * sin(φ), z) for ρ in (0.0, 0.5R, R) for φ in (0.0, 1.0, 4.0) for z in (0.0, 0.3H, H)]
    points = ntuple(i -> getindex.(ring, i), 3)
    T0 = 298.15
    println("\nuniform T0 = 298.15 with Q = 0, j = 0, T_air = T0: relative errors of ports, samples, |da/dt| / max|D a|, loss / (h A T0)")
    for kw in ((;), (; states = 300), (; states = 20), (; orders = 4, states = 300), (; orders = 0, states = 5))
        e = cylinder_ports(d, x, y, W; kw...)
        a = -e.b .* T0 ./ e.D
        @test a ≈ T0 .* e.uniform
        samples = sample_operator(e, points...)
        errs = (maxdiff(e.C * a .+ e.S_T .* T0, T0) / T0, maxdiff(samples.C * a .+ samples.S_T .* T0, T0) / T0,
            maximum(abs, e.D .* a .+ e.b .* T0) / maximum(abs, e.D .* a), abs(e.loss.C' * a + e.loss.S_T * T0) / (T0 * (d.h_side * 2π * R * H + d.h_top * π * R^2)))
        @printf("  %-32s %4d states  %s   largest |S_T| %.1e\n", kw, length(e.D), show_errors(errs), maximum(abs, e.S_T))
        @test maximum(errs) < 1e-12
    end

    f = 7.3
    heavier = CylinderDomain(8, 14, 14; radius = R, height = H, k_r = KR, k_z = KZ, heat_capacity = f * C, d.h_side, d.h_base, d.h_top)
    for kw in ((;), (; states = 100), (; orders = 4, states = 300))
        e, g = cylinder_ports(d, x, y, W; kw...), cylinder_ports(heavier, x, y, W; kw...)
        @test e.kept == g.kept
        same(a, b) = maxdiff(a, b) <= 1e-12 * maximum(abs, a)
        @test all(same(getfield(e, name), f .* getfield(g, name)) for name in (:D, :B, :s, :b))
        @test all(same(getfield(e, name), getfield(g, name)) for name in (:C, :S, :S_Q, :S_T, :uniform, :area))
        @test same(f .* e.heat, g.heat) && same(f .* e.bound.ramp, g.bound.ramp) && same(e.bound.jump, g.bound.jump)
        @test all(same(e.loss[name], g.loss[name]) for name in (:C, :S, :S_Q, :S_T))
        p, q = sample_operator(e, points...), sample_operator(g, points...)
        @test all(same(p[name], q[name]) for name in (:C, :S, :S_Q, :S_T))
    end
end

@testset "ports: truncation bound and size target" begin
    # Off-centre strip over most of the base, 112 ports, uneven flow with cos and sin parts.
    x, y, W = strip_ports(14, 8; from = -0.7R, to = 0.85R)
    τ = C * H^2 / KZ
    centres(e) = (W' * x ./ e.area ./ R, W' * y ./ e.area ./ R)
    uneven(e) = (X = centres(e); e.area .* (1 .+ 0.4 .* X[1] .+ 0.3 .* X[2] .+ 0.2 .* X[1] .* X[2]))
    d = port_domain(16, 16, 16)
    full = cylinder_ports(d, x, y, W)
    j, p = uneven(full), length(full.area)
    v = [j; 0.5 * sum(j); 0.0]
    @printf("\ncontact on %.0f%% of the base, off centre, %d ports, %d modes in full (M = N = J = 16)\n", 100 * sum(full.area) / (π * R^2), p, length(full.D))
    steady = full.C * (-(full.B * j .+ full.s .* v[p + 1]) ./ full.D)
    size_ = maximum(abs, steady)

    # What the bound does not cover: the polynomial space itself, steady state.
    rule = strip_ports(14, 8; from = -0.7R, to = 0.85R, k = 12)
    averages(N, points) = (e = cylinder_ports(port_domain(N, N, N), points...); e.C * (-(e.B * j .+ e.s .* v[p + 1]) ./ e.D))
    reference = averages(48, rule)
    @printf("  not in the bound: steady port error of N = 12, 16, 24 against N = 48: %s;  5-point rule at N = 16: %.1e\n",
        show_errors([maxdiff(averages(N, rule), reference) / size_ for N in (12, 16, 24)]), maxdiff(averages(16, (x, y, W)), averages(16, rule)) / size_)

    # Open loop, exact in time: jump of all inputs at t = 0, and a ramp of the same size over τ/10.
    inputs(e) = [e.B e.s e.b]
    static(e) = [e.S e.S_Q e.S_T]
    after_jump(e, t) = e.C * (expm1.(e.D .* t) ./ e.D .* (inputs(e) * v)) .+ static(e) * v
    in_ramp(e, t, rate) = e.C * ((expm1.(e.D .* t) ./ e.D .- t) ./ e.D .* (inputs(e) * (rate .* v))) .+ static(e) * (rate * t .* v)
    println("  max port error (bound for any inputs of this size / for this pattern), relative to the largest steady port temperature; times in c H²/k_z")
    choices = ((; orders = 4, states = 100), (; orders = 4, states = 300), (; states = 100), (; states = 300))
    for kw in choices
        e = cylinder_ports(d, x, y, W; kw...)
        pattern = truncation_bound(e, v)
        entries = map((0.001, 0.01, 0.1)) do t
            err = abs.(after_jump(e, t * τ) .- after_jump(full, t * τ))
            bound = exp(e.bound.slowest * t * τ) .* (e.bound.jump * abs.(v))
            @test all(err .<= bound .+ 1e-12 * size_)
            sharper = exp(pattern.slowest * t * τ) .* pattern.jump
            @test all(err .<= sharper .+ 1e-12 * size_) && all(sharper .<= bound .* (1 + 1e-9))
            @sprintf("jump t=%g: %.1e (%.1e / %.1e)", t, maximum(err) / size_, maximum(bound) / size_, maximum(sharper) / size_)
        end
        rate = 10 / τ
        worst = maximum(t -> maxdiff(in_ramp(e, t * τ, rate), in_ramp(full, t * τ, rate)), (0.003, 0.01, 0.03, 0.1))
        bound = e.bound.ramp * abs.(rate .* v)
        @test worst <= rate * maximum(pattern.ramp) + 1e-12 * size_ <= maximum(bound) + 2e-12 * size_
        @printf("  %-28s %3d states, slowest dropped rate %.0f per c H²/k_z\n      %s  ramp: %.1e (%.1e / %.1e)\n", kw, length(e.D), -e.bound.slowest * τ, join(entries, "  "), worst / size_, maximum(bound) / size_, rate * maximum(pattern.ramp) / size_)
    end

    # Closed loop: contact with a plate of uneven temperature, j = -h A (u - plate), from zero.
    println("  closed loop, contact Bi = h H/k_z = 5 with an uneven plate: max port error and max error on the axis, relative to the plate")
    X = centres(full)
    plate = 1 .+ 0.4 .* X[1] .+ 0.3 .* X[2] .+ 0.2 .* X[1] .* X[2]
    G = 5 * KZ / H .* full.area
    axis = (zeros(5), zeros(5), H .* [0.0, 0.25, 0.5, 0.75, 1.0])
    function coupled(e)
        # u = K (C a + S G plate), K = (I + S G)^-1
        K = inv(I + e.S * Diagonal(G))
        A = Diagonal(e.D) - e.B * Diagonal(G) * K * e.C
        forcing = e.B * (G .* (plate .- K * (e.S * (G .* plate))))
        F = eigen(A)
        weights = F.vectors \ forcing
        samples = sample_operator(e, axis...)
        return function (t)
            a = real.(F.vectors * (expm1.(F.values .* t) ./ F.values .* weights))
            u = K * (e.C * a .+ e.S * (G .* plate))
            u, samples.C * a .+ samples.S * (G .* (plate .- u))
        end
    end
    exact = coupled(cylinder_ports(d, x, y, W))
    for kw in choices
        e = coupled(cylinder_ports(d, x, y, W; kw...))
        rows = map((0.001, 0.01, 0.1, 1.0)) do t
            (u, T), (u_, T_) = exact(t * τ), e(t * τ)
            @sprintf("t=%g: %.1e, %.1e", t, maxdiff(u, u_), maxdiff(T, T_))
        end
        @printf("  %-28s %s\n", kw, join(rows, "   "))
    end
end

@testset "ports: no FFT backend needed" begin
    code = """
    using ModesOnManifolds
    x, y = [0.1, 0.0], [0.0, 0.2]
    e = cylinder_ports(CylinderDomain(2, 6, 6; h_side = 1, h_top = 1), x, y, [0.1 0.0; 0.0 0.1]; states = 20)
    sample_operator(e, [0.0], [0.0], [0.5])
    face_flow(modal_system(CylinderDomain(2, 6, 6; h_side = 1)), :side)
    print(any(m -> nameof(m) === :FFTW, values(Base.loaded_modules)))
    """
    @test readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`) == "false"
end

@testset "stepping and wall data on JLArray" begin
    for Bi in (TARGET, (Inf, 1.0, Inf))
        run(ArrayType) = begin
            p = cylinder(3, 10, 10; Bi, ArrayType)
            walls = map(ArrayType, smooth_walls(cylinder(3, 10, 10; Bi)))
            moving = map(g -> (t -> cos(t) .* g), walls)
            source!(q, T, ctx, _, t) = (q .= T .- T .^ 3)
            T0 = sin.(cartesian_nodes(p)[1])
            (solve(cylinder_problem(p; source!, moving...), (T0,), (0.0, 0.2); dt = 0.05).u[end][1],
                cylinder_imex(p, T0, (0.0, 0.2); dt = 0.05, source!, moving...),
                solve_poisson(p, T0; walls...))
        end
        for (device, host) in zip(run(JLArray), run(Array))
            @test device isa JLArray
            @test maxdiff(Array(device), host) < 1e-11
        end
    end
end

# Flat solid torus: disc of radius R times a circle of length H.
solid_torus(M, N, J; Bi, kw...) = cylinder(M, N, J; Bi = (Bi, 0.0, 0.0), periodic = true, kw...)

@testset "solid torus: eigenvalues, Bessel roots and Fourier wavenumbers" begin
    println("\nsolid torus, -λ c = k_r x²/R² + k_z (2πk/H)²: worst relative error over m = 0:3, radial 1:4, k = -4:4")
    for Bi in (0.0, 1e-9, 0.01, 5.0, Inf)
        discs = [disc_eigenvalues(m, Bi, 4) for m in 0:3]
        circle = [(2π * k)^2 for k in (0, 1, 1, 2, 2, 3, 3, 4, 4)]
        errs = map((16, 20, 28, 36)) do N
            λ = laplacian_eigenvalues(solid_torus(3, N, 4; Bi))
            @test size(λ, 2) == 9
            maximum(0:3) do m
                exact = KR / R^2 .* discs[m + 1] .+ KZ / H^2 .* circle'
                maximum(abs.((-C .* λ[1:4, :, m + 1] .- exact) ./ max.(exact, 1e-300))[exact .> 0])
            end
        end
        @printf("  Bi = %-6s N = 16, 20, 28, 36:  %s\n", Bi, show_errors(errs))
        @test errs[end] < 1e-11
    end
    @test count(==(0), laplacian_eigenvalues(solid_torus(0, 12, 4; Bi = 0.0))) == 1
end

@testset "solid torus: transform and quadratic form, Bi = $Bi $(nameof(ArrayType))" for Bi in (0.0, 5.0, Inf), ArrayType in (Array, JLArray)
    p = solid_torus(4, 11, 5; Bi, ArrayType)
    a = some_coefficients(p)
    u = synthesize(p, a)
    @test maxdiff(analyze(p, u), a) < 1e-12
    @test integrate(p, one.(u)) ≈ π * R^2 * H
    count = reshape([m == 0 ? 1 : 2 for m in 0:4], 1, 1, :)
    gr, gθ, gz = gradient(p, a)
    energy = integrate(p, KR .* (gr .^ 2 .+ gθ .^ 2) .+ KZ .* gz .^ 2)
    isinf(Bi) || (energy += p.domain.h_side * sum(face_nodes(p, :side)[3] .* vec(Array(u)[end, :, :]) .^ 2))
    @test energy ≈ -C * sum(count .* Array(laplacian_eigenvalues(p)) .* abs2.(Array(a))) rtol = 1e-12
end

@testset "solid torus: a single mode decays exactly in one step" begin
    for Bi in (0.0, 0.3, Inf), m in (0, 2), k in (0, 3)
        x = Float64(roots(disc_condition(m, Bi), 2)[2])
        rate = (KR * x^2 / R^2 + KZ * (2π * k / H)^2) / C
        p = solid_torus(m, 30, 4; Bi)
        r, z, θ = nodes(p)
        u0 = Float64.(besselj.(m, x .* r ./ R)) .* cos.(2π * k .* z ./ H .+ 0.4) .* cos.(m .* θ)
        u = solve(cylinder_problem(p), (u0,), (0.0, 1 / rate); dt = 1 / rate).u[end][1]
        @test maxdiff(u, exp(-1) .* u0) < 1e-12 * maximum(abs, u0)
    end
end

# A helix plus a field with all wavenumbers in z, with 𝓛 and the gradient by hand.
const WAVE = 2π / H
helix(x, y, z) = exp(x / 2R) * cos(y / R + WAVE * z)
packet(x, y, z) = exp(x / 2R) * cos(y / R) * exp(sin(WAVE * z))
periodic_field(x, y, z) = helix(x, y, z) + packet(x, y, z)
conduction(x, y, z) = -(3 / 4 * KR / R^2 + KZ * WAVE^2) / C * helix(x, y, z) +
    (-3 / 4 * KR / R^2 + KZ * WAVE^2 * (cos(WAVE * z)^2 - sin(WAVE * z))) / C * packet(x, y, z)
∇periodic(x, y, z) = (periodic_field(x, y, z) / 2R,
    -exp(x / 2R) / R * (sin(y / R + WAVE * z) + sin(y / R) * exp(sin(WAVE * z))),
    WAVE * (-exp(x / 2R) * sin(y / R + WAVE * z) + cos(WAVE * z) * packet(x, y, z)))

function periodic_side(p)
    g = ∇periodic.(cartesian_nodes(p)...)
    θ = nodes(p)[3]
    radial = cos.(θ) .* getindex.(g, 1) .+ sin.(θ) .* getindex.(g, 2)
    return (periodic_field.(cartesian_nodes(p)...) .+ KR / p.domain.h_side .* radial)[end, :, :]
end

@testset "solid torus: manufactured fields and steady states" begin
    println("\nsolid torus, manufactured field with side data, max errors for M = N = J = 4, 8, 12, 16, 20")
    points = (R .* [0.0, 0.3, -0.5, 0.6], R .* [0.0, 0.1, 0.7, -0.8], H .* [0.5, -0.4, 1.7, 0.0])
    fields = map((4, 8, 12, 16, 20)) do N
        p = solid_torus(N, N, N; Bi = 5.0)
        x, y, z = cartesian_nodes(p)
        θ, a, g = nodes(p)[3], analyze(p, periodic_field.(x, y, z)), ∇periodic.(x, y, z)
        gx, gy, gz = ntuple(i -> getindex.(g, i), 3)
        exact = (cos.(θ) .* gx .+ sin.(θ) .* gy, cos.(θ) .* gy .- sin.(θ) .* gx, gz)
        maximum(maxdiff.(gradient(p, a), exact)), maxdiff(evaluate(p, a, points...), periodic_field.(points...))
    end
    println("  gradient             ", show_errors(first.(fields)))
    println("  evaluate, any z      ", show_errors(last.(fields)))
    @test fields[end][1] < 1e-10 && fields[end][2] < 1e-11
    for Bi in (0.01, 5.0, Inf), shift in (0, 7)
        errs = map((4, 8, 12, 16, 20)) do N
            p = solid_torus(N, N, N; Bi)
            x, y, z = cartesian_nodes(p)
            T = periodic_field.(x, y, z)
            maxdiff(solve_poisson(p, conduction.(x, y, z) .- shift .* T; shift, side = periodic_side(p)), T)
        end
        @printf("  Poisson Bi = %-4s shift %d  %s\n", Bi, shift, show_errors(errs))
        @test errs[end] < 1e-11 && errs[3] < errs[1] / 1e3
    end
    # Insulated: T has no flux through the side and zero mean.
    p = solid_torus(4, 12, 20; Bi = 0.0)
    r, z, θ = nodes(p)
    ρ, φ = r ./ R, WAVE .* z
    T = cos.(φ) .* (ρ .^ 2 .- ρ .^ 4 ./ 2) .+ sin.(φ) .* cos.(θ) .* (ρ .- ρ .^ 3 ./ 3) .+ exp.(sin.(φ))
    f = (KR / R^2 .* (cos.(φ) .* (4 .- 8 .* ρ .^ 2) .- 8 / 3 .* sin.(φ) .* cos.(θ) .* ρ) .+
        KZ * WAVE^2 .* (exp.(sin.(φ)) .* (cos.(φ) .^ 2 .- sin.(φ)) .- (T .- exp.(sin.(φ))))) ./ C
    @test maxdiff(solve_poisson(p, f), T .- integrate(p, T) / (π * R^2 * H)) < 1e-12
end

@testset "solid torus: heat and Allen–Cahn, generic stepper" begin
    # c ∂t T = k_r Δ_disc T + k_z T_zz + A (T - T³), dealiased. Conduction is weak enough for
    # the field to keep its structure.
    A, tf, kr, kz = 30.0, 0.3, 0.5, 2.0
    torus(M, N, J; Bi, ArrayType = Array) = plan(CylinderDomain(M, N, J; radius = R, height = H, k_r = kr, k_z = kz,
        heat_capacity = C, h_side = Bi * kr / R, periodic = true, oversample = 2), ArrayType)
    allen_cahn!(q, T, ctx, _, t) = (q .= A .* (T .- T .^ 3))
    # Data that depend on z alone, in an insulated torus: the package's one-dimensional torus.
    p = torus(3, 8, 24; Bi = 0.0)
    line = plan(TorusDomain((H,), (gridsize(p)[2],); oversample = 2))
    start(z) = 0.6 * sin(WAVE * z) + 0.3 * cos(2WAVE * z + 1) + 0.1
    z = nodes(p)[2]
    u = solve(cylinder_problem(p; source! = allen_cahn!), (start.(z) .* one.(p.grid),), (0.0, tf); dt = tf / 50).u[end][1]
    reduced = SpectralProblem(line, 1; symbol = (λ, ds, _) -> (kz / C .* λ,), nonlinear! = (dU, U, ctx, _, t) -> (dU[1] .= A / C .* (U[1] .- U[1] .^ 3)))
    v = solve(reduced, (start.(nodes(line)[1]),), (0.0, tf); dt = tf / 50).u[end][1]
    @printf("\nsolid torus, Allen–Cahn with data in z alone against TorusDomain: %.1e, T from %.2f to %.2f\n", maxdiff(u, reshape(v, 1, :, 1)), extrema(v)...)
    @test minimum(v) < -0.5 && maximum(v) > 0.5
    @test maxdiff(u, reshape(v, 1, :, 1)) < 1e-12

    # Three-dimensional data: order in time, and refinement in space.
    initial(p) = ((r, z, θ) = nodes(p); ρ = r ./ R; W = WAVE .* z;
        0.5 .* cos.(W) .* (1 .- ρ .^ 2) .^ 2 .+ 0.8 .* sin.(W .+ 1) .* (1 .- ρ .^ 2) .^ 2 .* ρ .* cos.(θ))
    points = (R .* [0.0, 0.3, -0.5, 0.6], R .* [0.0, 0.1, 0.7, -0.8], H .* [0.5, 0.4, 0.9, 0.0])
    run(p, n; ArrayType = Array) = solve(cylinder_problem(p; source! = allen_cahn!), (ArrayType(Array(initial(p))),), (0.0, tf); dt = tf / n).u[end][1]
    for Bi in (0.0, 0.5)
        p = torus(10, 20, 14; Bi)
        reference = run(p, 640)
        errs = [maxdiff(run(p, n), reference) for n in (20, 40, 80, 160)]
        fine = torus(14, 28, 20; Bi)
        space = maxdiff(evaluate(p, analyze(p, reference), points...), evaluate(fine, analyze(fine, run(fine, 640)), points...))
        @printf("  Allen–Cahn Bi = %.1f  20, 40, 80, 160 steps %s  orders %s;  against a finer basis %.1e, T from %.2f to %.2f\n", Bi, show_errors(errs), show_orders(errs), space, extrema(reference)...)
        @test maximum(reference) - minimum(reference) > 0.5
        @test orders(errs)[end] > 3.7
        @test space < 1e-6
    end
    device = torus(4, 10, 6; Bi = 0.5, ArrayType = JLArray)
    host = torus(4, 10, 6; Bi = 0.5)
    @test maxdiff(Array(run(device, 10; ArrayType = JLArray)), run(host, 10)) < 1e-12

    # Heat with moving side data, T = cos(3t) times the manufactured field.
    for Bi in (0.5, Inf)
        p = solid_torus(14, 16, 16; Bi)
        x, y, z = cartesian_nodes(p)
        W, L, g = periodic_field.(x, y, z), conduction.(x, y, z), periodic_side(p)
        heat!(q, T, ctx, _, t) = (q .= C .* (-3 * sin(3t) .* W .- cos(3t) .* L))
        errs = [maxdiff(cylinder_imex(p, W, (0.0, 1.0); dt = 1 / n, source! = heat!, side = t -> cos(3t) .* g), cos(3) .* W) for n in (20, 40, 80)]
        @printf("  heat, moving side data, BDF4, Bi = %-4s 20, 40, 80 steps  %s  orders %s\n", Bi, show_errors(errs), show_orders(errs))
        @test orders(errs)[end] > 3.7
    end
end

@testset "solid torus: export and what has no meaning, Bi = $Bi" for Bi in (0.5, Inf)
    p = solid_torus(12, 14, 12; Bi)
    sys = modal_system(p.domain)
    side = face_nodes(p, :side)
    g = vec(periodic_side(p))
    # Steady state without source, by the export and by the plan.
    x = -(wall_operator(sys, :side) * g) ./ sys.D
    r, z, θ = nodes(p)
    points = map(vec, (r .* one.(p.grid), z .* one.(p.grid), θ .* one.(p.grid)))
    T = temperature_operator(sys, points) * x .+ wall_feedthrough(sys, :side, side, points) * g
    @test maxdiff(T, vec(solve_poisson(p, zero(p.grid); side = periodic_side(p)))) < 1e-11
    # d/dt heat = q V - outflow, for any state.
    y, q = sin.(1:length(sys)), 1.7
    flow, e = face_flow(sys, :side), heat_operator(sys)
    rate = e' * (sys.D .* y .+ wall_operator(sys, :side) * g .+ source_operator(sys) .* q)
    outflow = flow.state' * y + flow.side' * g + flow.source * q
    @test rate ≈ q * π * R^2 * H - outflow rtol = 1e-10
    @test all(iszero, face_flow(sys, :base).state) && isempty(face_nodes(p, :top)[1])

    @test_throws ArgumentError wall_load(p; base = 1.0)
    @test_throws ArgumentError wall_load(p; top = 1.0)
    @test_throws ArgumentError cylinder_ports(p.domain, [0.1], [0.0], ones(1, 1))
    @test_throws ArgumentError CylinderDomain(2, 4, 4; periodic = true, h_base = 1)
    @test_throws ArgumentError CylinderDomain(2, 4, 4; periodic = true, h_top = Inf)
end

@testset "timings" begin
    println("\ntimings, $(Threads.nthreads()) threads, $(BLAS.get_num_threads()) BLAS threads, best of 20; size of the export")
    for (M, N, J) in ((4, 16, 24), (16, 48, 64))
        p = cylinder(M, N, J; Bi = TARGET)
        u = smooth.(cartesian_nodes(p)...)
        a = analyze(p, u)
        best(f) = (f(); minimum(@elapsed(f()) for _ in 1:20) * 1e3)
        stepper = ETDStepper(cylinder_problem(p; base = t -> sin(t), source! = (q, T, ctx, _, t) -> (q .= T)), 1e-3)
        state = to_coefficients(p, (u,))
        @printf("  M = %2d N = %2d J = %2d  grid %-14s  analyze %.3f ms  synthesize %.3f ms  ETDRK4 step with wall data %.2f ms\n",
            M, N, J, gridsize(p), best(() -> analyze!(a, p, u)), best(() -> synthesize!(u, p, a)), best(() -> step!(stepper, state, 0.0)))
        analyze!(a, p, u), synthesize!(u, p, a)
        @test (@allocated analyze!(a, p, u)) == 0 && (@allocated synthesize!(u, p, a)) == 0
    end
    for (M, N, J) in ((0, 8, 12), (0, 12, 16), (0, 16, 24), (2, 8, 12), (2, 12, 16), (4, 16, 24), (8, 32, 48))
        sys = modal_system(cylinder(M, N, J; Bi = TARGET))
        B = wall_operator(sys, :base)
        @printf("  export M = %d N = %2d J = %2d: %5d states, B_base %d x %d (%.2f MB), |λ| in [%.2g, %.2g]\n", M, N, J, length(sys), size(B)..., sizeof(B) / 1e6, extrema(abs, sys.D)...)
    end
end

end # module
