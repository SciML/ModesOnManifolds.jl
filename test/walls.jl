# Domains with walls, against exact solutions. Included by runtests.jl.

@variables r z θ1 θ2 s
const Dr, Dz = Differential(r), Differential(z)
diff_(x) = Symbolics.expand_derivatives(x)
at(f, pairs...) = Symbolics.substitute(f, Dict(pairs...))
value(f, xs, point, T = 0.0) = Symbolics.build_function(f, t, xs...; expression = Val(false))(T, point...) |> Float64
wall_system(eqs, bcs, xs, Ω, fields, ps = []; T = 0.1) =
    PDESystem(eqs, bcs, [Tuple(xs) ∈ Ω, t ∈ Interval(0.0, T)], [t; xs], fields, ps; name = :walled)
steady_system(eqs, bcs, xs, Ω, fields, ps = []) = PDESystem(eqs, bcs, [Tuple(xs) ∈ Ω], xs, fields, ps; name = :walled)
insulated(Ω, op = u) = [NormalDerivative(Γ)(op(t, Γ)) ~ 0 for Γ in boundarypieces(Ω)]
function refuses(f, message)
    try
        f()
    catch e
        occursin(message, sprint(showerror, e)) || @info "another error" expected = message got = sprint(showerror, e)
        return e isa ArgumentError && occursin(message, sprint(showerror, e))
    end
    return false
end

# Laplacian and squared gradient from the volume element and the scale of each coordinate.
laplacian(f, J, scales) = diff_(sum(Differential(q)(J / h^2 * Differential(q)(f)) for (q, h) in scales) / J)
product(f, g, scales) = diff_(sum(Differential(q)(f) * Differential(q)(g) / h^2 for (q, h) in scales))

const ball, cylinder, pipe = SolidBall(), SolidCylinder(1.0, 2.0), SolidCylinder(1.0, 2.0; periodic = true)
const ring, annulus, ball4 = SolidTorus(3.0, 1.0), Annulus(1.0, 2.0), SolidBall(4)
const R = 3 + r * cos(θ)
# coordinates, resolution, J and scales, a point inside and one on every wall
const geometry = Dict(
    ball => ([θ, φ, r], (; L = 6), r^2 * sin(θ), [θ => r, φ => r * sin(θ), r => 1], [(0.4, 0.7, 0.5), (0.4, 0.7, 1.0)]),
    cylinder => ([r, z, θ], (; M = 3, N = 16, J = 24), r, [r => 1, z => 1, θ => r],
        [(0.5, 0.8, 0.3), (1.0, 0.8, 0.3), (0.5, 0.0, 0.3), (0.5, 2.0, 0.3)]),
    pipe => ([r, z, θ], (; M = 3, N = 14, J = 8), r, [r => 1, z => 1, θ => r], [(0.5, 0.8, 0.3), (1.0, 0.8, 0.3)]),
    ring => ([r, θ, φ], (; N = 16, K = 4), r * R, [r => 1, θ => r, φ => R], [(0.5, 0.4, 0.9), (1.0, 0.4, 0.9)]),
    annulus => ([r, θ], (; M = 4, N = 24), r, [r => 1, θ => r], [(1.4, 0.4), (1.0, 0.4), (2.0, 0.4)]),
    ball4 => ([θ1, θ2, φ, r], (; L = 4, degree = 10), r^3 * sin(θ1)^2 * sin(θ2), [θ1 => r, θ2 => r * sin(θ1), φ => r * sin(θ1) * sin(θ2), r => 1],
        [(0.5, 0.4, 0.9, 0.3), (0.5, 0.4, 0.9, 1.0)]))

# Conditions `α ∂u/∂n + β u = data` that a field `w` satisfies, one `(α, β)` for each face, spelled with coordinates.
function conditions(Ω, op, w, kinds; time = [t])
    xs = geometry[Ω][1]
    return map(collect(ModesOnManifolds.wall_ends(Ω)), kinds) do (j, position, _, sign), (α, β)
        trace, q = op(time..., map(i -> i == j ? position : xs[i], eachindex(xs))...), Differential(xs[j])
        α * sign * q(trace) + β * trace ~ at(diff_(α * sign * q(w) + β * w), xs[j] => position)
    end
end
error_at(sol, U, w, xs, points, T...) =
    maximum(p -> abs(sol(T..., p...; dv = U) - value(w, xs, p, T...)), points)

@testset "walls" begin

@testset "homogeneous walls, both spellings and coordinate systems" begin
    disc = SpectralDiscretization(ball, t; L = 4, degree = 20)
    Γ = boundarypiece(ball, :wall)
    X = u(t, x, y, z)
    ρ = sqrt(x^2 + y^2 + z^2)
    for (U, xs, w0, bc) in ((u(t, θ, φ, r), [θ, φ, r], sin(π * r) / r, u(t, θ, φ, 1) ~ 0),
            (u(t, θ, φ, r), [θ, φ, r], sin(π * r) / r, u(t, Γ) ~ 0), (X, [x, y, z], sin(π * ρ) / ρ, u(t, Γ) ~ 0))
        prob = discretize(wall_system([Dt(U) ~ κ * Δ(U)], [u(0, xs...) ~ w0, bc], xs, ball, [U], [κ => 0.1]; T = 1.0), disc)
        sol = solve(prob; dt = 1.0)
        @test prob.problem.nonlinear! === nothing
        @test maxdiff(final(sol, U), exp(-0.1π^2) .* sol[U][1, :, :, :]) < 1e-10
    end
    # an insulated wall keeps constants and the mean
    for Ω in keys(geometry)
        xs, resolution = geometry[Ω]
        U = u(t, xs...)
        prob = discretize(wall_system([Dt(U) ~ Δ(U) + 2], [u(0, xs...) ~ 1; insulated(Ω)], xs, Ω, [U]), SpectralDiscretization(Ω, t; resolution...))
        @test maxdiff(final(solve(prob; dt = 0.05), U), 1.2) < 1e-10
    end
end

@testset "Δ and ∂φ together" begin
    k = 4.493409457909064       # tan(k) = k: the mode of degree 1 that is zero on the wall
    mode(φ) = (sin(k * r) / (k * r)^2 - cos(k * r) / (k * r)) * sin(θ) * cos(φ)
    U = u(t, θ, φ, r)
    for rhs in (Δ(Dφ(U)), Dφ(Δ(U)), Dφ(div(κ * ∇(U))))
        prob = discretize(wall_system([Dt(U) ~ 0.1 * rhs], [u(0, θ, φ, r) ~ mode(φ), u(t, θ, φ, 1) ~ 0], [θ, φ, r], ball, [U], [κ => 1.0]; T = 1.0),
            SpectralDiscretization(ball, t; L = 4, degree = 24))
        @test prob.problem.nonlinear! === nothing
        @test error_at(solve(prob; dt = 1.0), U, mode(φ - 0.1k^2 * t), [θ, φ, r], [(0.4, 0.7, 0.5), (1.4, 2.0, 0.9)], 1.0) < 1e-9
    end
end

@testset "steady: flux, Robin and fixed data on $(nameof(typeof(Ω)))" for (Ω, w) in (
        ball => r^2 * (1 + sin(θ) * cos(θ) * cos(φ)), cylinder => z + z^2 + r^2 + r * z * cos(θ), pipe => r^2 + r * cos(θ),
        ring => R * cos(φ) + r^2, annulus => r^2 + (r + 1 / r) * cos(θ), ball4 => r^2 + r * cos(θ1))
    xs, resolution, J, scales, points = geometry[Ω]
    U, faces = u(xs...), length(ModesOnManifolds.wall_ends(Ω))
    disc = SpectralDiscretization(Ω; resolution...)
    for kinds in ([(0, 1), (1, 0), (1, 2)], [(1, 2), (0, 2), (2, 3)], [(1, 1), (2, 3), (0, 1)])
        sol = solve(discretize(steady_system([Δ(U) ~ laplacian(w, J, scales)], conditions(Ω, u, w, kinds[1:faces]; time = []), xs, Ω, [U]), disc))
        @test error_at(sol, U, w, xs, points) < 1e-8
    end
end

@testset "steady: parameters in the data, null space" begin
    U, X, Γ = u(θ, φ, r), u(x, y, z), boundarypiece(ball, :wall)
    disc = SpectralDiscretization(ball; L = 4)
    @parameters A B
    prob = discretize(steady_system([Δ(X) ~ 6A], [u(Γ) ~ A + B * x * z], [x, y, z], ball, [X], [A => 1.0, B => 2.0]), disc)
    for q in (prob, remake(prob; p = [A => -0.5]))
        sol = solve(q)
        @test sol(0.3, 0.2, 0.4; dv = X) ≈ q.p[1] * 0.29 + 2 * 0.12 atol = 1e-12
        @test maxdiff(sol[X], q.p[1] .* (sol[x] .^ 2 .+ sol[y] .^ 2 .+ sol[z] .^ 2) .+ 2 .* sol[x] .* sol[z]) < 1e-12
    end
    flux(g) = solve(discretize(steady_system([Δ(U) ~ 3], [NormalDerivative(Γ)(u(Γ)) ~ g], [θ, φ, r], ball, [U]), disc))
    sol = @test_nowarn flux(1)
    @test sol(0.3, 0.2, 1.0; dv = U) - sol(0.3, 0.2, 0.0; dv = U) ≈ 0.5 atol = 1e-12
    @test_logs (:warn, r"null space") match_mode = :any flux(2)
end

@testset "moving data on $(nameof(typeof(Ω)))" for (Ω, w0, kinds) in (
        (ball, 1 + r^2 * sin(θ) * cos(θ) * cos(φ), [(0, 1)]), (ball, r^2, [(1, 2)]), (cylinder, z^2 + r * z * cos(θ), [(0, 1), (0, 1), (1, 1)]),
        (pipe, r^2 + r * cos(θ), [(1, 0)]), (ring, R * cos(φ), [(0, 1)]), (annulus, (r + 1 / r) * cos(θ) + r^2, [(0, 1), (1, 0)]), (ball4, r^2 + r * cos(θ1), [(0, 1)]))
    xs, resolution, J, scales, points = geometry[Ω]
    U, w = u(t, xs...), cos(4t) * w0
    source = diff_(Dt(w)) - laplacian(w, J, scales) - w^2
    prob = discretize(wall_system([Dt(U) ~ Δ(U) + U^2 + source], [u(0, xs...) ~ w0; conditions(Ω, u, w, kinds)], xs, Ω, [U]),
        SpectralDiscretization(Ω, t; resolution...))
    coarse, fine = (error_at(solve(prob; dt), U, w, xs, points, 0.1) for dt in (0.01, 0.005))
    @test fine < 1e-6
    @test fine < 1e-9 || log2(coarse / fine) > 3.3
end

@testset "second-order terms are weak at walls: $(nameof(typeof(Ω)))" for (Ω, w0) in (
        ball => 1 + r^2 * sin(θ) * cos(θ) * cos(φ), cylinder => z^2 + r * z * cos(θ), ring => R * cos(φ), annulus => (r + 1 / r) * cos(θ) + r^2, ball4 => r * cos(θ1) + r^2)
    xs, resolution, J, scales = geometry[Ω]
    U, w, k = u(t, xs...), w0 / 4, 1 + r^2 / 8
    fixed = [(0, 1) for _ in ModesOnManifolds.wall_ends(Ω)]
    disc = SpectralDiscretization(Ω, t; resolution...)
    first_derivatives(f) = sum(sin(3i) * r * Differential(q)(f) for (i, q) in enumerate(xs))
    for (name, term, exact) in (
            ("div(k∇u)", div(k * ∇(U)), k * laplacian(w, J, scales) + product(k, w, scales)),
            ("kΔu", k * Δ(U), k * laplacian(w, J, scales)), ("Δu/k", Δ(U) + Δ(U) / (10k), laplacian(w, J, scales) * (1 + 1 / (10k))),
            ("Δ(u²)", Δ(U) + Δ(U^2) / 10, laplacian(w + w^2 / 10, J, scales)), ("uΔu", Δ(U) + U * Δ(U) / 10, (1 + w / 10) * laplacian(w, J, scales)),
            ("∇u⋅∇u", Δ(U) + ∇(U) ⋅ ∇(U), laplacian(w, J, scales) + product(w, w, scales)),
            ("∂u", Δ(U) + first_derivatives(U), laplacian(w, J, scales) + diff_(first_derivatives(w))),
            ("∂(ru²)", Δ(U) + Dr(r * U^2) / 5, laplacian(w, J, scales) + diff_(Dr(r * w^2)) / 5))
        sys = wall_system([Dt(U) ~ term - exact], [u(0, xs...) ~ w; conditions(Ω, u, w, fixed)], xs, Ω, [U]; T = 0.002)
        sol = solve(discretize(sys, disc); dt = 2e-4)
        change = maxdiff(final(sol, U), selectdim(sol[U], 1, 1))
        @test change < 1e-7
        change < 1e-7 || @info "not stationary" Ω name change
    end
end

# `div(k∇u)` and `Δ(u²)` against plain `Δ(u)`, for data of each kind that a non-polynomial field gives.
@testset "convergence of weak terms: $kind" for (kind, αβ) in ("fixed" => (0, 1), "flux" => (1, 0), "Robin" => (1, 2))
    function problem(Ω, w, term, resolution, T)
        xs, _, J, scales = geometry[Ω]
        U, k = u(t, xs...), 1 + r^2 / 16
        rhs, exact = term == "Δu" ? (Δ(U), laplacian(w, J, scales)) :
            term == "div(k∇u)" ? (div(k * ∇(U)), k * laplacian(w, J, scales) + product(k, w, scales)) :
            (Δ(U) + Δ(U^2) / 20, laplacian(w + w^2 / 20, J, scales))
        kinds = fill(αβ, length(ModesOnManifolds.wall_ends(Ω)))
        return discretize(wall_system([Dt(U) ~ rhs + diff_(Dt(w)) - exact], [u(0, xs...) ~ at(w, t => 0); conditions(Ω, u, w, kinds)], xs, Ω, [U]; T),
            SpectralDiscretization(Ω, t; resolution...))
    end
    # the largest error over the domain, walls included
    lines = Dict(annulus => (range(1, 2; length = 41), range(0, 6; length = 7)), ball => (range(0.1, 3; length = 6), [0.7], range(0, 1; length = 41)))
    function error_of(Ω, w, prob, alg, dt)
        T, exact = prob.tspan[2], Symbolics.build_function(w, t, geometry[Ω][1]...; expression = Val(false))
        sol = solve(prob, alg; dt, save_everystep = false, warn_explicit = false)
        return maxdiff(sol(T, lines[Ω]...; dv = Num(only(prob.names))), [exact(T, x...) for x in Iterators.product(lines[Ω]...)])
    end
    w = cos(3r) + sin(2r) * cos(θ)
    in_space(term) = [error_of(annulus, w, problem(annulus, w, term, (; M = 2, N), 0.02), SpectralETDRK4K(), 2e-4) for N in (6, 10, 14)]
    modal = in_space("Δu")
    in_time(Ω, w, term, resolution, alg, dts) = (prob = problem(Ω, w, term, resolution, 0.2);
        log2(/((error_of(Ω, w, prob, alg, dt) for dt in dts)...)) / log2(/(dts...)))
    @test in_time(annulus, cos(4t) * w, "Δu", (; M = 2, N = 14), SpectralETDRK4K(), (0.01, 0.005)) > 3.8
    for term in ("div(k∇u)", "Δ(u²)")
        weak = in_space(term)
        @test all(weak .< 10 .* modal .+ 1e-12)
        @test weak[1] / weak[2] > 1e3 && weak[3] < 1e-11
        @test in_time(annulus, cos(4t) * w, term, (; M = 2, N = 14), SpectralETDRK4K(), (0.01, 0.0025)) > 1.8
        # the default for such terms
        @test in_time(annulus, cos(4t) * w, term, (; M = 2, N = 14), SpectralETDRK4(), (0.02, 0.005)) > 1.8
        # the varying part of k is 1/16 on the ball, small enough for SpectralBDF(4)
        @test in_time(ball, cos(4t) * (cos(2r^2) + r * cos(θ) * exp(-r^2)), term, (; L = 2, degree = 22), SpectralBDF(4), (0.01, 0.005)) > 3.7
    end
end

@testset "unstable explicit diffusion is named" begin
    U = u(t, r, θ)
    unstable(rhs, alg) = solve(discretize(wall_system([Dt(U) ~ rhs], [u(0, r, θ) ~ 1 + (r - 1) * (2 - r) * cos(θ); u(t, 1, θ) ~ 1; u(t, 2, θ) ~ 1], [r, θ], annulus, [U]; T = 1.0),
        SpectralDiscretization(annulus, t; M = 4, N = 20, oversample = 2)), alg; dt = 0.01)
    sol = @test_logs (:warn, r"stepped explicitly.*Try a smaller dt\.$") match_mode = :any unstable(div((1 + 3U^2) * ∇(U)), SpectralETDRK4())
    @test sol.retcode == ReturnCode.Unstable
    for alg in (SpectralBDF(), SpectralETDRK4K())
        @test_logs (:warn, r"or `SpectralETDRK4\(\)`") match_mode = :any unstable(div((1 + 3U^2) * ∇(U)), alg)
    end

    # SpectralBDF can go wrong with finite values, so it warns beforehand
    problem(rhs) = discretize(wall_system([Dt(U) ~ rhs], [u(0, r, θ) ~ 1; insulated(annulus)], [r, θ], annulus, [U]; T = 0.02),
        SpectralDiscretization(annulus, t; M = 2, N = 8))
    varying = problem(div((1 + r^2 / 100) * ∇(U)))
    @test_logs (:warn, r"SpectralBDF\(4\).*1/15 of the constant part.*halving dt") solve(varying, SpectralBDF(); dt = 0.01)
    @test_logs (:warn, r"SpectralBDF\(2\).*1/3 of the constant part") init(varying, SpectralBDF(2); dt = 0.01)
    @test_logs solve(varying, SpectralBDF(); dt = 0.01, warn_explicit = false)
    @test_logs solve(varying, SpectralETDRK4K(); dt = 0.01)
    @test_logs solve(problem(Δ(U) + r * Dr(U) + U^2), SpectralBDF(); dt = 0.01)

    # strong variation: the default is stable, Krogstad's scheme is not
    for a in (0.7, 0.9)
        prob = discretize(wall_system([Dt(U) ~ div((1 + a * cos(θ)) * ∇(U))], [u(0, r, θ) ~ 1 + (r - 1) * (2 - r) * cos(θ); u(t, 1, θ) ~ 1; u(t, 2, θ) ~ 1],
            [r, θ], annulus, [U]; T = 10.0), SpectralDiscretization(annulus, t; M = 24, N = 24))
        @test ModesOnManifolds.implicit_fraction(prob) ≈ 1 / (1 + a) rtol = 1e-2
        sol = @test_logs solve(prob; dt = 0.05, save_everystep = false)
        @test sol.alg isa SpectralETDRK4 && maxdiff(final(sol, U), 1) < 1e-6
        @test_logs (:warn, r"Use `SpectralETDRK4\(\)`") init(prob, SpectralETDRK4K(); dt = 0.05)
    end

    # another cause of a blow-up is not blamed on diffusion
    sol = @test_logs unstable(Δ(U) + 100U^3, SpectralETDRK4K())
    @test sol.retcode == ReturnCode.Unstable
end

@testset "JLArray gives the same as Array: $(nameof(typeof(Ω)))" for (Ω, resolution) in (annulus => (; M = 3, N = 10), ball => (; L = 4),
        ball4 => (; L = 3), cylinder => (; M = 2, N = 6, J = 6), ring => (; N = 6, K = 2))
    xs = geometry[Ω][1]
    U = u(t, xs...)
    sys = wall_system([Dt(U) ~ Δ(U) + Δ(U^2) / 10 + r * Dr(U)], [u(0, xs...) ~ 1; [u(t, Γ) ~ cos(t) + r / 9 for Γ in boundarypieces(Ω)]], xs, Ω, [U]; T = 0.01)
    host, device = (solve(discretize(sys, SpectralDiscretization(Ω, t; resolution..., arraytype)); dt = 5e-4) for arraytype in (Array, JLArray))
    @test device.prob.u0 isa JLArray
    @test all(isfinite, host[U]) && maxdiff(Array(device[U]), host[U]) < 1e-12
end

@testset "second order in time, coupled fields" begin
    xs, _, J, scales, points = geometry[ball]
    U, W = u(t, xs...), v(t, xs...)
    disc = SpectralDiscretization(ball, t; L = 4, degree = 16)
    w = cos(3t) * (1 + r^2 * sin(θ) * cos(θ) * cos(φ))
    prob = discretize(wall_system([Dt(Dt(U)) ~ 4 * Δ(U) + diff_(Dt(Dt(w)))],
        [u(0, xs...) ~ at(w, t => 0); Dt(u(0, xs...)) ~ 0; conditions(ball, u, w, [(0, 1)])], xs, ball, [U]; T = 0.4), disc)
    sol = solve(prob; dt = 0.01)
    @test error_at(sol, U, w, xs, points, 0.4) < 1e-7
    @test error_at(sol, Dt(U), diff_(Dt(w)), xs, points, 0.4) < 1e-7

    a, b = cos(2t) * r^2, sin(2t) * r * cos(θ) + r^2
    la, lb = laplacian(a, J, scales), laplacian(b, J, scales)
    prob = discretize(wall_system([Dt(U) ~ Δ(U) + 0.5 * Δ(W) + diff_(Dt(a)) - la - 0.5lb, Dt(W) ~ 0.2 * Δ(U) + Δ(W) + diff_(Dt(b)) - 0.2la - lb],
        [u(0, xs...) ~ r^2; v(0, xs...) ~ r^2; conditions(ball, u, a, [(0, 1)]); conditions(ball, v, b, [(0, 1)])], xs, ball, [U, W]), disc)
    sol = solve(prob; dt = 0.01)
    @test error_at(sol, U, a, xs, points, 0.1) < 1e-7
    @test error_at(sol, W, b, xs, points, 0.1) < 1e-7
end

@testset "steppers, remake and evaluation" begin
    xs, resolution, J, scales, points = geometry[annulus]
    @parameters A
    U, w = u(t, xs...), cos(4t) * (r + 1 / r) * cos(θ)
    bcs = [u(t, 1, θ) ~ 2A * cos(4t) * cos(θ), u(t, 2, θ) ~ 2.5A * cos(4t) * cos(θ)]
    prob = discretize(wall_system([Dt(U) ~ Δ(U) + A * diff_(Dt(w))], [u(0, r, θ) ~ A * at(w, t => 0); bcs], xs, annulus, [U], [A => 1.0]),
        SpectralDiscretization(annulus, t; M = 2, N = 14))
    @test init(prob; dt = 0.1).alg isa SpectralETDRK4K
    @test error_at(solve(prob, SpectralBDF(); dt = 0.001), U, w, xs, points, 0.1) < 1e-6
    explicit = solve(prob, OrdinaryDiffEqExponentialRK.ETDRK4(); dt = 0.001, adaptive = false)
    @test error_at(explicit, U, w, xs, points, 0.1) < 1e-4
    sol = solve(remake(prob; p = [A => -2.0]); dt = 0.005)
    @test error_at(sol, U, -2w, xs, points, 0.1) < 1e-8
    @test maxdiff(final(sol, U), -2cos(0.4) .* (sol[r] .+ 1 ./ sol[r]) .* cos.(sol[θ]')) < 1e-8
    @test sol(0.05, [1.0, 1.5], [0.1, 0.2, 0.3]; dv = U) ≈ [value(-2w, xs, (a, b), 0.05) for a in (1.0, 1.5), b in (0.1, 0.2, 0.3)] atol = 1e-6

    sol = solve(discretize(wall_system([Dt(U) ~ Δ(U)], [u(0, r, θ) ~ 1; insulated(annulus)], xs, annulus, [U]),
        SpectralDiscretization(annulus, t; M = 2, N = 8, precision = Float32)); dt = 0.1f0)
    @test eltype(sol[U]) == Float32 && maxdiff(sol[U], 1) < 1e-5
end

@testset "rejections" begin
    xs = [θ, φ, r]
    Γ, U, W = boundarypiece(ball, :wall), u(t, θ, φ, r), v(t, θ, φ, r)
    disc = SpectralDiscretization(ball, t; L = 4)
    fixed, moving = (u(t, Γ) ~ 0), (u(t, Γ) ~ cos(t))
    heat(bcs; rhs = Δ(U), ps = []) = discretize(wall_system([Dt(U) ~ rhs], vcat(u(0, xs...) ~ 0, bcs), xs, ball, [U], ps), disc)

    @test PDEBase.supported_conditions(disc).robin
    @test refuses(() -> heat([]), "missing condition for `u(t, θ, φ, r)` on the face :wall")
    @test refuses(() -> heat([fixed, NormalDerivative(Γ)(u(t, Γ)) ~ 0]), "2 conditions")
    @test refuses(() -> heat([u(t, Γ)^2 ~ 1]), "must be linear")
    @test refuses(() -> heat([NormalDerivative(Γ)(u(t, Γ)) + cos(t) * u(t, Γ) ~ 0]), "must be constant")
    @test refuses(() -> heat([NormalDerivative(Γ)(u(t, Γ)) + cos(θ) * u(t, Γ) ~ 0]), "must be constant")
    @test refuses(() -> heat([NormalDerivative(Γ)(u(t, Γ)) - u(t, Γ) ~ 0]), "needs h >= 0")
    @test refuses(() -> heat([Dr(Dr(u(t, θ, φ, 1))) ~ 0]), "wall condition")
    @test refuses(() -> heat([Dθ(u(t, θ, φ, 1)) ~ 0]), "normal")
    @test refuses(() -> heat([u(t, θ, φ, 0.5) ~ 0]), "neither at the initial time nor on a face")
    @test refuses(() -> heat([u(t, Γ) ~ s]), "has no value")

    @test refuses(() -> heat(fixed; rhs = Δ(Δ(U))), "needs a second condition on the wall")
    @test refuses(() -> heat(fixed; rhs = sin(Δ(U))), "a Laplacian must stand alone")
    @test refuses(() -> heat(fixed; rhs = Dr(Dr(U))), "write second derivatives with Δ or div")
    @test refuses(() -> heat(moving; rhs = Δ(Dφ(U))), "a derivative of Δ with non-zero wall data")
    @test refuses(() -> heat(moving; rhs = U * Dφ(Dφ(U))), "fixed non-zero wall value")
    @test heat(fixed; rhs = Δ(U) + (1 + U) * (Δ(U) + 1) + U * Dφ(Dφ(U))) isa ModesOnManifolds.SpectralPDEProblem

    # h fixes the modes, so it is not a live parameter
    @parameters h g
    prob = heat([NormalDerivative(Γ)(u(t, Γ)) + h * u(t, Γ) ~ g]; ps = [h => 2.0, g => 1.0])
    @test isequal(prob.parameters, [Symbolics.unwrap(g)])
    @test refuses(() -> remake(prob; p = [h => 3.0]), "the coefficients of wall conditions (`h`) are compiled in")

    # one set of modes for all unknowns
    pair(bu, bv) = discretize(wall_system([Dt(U) ~ Δ(U), Dt(W) ~ Δ(W)], [u(0, xs...) ~ 0, v(0, xs...) ~ 0, bu, bv], xs, ball, [U, W]), disc)
    @test refuses(() -> pair(fixed, NormalDerivative(Γ)(v(t, Γ)) ~ 0), "the same kind of condition")
    @test pair(moving, v(t, Γ) ~ 2) isa ModesOnManifolds.SpectralPDEProblem

    # coordinates by name and order
    a, b, c = @variables a b c
    bound(Ω, ys) = discretize(wall_system([Dt(u(t, ys...)) ~ Δ(u(t, ys...))], [u(0, ys...) ~ 0, u(t, boundarypiece(Ω, :wall)) ~ 0], ys, Ω, [u(t, ys...)]),
        SpectralDiscretization(Ω, t; L = 4))
    @test refuses(() -> bound(ball, [r, θ, φ]), "in this order")
    @test refuses(() -> bound(ball, [a, b, c]), "coordinates = :polar")
    @test refuses(() -> bound(ball, [θ, φ]), "got 2 coordinates")
    @test bound(SolidBall(; coordinates = :cartesian), [a, b, c]) isa ModesOnManifolds.SpectralPDEProblem
    X = u(t, x, y, z)
    cartesian(rhs) = discretize(wall_system([Dt(X) ~ rhs], [u(0, x, y, z) ~ 0, fixed], [x, y, z], ball, [X]), disc)
    @test refuses(() -> cartesian(Dx(X)), "derivatives with respect to Cartesian coordinates")
    @test refuses(() -> cartesian(div((1 + x^2) * ∇(X)) + Δ(x * X)), "Cartesian coordinate")
    @test refuses(() -> SpectralDiscretization(ball, t; n = 4), "give the harmonic degree `L`")
    @test refuses(() -> SpectralDiscretization(cylinder, t; M = 4), "give the resolution")
    @test refuses(() -> SolidTorus(1.0, 2.0), "0 < radius < major_radius")
    @test refuses(() -> Annulus(2.0, 1.0), "0 < r1 < r2")
end

end
