using Test, ModesOnManifoldsCore, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")
include("testutils.jl")

module WallTests

using Test, ModesOnManifoldsCore, LinearAlgebra, Printf
using ModesOnManifoldsCore: ModesOnManifoldsCore as MM
using JLArrays: JLArray
using ..TestUtils: maxdiff, orders, show_errors, show_orders

BLAS.set_num_threads(min(4, Threads.nthreads()))   # be modest on shared machines

# Sixth-order difference quotient, as a reference that knows nothing of the metric.
function difference(f, x, i; step = 1e-3)
    at(k) = f(ntuple(j -> x[j] + (j == i) * k * step, length(x))...)
    return (45 * (at(1) - at(-1)) - 9 * (at(2) - at(-2)) + (at(3) - at(-3))) / (60step)
end
full(q) = map(x -> x .* one.(broadcast(+, q...)), q)
in_coordinates(d, W) = (q...) -> W(MM._to_cartesian(d, q...)...)

# Data of the field W on all walls, in the convention of `wall_load`.
function data_of(p, W)
    h, f = wall_faces(p), in_coordinates(p.domain, W)
    return NamedTuple(map(collect(pairs(h))) do (face, hf)
        dimension, _ = MM._wall_position(p.domain, face)
        q = full(wall_nodes(p, face))
        normal = (face in (:base, :inner) ? -1 : 1) .* ((q...) -> difference(f, q, dimension)).(q...)
        face => isinf(hf) ? f.(q...) : normal .+ hf .* f.(q...)
    end)
end

# Diffusivities of the plan's operator, by component of the gradient.
diffusivity(d) = ntuple(_ -> 1.0, length(coordinates(d)))
diffusivity(d::CylinderDomain) = (d.k_r, d.k_r, d.k_z) ./ d.heat_capacity
diffusivity(d::SolidTorusDomain) = (d.k_r, d.k_r, d.k_φ) ./ d.heat_capacity

const SIZES = (radius = 0.9, height = 1.2, heat_capacity = 1.5)
walled(fine; k_z = 2.0, kw...) = (
    "ball" => BallDomain(fine ? 14 : 12; kw...),
    "4-ball" => HyperballDomain(4, fine ? 10 : 8; kw...),
    "cylinder" => CylinderDomain(fine ? 12 : 10, fine ? 16 : 12, fine ? 14 : 10; SIZES..., k_r = 2, k_z, kw...),
    "periodic cylinder" => CylinderDomain(10, 12, 6; SIZES..., k_r = 2, k_z, periodic = true, kw...),
    "solid torus" => SolidTorusDomain(12, fine ? 16 : 12; radius = 0.5, major_radius = 1.5, k_r = 2, heat_capacity = 1.5, kw...),
    "annulus" => AnnulusDomain(fine ? 14 : 12, fine ? 18 : 14; r1 = 0.6, r2 = 1.3, kw...),
)
const KINDS = ("flux" => 0.0, "Robin" => 1.7, "fixed" => Inf, "mixed" => (Inf, 0.7, 0.0))
function with_kind(d, h)
    faces = keys(wall_faces(d))
    return with_walls(d; NamedTuple{faces}(h isa Tuple ? h[eachindex(faces)] : map(_ -> h, faces))...)
end
applies(d, h) = !(h isa Tuple) || length(wall_faces(d)) > 1

# Three points in the domain, the last one on a wall.
function nodes_at(d)
    kinds = coordinates(d)
    face = last(keys(wall_faces(d)))
    dimension, value = MM._wall_position(d, face)
    radius = d isa AnnulusDomain ? 1.0 : 0.4
    return NamedTuple(name => i == dimension ? [0.8, 0.9, 1.0] .* value : fill(kind === :radial ? radius : 0.6, 3) for (i, (name, kind)) in enumerate(pairs(kinds)))
end

@testset "coordinates and frame, $(nameof(typeof(d)))" for d in (
        TorusDomain((2π, 2π), (16, 16)), SphereDomain(10), HypersphereDomain(3, 10), map(d -> with_kind(d, 0.0), last.(walled(true)))...)
    p = plan(d)
    n = length(gridsize(p))
    @test length(coordinates(p)) == length(frame(p)) == length(nodes(p)) == n
    @test coordinates(p) === coordinates(d) && keys(frame(d)) == keys(coordinates(d))
    @test maximum(maxdiff.(MM._to_cartesian(d, nodes(p)...), cartesian_nodes(p))) < 1e-14
    W(x...) = d isa TorusDomain ? cos(x[1]) * sin(x[2]) :
        exp(-0.3x[1]) + x[2]^2 * (d isa CylinderDomain && d.periodic ? sinpi(2x[3] / d.height) : 1)
    a = analyze(p, W.(cartesian_nodes(p)...))
    v, q = gradient(p, a), nodes(p)
    for (i, (component, scale)) in enumerate(values(frame(d)))
        expected = ((q...) -> difference(in_coordinates(d, W), q, i)).(full(q)...)
        @test maxdiff(scale.(q...) .* v[component], expected) < 1e-5
    end
end

@testset "operator_symbol" begin
    p = plan(BallDomain(8))
    λ, ∂φ = laplacian_eigenvalues(p), derivative_symbols(p).∂φ
    @test operator_symbol(p, (; Δ = 1, φ = 2)) == λ .* ∂φ .^ 2
    @test operator_symbol(p, (;)) == one.(complex.(λ))
    @test_throws ArgumentError operator_symbol(p, (; θ = 1))
    p = plan(TorusDomain((2π, 4π), (8, 8)))
    @test operator_symbol(p, (; x = 2)) .+ operator_symbol(p, (; y = 2)) ≈ laplacian_eigenvalues(p)
    @test operator_symbol(p, (; x = 1)) == derivative_symbols(p).∂x .* one.(laplacian_eigenvalues(p))
    skew = plan(TorusDomain([1.0 0.5; 0.0 1.0], (8, 8)))
    @test operator_symbol(skew, (; x = 2)) == derivative_symbols(skew).∂x .^ 2 .* one.(laplacian_eigenvalues(skew))
end

@testset "faces and arguments" begin
    d = CylinderDomain(3, 6, 5; k_r = 2, k_z = 5, h_side = 1, h_top = Inf)
    @test wall_faces(d) == (side = 0.5, base = 0.0, top = Inf)
    @test wall_faces(with_walls(d; base = 3, side = Inf)) == (side = Inf, base = 3.0, top = Inf)
    @test with_walls(d; base = 3).h_base == 15
    @test keys(wall_faces(CylinderDomain(3, 6, 5; periodic = true))) == (:side,)
    @test wall_faces(SphereDomain(4)) == (;)
    @test_throws ArgumentError with_walls(d; wall = 1)
    @test_throws ArgumentError with_walls(d; side = -1)
    p = plan(d)
    @test_throws ArgumentError wall_load(p, (; wall = 1.0))
    @test_throws DimensionMismatch wall_load(p, (; side = zeros(2, 2)))
    @test_throws ArgumentError wall_nodes(plan(SphereDomain(4)), :wall)
    @test_throws ArgumentError evaluate(p, wall_load(p, (;)), (; r = [0.1], z = [0.1]))
    @test iszero(wall_load(p, (;))) && iszero(wall_lift(p, (; side = 1.0)))
    @test_throws ArgumentError SpectralProblem(p, 2; symbol = (λ, _, _) -> (λ, λ), walls = ((;),))
    area(p, face) = sum(quadrature_weights(p, face) .* ones(MM._wall_size(p, face)))
    @test area(p, :side) ≈ 2π && area(p, :top) ≈ π
    @test area(plan(BallDomain(6)), :wall) ≈ 4π && area(plan(HyperballDomain(4, 6)), :wall) ≈ 2π^2
    @test area(plan(SolidTorusDomain(6, 4; radius = 0.5, major_radius = 1.5)), :side) ≈ 4π^2 * 0.75
    @test area(plan(AnnulusDomain(4, 6; r1 = 0.6, r2 = 1.3)), :inner) ≈ 2π * 0.6
end

@testset "a field that is not harmonic, $name, $kind" for (name, d0) in walled(true; k_z = 0.7), (kind, h) in KINDS
    applies(d0, h) || continue
    d = with_kind(d0, h)
    p = plan(d)
    tolerance = name == "4-ball" ? 1e-7 : 1e-9
    W(x...) = length(x) == 2 ? exp(x[1] / 2) * cos(x[2]) + x[2]^2 : name == "periodic cylinder" ?
        exp(x[1] / 2) * cos(x[2]) + x[1] * sinpi(2x[3] / d.height) : exp(x[1] / 2) * cos(x[2]) + x[3]^2 + (length(x) == 4 ? x[4] : 0)
    x, q, k = cartesian_nodes(p), full(nodes(p)), diffusivity(d)
    u, walls = W.(x...), data_of(p, W)

    a, lift = analyze(p, u), wall_lift(p, walls)
    @test maxdiff(synthesize(p, a) .+ lift, u) < tolerance
    @test maximum(abs, analyze(p, lift)) < 1e-12
    @test maxdiff(evaluate(p, a, nodes_at(d), walls), in_coordinates(d, W).(nodes_at(d)...)) < tolerance
    cartesian = NamedTuple{MM._cartesian_names(length(x))}(MM._to_cartesian(d, nodes_at(d)...))
    @test maxdiff(evaluate(p, a, cartesian, walls), W.(cartesian...)) < tolerance
    v = gradient(p, a) .+ wall_lift_gradient(p, walls)
    slopes = ntuple(i -> ((q...) -> difference(in_coordinates(d, W), q, i)).(q...), length(q))
    flux = Vector{typeof(u)}(undef, length(q))
    for (i, (component, scale)) in enumerate(values(frame(d)))
        @test maxdiff(scale.(q...) .* v[component], slopes[i]) < 100tolerance
        flux[component] = k[component] .* slopes[i] ./ scale.(q...)
    end
    # Both sides are the projection of the plan's operator applied to the field.
    projected = laplacian_eigenvalues(p) .* a .+ wall_load(p, walls)
    @test maxdiff(divergence(p, Tuple(flux)), projected) < 10tolerance * maximum(abs, projected)
    twice(i) = ((x...) -> difference((y...) -> difference(W, y, i), x, i)).(full(x)...)
    Lu = sum(i -> k[length(k) == 3 && i == 3 && d isa CylinderDomain ? 3 : 1] .* twice(i), eachindex(x))
    for shift in (0, 2.3)
        mean = all(iszero, wall_faces(d)) && shift == 0 ? integrate(p, u) / integrate(p, one.(u)) : 0
        @test maxdiff(solve_poisson(p, Lu .- shift .* u, walls; shift), u .- mean) < 10tolerance
    end
    # Heat balance.
    if all(iszero, wall_faces(d))
        inflow = sum(face -> sum(quadrature_weights(p, face) .* walls[face]) * (face in (:base, :top) ? k[3] : k[1]), keys(walls))
        @test integrate(p, synthesize(p, projected)) ≈ inflow atol = 1e-9
    end
end
@testset "closed domains take empty walls" begin
    p = plan(SphereDomain(12))
    u = cartesian_nodes(p)[3] .+ 2
    @test maxdiff(solve_poisson(p, -2 .* (u .- 2) .- 3 .* u, (;); shift = 3), u) < 1e-12
    @test maxdiff(evaluate(p, analyze(p, u), (θ = [0.0, 1.0], φ = [0.0, 1.0])), 2 .+ cos.([0.0, 1.0])) < 1e-12
end

@testset "cylinder against its keywords, $kind" for (kind, h) in KINDS
    d = with_kind(CylinderDomain(4, 7, 6; SIZES..., k_r = 2, k_z = 5), h)
    p = plan(d)
    nr, nz, nθ = gridsize(p)
    ambient = (side = sin.(1:nz) .* cos.(1:nθ)', base = cos.(1:nr) .* sin.(2:(nθ + 1))', top = 0.4)
    hs = wall_faces(d)
    walls = NamedTuple(face => isinf(hs[face]) ? g : hs[face] .* g for (face, g) in pairs(ambient))
    scale = 1 + maximum(abs, wall_load(p; ambient...))
    @test maxdiff(wall_load(p, walls), wall_load(p; ambient...)) < 1e-13 * scale
    @test maxdiff(wall_lift(p, walls), wall_lift(p; ambient...)) < 1e-13
    f = cartesian_nodes(p)[1] .^ 2
    @test maxdiff(solve_poisson(p, f, walls; shift = 1), solve_poisson(p, f; shift = 1, ambient...)) < 1e-12
end

# Fields that are eigenfunctions of the Laplacian, and moving data from them.
W1(x...) = cos(x[1] + 0.3) * cos(x[2])
W2(x...) = length(x) > 2 ? sin(x[3]) / 2 : 0.0
mix(c1, g1, c2, g2) = map((a, b) -> c1 .* a .+ c2 .* b, g1, g2)
error_at_end(problem, exact, n; alg) =
    maximum(maxdiff.(solve(problem, exact(0.0), (0.0, 1.0); dt = 1 / n, alg).u[end], exact(1.0)))

# Bounds on the order of `SpectralETDRK4` from 20 to 40 steps, on both sides. Measured: 2.12 to 2.73 with
# `u ∂u`; with a reaction 2.99 and 3.15 on the annulus and 3.37 on the solid torus, both with a fixed
# wall, and 3.77 to 4.08 elsewhere.
function cox_matthews_order(what, name, d)
    what == "u ∂u" && return (2.0, 2.9)
    any(isinf, wall_faces(d)) || return (3.6, 4.3)
    return name == "annulus" ? (2.8, 3.4) : name == "solid torus" ? (3.1, 3.6) : (3.6, 4.3)
end

@testset "wall data that move, $kind" for (kind, h) in KINDS
    println("\nwall data that move, $kind: max errors at t = 1")
    for (name, d0) in walled(false; oversample = 2)
        # The field is not periodic in z.
        applies(d0, h) && name != "periodic cylinder" || continue
        d = with_kind(d0, h)
        p = plan(d)
        x, κ = cartesian_nodes(p), 0.4
        k = κ * diffusivity(d)[1]
        w1, w2, g1, g2 = W1.(x...), W2.(x...), data_of(p, W1), data_of(p, W2)
        symbol(λ, _, _) = (κ .* λ,)
        report(what, ns, errs) = @printf("  %-12s %-26s %-18s %s  orders %s\n", name, what, ns, show_errors(errs), show_orders(errs))

        decay(t) = (exp(-2k * t) .* w1 .+ exp(-k * t) .* w2,)
        problem = SpectralProblem(p, 1; symbol, walls = (_, t) -> (mix(exp(-2k * t), g1, exp(-k * t), g2),), diffusion = κ)
        errs = [error_at_end(problem, decay, n; alg = SpectralETDRK4()) for n in (5, 10)]
        report("no source, ETDRK4", (5, 10), errs)
        @test errs[1] < 1e-6 && (name == "4-ball" || orders(errs)[1] > 3.6)   # there the error in space is 7e-8
        u, du = to_coefficients(p, decay(0.3)), MM.new_state(p, 1)
        rate = analyze(p, -2k * exp(-2k * 0.3) .* w1 .- k * exp(-k * 0.3) .* w2)
        coefficient_rhs(problem)(vec(du), vec(u), nothing, 0.3)
        @test maxdiff(du, rate) < 1e-5
        split = split_ode_problem(problem, decay(0.0), (0.0, 1.0))
        explicit = zero(vec(u))
        split.f.f2(explicit, vec(u), nothing, 0.3)
        @test maxdiff(explicit .+ vec(κ .* laplacian_eigenvalues(p)) .* vec(u), vec(du)) < 1e-9

        exact(t) = (cos(3t) .* w1 .+ cos(2t) .* w2,)
        rest(t) = -3sin(3t) .* w1 .- 2sin(2t) .* w2 .+ k .* (2cos(3t) .* w1 .+ cos(2t) .* w2)
        walls(_, t) = (mix(cos(3t), g1, cos(2t), g2),)
        function react!(dU, U, ctx, _, t)
            u, = exact(t)
            dU[1] .= 2 .* (U[1] .- U[1] .^ 3) .- 2 .* (u .- u .^ 3) .+ rest(t)
        end
        slope1 = (gradient(p, analyze(p, w1)) .+ wall_lift_gradient(p, g1))[1]
        slope2 = (gradient(p, analyze(p, w2)) .+ wall_lift_gradient(p, g2))[1]
        function steepen!(dU, U, ctx, _, t)
            slope = (gradient(p, ctx.a[1]) .+ wall_lift_gradient(p, ctx.walls[1]))[1]
            dU[1] .= .-U[1] .* slope .+ exact(t)[1] .* (cos(3t) .* slope1 .+ cos(2t) .* slope2) .+ rest(t)
        end
        for (what, term!) in ("u - u³" => react!, "u ∂u" => steepen!), alg in (SpectralETDRK4(), SpectralETDRK4K(), SpectralBDF(4))
            problem = SpectralProblem(p, 1; symbol, nonlinear! = term!, walls, diffusion = κ)
            ns = alg isa SpectralBDF ? (40, 80) : (20, 40)
            errs = [error_at_end(problem, exact, n; alg) for n in ns]
            report("$what, $(nameof(typeof(alg)))", ns, errs)
            alg isa SpectralETDRK4 || (@test errs[2] < 1e-4)
            if alg isa SpectralETDRK4
                low, high = cox_matthews_order(what, name, d)
                @test low < orders(errs)[1] < high
            end
            # Gradient terms at walls reduce the order of the exponential schemes.
            alg isa SpectralETDRK4K && (@test orders(errs)[1] > (what == "u ∂u" ? 2.2 : 3.6))
            alg isa SpectralBDF && (@test orders(errs)[1] > 3.7)
        end
    end
end

function allocated(f::F, args...) where {F}
    f(args...)
    return @allocated f(args...)
end
# A stepper with a reaction, and data in arrays that are used again.
function reaction_stepper(p, g)
    data = map(copy, g)
    walls(_, t) = (map((x, y) -> (x .= cos(t) .* y; nothing), values(data), values(g)); (data,))
    react!(dU, U, _, _, _) = (dU[1] .= U[1] .- U[1] .^ 3; nothing)
    problem = SpectralProblem(p, 1; symbol = (λ, _, _) -> (λ,), nonlinear! = react!, walls = isempty(g) ? nothing : walls)
    return ETDStepper(problem, 0.01; alg = SpectralETDRK4K()), MM.new_state(p, 1)
end

# Bytes per call for fixed walls, about 1.4 times as measured; `step` is what moving wall data add to
# a step without walls. What is left on the balls are the tasks of the transforms on the sphere and
# the arrays of its `gradient`, on the solid torus headers of reshaped arrays.
const BYTES = Dict(
    "ball" => (load = 0, lift = 7_500, gradient = 85_000, step = 22_000),
    "4-ball" => (load = 9_000, lift = 25_000, gradient = 70_000, step = 114_000),
    "cylinder" => (load = 0, lift = 0, gradient = 0, step = 0),
    "periodic cylinder" => (load = 0, lift = 0, gradient = 0, step = 0),
    "solid torus" => (load = 0, lift = 300, gradient = 900, step = 900),
    "annulus" => (load = 0, lift = 0, gradient = 0, step = 0),
)

@testset "allocations, $name" for (name, d0) in walled(false)
    for (kind, h) in KINDS[1:3]
        p = plan(with_kind(d0, h))
        g = data_of(p, W1)
        b, w, v = wall_load(p, g), wall_lift(p, g), wall_lift_gradient(p, g)
        stepper, u = reaction_stepper(p, g)
        bytes = (load = allocated(wall_load!, b, p, g), lift = allocated(wall_lift!, w, p, g),
            gradient = allocated(wall_lift_gradient!, v, p, g), step = allocated(step!, stepper, u, 0.0))
        without = allocated(step!, reaction_stepper(p, (;))..., 0.0)
        println("bytes per call, $name, $kind: ", bytes, ", step without walls ", without)
        @test all(map(<=, merge(bytes, (; step = bytes.step - without)), BYTES[name]))
        isinf(h) || @test bytes.lift == bytes.gradient == 0
    end
end

@testset "step limit for explicit advection" begin
    # Rotation of a ball. Over 10000 steps SpectralBDF(4) was stable up to dt L = 0.6 and
    # SpectralETDRK4K up to 3.2, for all three κ.
    L, p = 12, plan(BallDomain(12))
    ∂φ = derivative_symbols(p).∂φ
    start = synthesize(p, analyze(p, reshape(sin.(1:prod(gridsize(p))), gridsize(p))))
    rotate!(dU, U, ctx, _, _) = (dU[1] .= .-synthesize(p, ∂φ .* ctx.a[1]))
    for κ in (1e-2, 1e-3, 1e-4)
        problem = SpectralProblem(p, 1; symbol = (λ, _, _) -> (κ .* λ,), nonlinear! = rotate!)
        growth(alg, c) = maximum(abs, solve(problem, (start,), (0.0, 2000c / L); dt = c / L, alg).u[end][1]) / maximum(abs, start)
        @test growth(SpectralBDF(4), 0.55) < 1
        @test growth(SpectralETDRK4K(), 3.0) < 1
        @test !(growth(SpectralBDF(4), 0.8) < 1)
        @test !(growth(SpectralETDRK4K(), 4.0) < 1)
    end
end

@testset "parameters in wall data" begin
    p = plan(BallDomain(6))
    problem = SpectralProblem(p, 1; symbol = (λ, _, _) -> (λ,), nonlinear! = (dU, U, _, _, _) -> (dU[1] .= U[1] .^ 2),
        walls = (g, t) -> ((; wall = g),), params = 1.0)
    f!, u = coefficient_rhs(problem), MM.new_state(p, 1)
    rate(f!, g) = (du = zero(u); f!(du, u, g, 0.0); du)
    rate(f!, 1.0)
    @test rate(f!, 2.0) == rate(coefficient_rhs(problem), 2.0) != rate(f!, 1.0)
end

@testset "round-off of the gradient at a fixed wall" begin
    # The gradients of modes and lift grow with the resolution at the wall and cancel there.
    for L in (16, 32, 48)
        p = plan(BallDomain(L))
        w, g = W1.(cartesian_nodes(p)...), (; wall = W1.(cartesian_nodes(p, :wall)...))
        lift = wall_lift_gradient(p, g)[1]
        slope = gradient(p, analyze(p, w))[1] .+ lift
        exact = ((q...) -> difference(in_coordinates(p.domain, W1), q, 3)).(full(nodes(p))...)
        err = maxdiff(slope, exact)
        @printf("L = %d: largest slope of the lift %.0f, error of the sum %.1e\n", L, maximum(abs, lift), err)
        @test err < 1e-9
    end
end

@testset "coupled fields" begin
    # Cross diffusion, a block symbol: the loads of both fields enter both equations.
    κ = [0.4 0.1; 0.05 0.3]
    p = plan(BallDomain(12; boundary = :dirichlet))
    w, g = W1.(cartesian_nodes(p)...), data_of(p, W1)
    exact(t) = (cos(3t) .* w, sin(2t) .* w)
    function source!(dU, U, ctx, _, t)
        dU[1] .= (-3sin(3t) + 2κ[1, 1] * cos(3t) + 2κ[1, 2] * sin(2t)) .* w
        dU[2] .= (2cos(2t) + 2κ[2, 1] * cos(3t) + 2κ[2, 2] * sin(2t)) .* w
    end
    problem = SpectralProblem(p, 2; symbol = (λ, _, _) -> [κ[i, j] .* λ for i in 1:2, j in 1:2], nonlinear! = source!,
        walls = (_, t) -> ((; wall = cos(3t) .* g.wall), (; wall = sin(2t) .* g.wall)), diffusion = params -> κ)
    errs = [error_at_end(problem, exact, n; alg = SpectralETDRK4K()) for n in (10, 20, 40)]
    println("\ncross diffusion, moving fixed values, 10, 20, 40 steps:  ", show_errors(errs), "  orders ", show_orders(errs))
    @test orders(errs)[end] > 3.6
    @test_throws ArgumentError solve(problem, exact(0.0), (0.0, 1.0); dt = 0.1, alg = SpectralBDF(4))
    @test_throws ArgumentError SpectralBDF(5)
end

@testset "constant data, save times, order of SpectralBDF" begin
    p = plan(AnnulusDomain(4, 10; r1 = 0.6, r2 = 1.3, h_inner = Inf, h_outer = 1))
    walls = (; inner = 1.0, outer = 0.3)
    steady = solve_poisson(p, zeros(gridsize(p)), walls)
    problem = SpectralProblem(p, 1; symbol = (λ, _, _) -> (λ,), walls = (walls,))
    for alg in (SpectralETD1(), SpectralETDRK4(), SpectralETDRK4K(), SpectralBDF(3))
        @test maxdiff(solve(problem, (steady,), (0.0, 1.0); dt = 0.1, alg).u[end][1], steady) < 1e-10
        @test maxdiff(solve(problem, (zero(steady),), (0.0, 20.0); dt = 0.5, alg).u[end][1], steady) < 1e-6
    end
    start = zero(steady)
    fine = solve(problem, (start,), (0.0, 0.5); dt = 0.05, saveat = [0.13, 0.3])
    @test fine.t == [0.0, 0.13, 0.3, 0.5]
    @test maxdiff(fine.u[end][1], solve(problem, (start,), (0.0, 0.5); dt = 0.5).u[end][1]) < 1e-11
    # The history must survive the round-off of times with a Float32 step.
    for T in (Float64, Float32)
        q = plan(p.domain, Array, T)
        stepper = MM._stepper(SpectralProblem(q, 1; symbol = (λ, _, _) -> (λ,), walls = (walls,)), 0.1, SpectralBDF(4))
        state = MM.new_state(q, 1)
        foreach(k -> step!(stepper, state, 7 + k * 0.1), 0:9)
        @test stepper.count == 4
        step!(stepper, state, 20.0)
        @test stepper.count == 1
    end
    sphere = plan(SphereDomain(8))
    u0 = cartesian_nodes(sphere)[3] .* 0.5
    logistic = SpectralProblem(sphere, 1; symbol = (λ, _, _) -> (0.2 .* λ,), nonlinear! = (dU, U, _, _, _) -> (dU[1] .= U[1] .- U[1] .^ 3))
    final(n, alg) = solve(logistic, (u0,), (0.0, 2.0); dt = 2 / n, alg).u[end][1]
    reference = final(400, SpectralETDRK4())
    for order in 1:4
        errs = [maxdiff(final(n, SpectralBDF(order)), reference) for n in (40, 80, 160)]
        println("SpectralBDF($order) on the sphere, 40, 80, 160 steps:  ", show_errors(errs), "  orders ", show_orders(errs))
        @test abs(orders(errs)[end] - order) < 0.35
    end
end

@testset "JLArray and Float32, $name, $kind" for (name, d0) in walled(false), (kind, h) in KINDS[2:3]
    d = with_kind(d0, h)
    host, device, single = plan(d), plan(d, JLArray), plan(d, Array, Float32)
    walls = data_of(host, (x...) -> x[1]^2 + cos(x[2]))
    remote = map(JLArray, walls)
    u = W1.(cartesian_nodes(host)...)
    same(x, y; atol = 1e-11) = y isa JLArray && maxdiff(Array(y), x) < atol * (1 + maximum(abs, x))
    a = analyze(host, u)
    @test same(wall_load(host, walls), wall_load(device, remote))
    @test same(wall_lift(host, walls), wall_lift(device, remote))
    @test all(map(same, wall_lift_gradient(host, walls), wall_lift_gradient(device, remote)))
    @test same(divergence(host, gradient(host, a)), divergence(device, gradient(device, JLArray(a))))
    @test same(solve_poisson(host, u, walls; shift = 1), solve_poisson(device, JLArray(u), remote; shift = 1))
    @test maxdiff(evaluate(host, a, nodes_at(d), walls), evaluate(device, JLArray(a), nodes_at(d), remote)) < 1e-11
    face = first(keys(walls))
    @test same(quadrature_weights(host, face), quadrature_weights(device, face))
    @test eltype(quadrature_weights(single, face)) == Float32
    walls32 = map(g -> Float32.(g), walls)
    for x in (wall_lift(single, walls32), wall_lift_gradient(single, walls32)[1], solve_poisson(single, Float32.(u), walls32; shift = 1))
        @test eltype(x) == Float32
    end
    @test maxdiff(wall_lift(single, walls32), wall_lift(host, walls)) < 1e-4
    run(p, walls, u, alg) = solve(SpectralProblem(p, 1; symbol = (λ, _, _) -> (λ,), walls = (_, t) -> (map(g -> cos(t) .* g, walls),),
        nonlinear! = (dU, U, _, _, _) -> (dU[1] .= U[1] .- U[1] .^ 3)), (u,), (0.0, 0.1); dt = 0.02, alg).u[end][1]
    for alg in (SpectralETDRK4K(), SpectralBDF(4))
        @test same(run(host, walls, u, alg), run(device, remote, JLArray(u), alg); atol = 1e-10)
    end
end

end
