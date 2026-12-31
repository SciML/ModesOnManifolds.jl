# Regression pins: the exact Float64 output of small deterministic problems, so that a
# refactoring can be checked to change nothing.
#
# `PIN_RECORD=true julia --project=lib/ModesOnManifoldsCore/test test/test_pins.jl` prints a new table. The bits depend
# on the CPU, the Julia version and bounds checking, so digests are compared only where
# they were recorded (`PLATFORM`); elsewhere the weighted sums are compared to 1e-9.

module PinTests

using Test, ModesOnManifoldsCore, LinearAlgebra
using ModesOnManifoldsCore: ModesOnManifoldsCore as MM

platform() = "julia $VERSION, $(Sys.CPU_NAME), FFTL $(pkgversion(MM.FFTL)), check-bounds $(Base.JLOptions().check_bounds)"

# Every number of a result, in order.
flat(x::Real) = [Float64(x)]
flat(x::Complex) = [Float64(real(x)), Float64(imag(x))]
flat(x::AbstractArray) = reduce(vcat, map(flat, vec(Array(x))); init = Float64[])
flat(x::AbstractArray{<:Union{Float64, ComplexF64}}) = copy(reinterpret(Float64, vec(Array(x))))
flat(x::Union{Tuple, NamedTuple}) = reduce(vcat, map(flat, values(x)); init = Float64[])

# FNV-1a over the bytes: `hash` may change between Julia versions. Whole words would not do,
# since the multiplication never carries a change of the sign bit into the other bits.
digest(v) = foldl((h, byte) -> (h ⊻ byte) * 0x00000100000001b3, reinterpret(UInt8, v); init = 0xcbf29ce484222325)
@assert digest([1.0, 2.0]) != digest([-1.0, -2.0])
summary_(v) = sum(v[k] * cos(0.7k) for k in eachindex(v); init = 0.0)
size_(v) = sum(abs, v; init = 0.0)

# Fields that excite every mode, without a random number generator.
rough(dims, s = 1) = reshape([sin(1.7k + s) + 0.3cos(0.61k * s + 0.2) for k in 1:prod(dims)], dims)
rough_coefficients(p, s = 1) = analyze(p, rough(gridsize(p), s))
logistic!(dU, U, ctx, params, t) = foreach((d, u) -> d .+= u .- u .^ 3 .+ 0.1cos(t), dU, U)
diffusion(λ, ds, params) = (0.05 .* λ,)
wave(λ, ds, params) = ((0, 1), (λ, -0.1))
# The digests are older than the present default of `alg`, which has its own pins at the end.
final(prob, U0; T = 0.05, dt = 0.02, alg = SpectralETDRK4()) = solve(prob, U0, (0.0, T); dt, alg).u[end]
final_by_default(prob, U0) = solve(prob, U0, (0.0, 0.05); dt = 0.02).u[end]

const PINS = Pair{String, Function}[]
pin(f, name) = push!(PINS, name => f)

const SCHEMES = (SpectralETD1(), SpectralETDRK4(), SpectralETDRK4K())

for (name, domain) in ("1D" => TorusDomain((3.0,), (16,)), "2D" => TorusDomain([1.0 0.5; 0.0 0.9], (12, 10)), "3D" => TorusDomain((1.0, 2.0, 3.0), (6, 8, 5); oversample = 3 // 2))
    pin("torus $name") do
        p = plan(domain)
        u = rough(gridsize(p))
        reaction = SpectralProblem(p, 1; symbol = diffusion, nonlinear! = logistic!)
        coupled = SpectralProblem(p, 2; symbol = wave)
        schemes = map(alg -> (final(reaction, (u,); alg), final(coupled, (u, 2 .* u); alg)), SCHEMES)
        return schemes, solve_poisson(p, u .- sum(u) / length(u)), gradient(p, analyze(p, u))
    end
end

calculus(p, a) = (v = gradient(p, a); (synthesize(p, a), v, divergence(p, v)))

pin("sphere") do
    p = plan(SphereDomain(9; oversample = 3 // 2))
    a = rough_coefficients(p)
    u = synthesize(p, a)
    reaction = SpectralProblem(p, 1; symbol = diffusion, nonlinear! = logistic!)
    return calculus(p, a), map(alg -> final(reaction, (u,); alg), SCHEMES), solve_poisson(p, u .- integrate(p, u) / 4π),
        evaluate(p, a, [0.3, 1.0], [0.2, 4.0])
end

const POINTS = ([0.0, 0.3, -0.6, 1.0], [0.0, 0.2, 0.5, 0.0], [0.0, -0.4, 0.1, 0.0])

function ball_results(p, surface, wall, points)
    a = rough_coefficients(p)
    u = synthesize(p, a)
    α = p.domain.α
    balanced = α == 0 ? wall .- integrate(surface, wall) / integrate(surface, one.(wall)) : wall
    f = α == 0 ? u .- integrate(p, u) / integrate(p, one.(u)) : u
    reaction = SpectralProblem(p, 1; symbol = diffusion, nonlinear! = logistic!)
    tables = map(name -> getfield(p, name), (:values, :derivatives, :values_adjoint, :derivatives_adjoint, :wall, :eigenvalues, :dφ, :quadrature))
    return tables, nodes(p), calculus(p, a), divergence(p, gradient(p, a); noflux = true), final(reaction, (u,)),
        harmonic_extension(p, balanced), isfinite(α) ? wall_source(p, (; wall)) : 0.0, solve_poisson(p, f),
        solve_poisson(p, f, (; wall = balanced)), solve_poisson(p, f, (; wall); shift = 1.5), evaluate(p, a, points...)
end

for boundary in (:dirichlet, :neumann, 1.5)
    pin("ball $boundary") do
        p = plan(BallDomain(6; boundary, degree = 8, oversample = 3 // 2))
        return ball_results(p, p.spheres[1], rough(gridsize(p)[1:2], 2), POINTS)
    end
    for d in (3, 4)
        pin("hyperball d = $d $boundary") do
            p = plan(HyperballDomain(d, 4; boundary, degree = 7))
            points = d == 3 ? POINTS : (POINTS..., [0.0, 0.1, 0.3, 0.0])
            return ball_results(p, p.surface, rough(gridsize(p.surface), 2), points)
        end
    end
end

for kernels in (:kernel, :generic)
    pin("ball kernels = :$kernels") do
        p = plan(BallDomain(6; degree = 8); kernels)
        return calculus(p, rough_coefficients(p))
    end
end

pin("hypersphere") do
    p = plan(HypersphereDomain(3, 5; oversample = 3 // 2))
    a = rough_coefficients(p)
    u = synthesize(p, a)
    reaction = SpectralProblem(p, 1; symbol = diffusion, nonlinear! = logistic!)
    return calculus(p, a), final(reaction, (u,)), solve_poisson(p, u .- integrate(p, u) / 2π^2), evaluate(p, a, [0.3, 1.0], [0.2, 2.0], [0.1, 4.0])
end

function cylinder_results(p, walls, heated, solver)
    a = rough_coefficients(p)
    u = synthesize(p, a)
    source!(q, T, ctx, params, t) = (q .= 0.3 .* T .- 0.1 .* T .^ 3 .+ sin(t))
    moving = map(g -> (t -> (1 + t) .* g), heated)
    results = map(((; source!), walls, moving, (; source!, moving...))) do kw
        problem = solver(p; kw...)
        problem.nonlinear! === nothing ? 0.0 : final(problem, (u,))
    end
    return synthesize(p, a), gradient(p, a), wall_load(p; walls...), wall_source(p; walls...), wall_lift(p; walls...),
        solve_poisson(p, u; shift = 0.7), solve_poisson(p, u; shift = 0.7, walls...), results
end

for (name, h) in ("Robin" => (0.5, 2.0, 0.0), "fixed" => (Inf, Inf, 1.0), "insulated" => (0.0, 0.0, 0.0))
    pin("cylinder $name") do
        d = CylinderDomain(3, 6, 5; radius = 0.7, height = 1.8, k_r = 2, k_z = 5, heat_capacity = 3, h_side = h[1], h_base = h[2], h_top = h[3])
        p = plan(d)
        nr, nz, nθ = gridsize(p)
        walls = (side = rough((nz, nθ), 2), base = rough((nr, nθ), 3), top = 0.4)
        T0 = synthesize(p, rough_coefficients(p))
        source!(q, T, ctx, params, t) = (q .= 0.3 .* T .+ sin(t))
        imex = map(order -> cylinder_imex(p, T0, (0.0, 0.1); dt = 0.019, order, source!, side = t -> (1 + t) .* walls.side, walls.top), (1, 4))
        sys = modal_system(p)
        return cylinder_results(p, walls, walls, cylinder_problem), imex, sys.D, wall_operator(sys, :side), wall_operator(sys, :base), heat_operator(sys),
            values(face_flow(sys, :side)), evaluate(p, rough_coefficients(p), [0.0, 0.3], [0.0, 0.2], [0.0, 1.1])
    end
end

pin("cylinder periodic") do
    p = plan(CylinderDomain(3, 6, 3; periodic = true, h_side = 1.5))
    walls = (; side = rough(gridsize(p)[2:3], 2))
    return cylinder_results(p, walls, walls, cylinder_problem), cylinder_imex(p, rough(gridsize(p)), (0.0, 0.1); dt = 0.02, side = 1.0)
end

for (name, h_side) in ("Neumann" => 0.0, "Robin" => 0.8, "Dirichlet" => Inf), part in ("static", "stepping")
    pin("solid torus $name, $part") do
        p = plan(SolidTorusDomain(5, 3; major_radius = 1.7, radius = 0.6, k_r = 2, k_φ = 3, heat_capacity = 1.5, h_side); threaded = false)
        dims = gridsize(p)[2:3]
        walls = (; side = isinf(h_side) ? rough(dims, 2) : (h_side .* rough(dims, 2) .+ rough(dims, 3)) ./ 2)
        a = rough_coefficients(p)
        u = synthesize(p, a)
        if part == "stepping"
            source!(dU, U, ctx, params, t) = (dU[1] .= (0.3 .* U[1] .- 0.1 .* U[1] .^ 3 .+ sin(t)) ./ 1.5)
            data = ((walls,), (params, t) -> ((; side = (1 + t) .* walls.side),))
            problems = [SpectralProblem(p, 1; symbol = (λ, ds, _) -> (λ,), nonlinear!, walls) for nonlinear! in (nothing, source!), walls in data]
            return map(problem -> final(problem, (u,)), problems)
        end
        return synthesize(p, a), gradient(p, a), wall_load(p, walls), wall_source(p, walls), wall_lift(p, walls),
            solve_poisson(p, u; shift = 0.7), solve_poisson(p, u, walls; shift = 0.7), evaluate(p, a, [1.7, 1.9], [0.0, 0.3], [0.0, 0.2])
    end
end

for (name, h) in ("flux" => (0, 0), "mixed" => (Inf, 0.7))
    pin("annulus $name") do
        p = plan(AnnulusDomain(4, 7; r1 = 0.7, r2 = 1.6, h_inner = h[1], h_outer = h[2]))
        f, inner, outer = rough(gridsize(p)), rough((gridsize(p)[2],), 2), 0.3
        return solve_poisson(p, f, (; inner, outer); shift = 0.4), solve_poisson(p, synthesize(p, analyze(p, f)), (; inner, outer); shift = 1), analyze(p, f), annulus_dtn(p.domain, 2)
    end
end

# A smooth surface that is not conformal, and a conformal one.
blob(p) = radial_embedding(p, (θ, φ) -> 1 + 0.15sin(θ) * cos(φ) * cos(θ) + 0.1cos(θ))
smooth_field((x, y, z)) = x .* y .+ 0.5 .* z .^ 2 .- 0.2 .* x

for (name, embedding) in ("general" => blob, "conformal" => (p -> mobius_embedding(p; strength = 0.3)))
    pin("surface $name") do
        p = plan(SphereDomain(10; oversample = 3 // 2))
        S = ParametricSurface(p, embedding(p)...)
        u = smooth_field(S.positions)
        a = analyze(p, u)
        f = u .- surface_mean(S, u)
        geometry = (S.normal, S.tangents, area_factor(S), S.inverse_metric, S.bounds, conformality_defect(S), surface_area(S), gauss_curvature(S))
        w = surface_vorticity_density(S, (.-S.positions[2], S.positions[1], 0.3 .* u))
        flow = surface_vorticity_problem(S; viscosity = 0.01, coriolis = 0.2 .* u, force! = logistic!)
        return geometry, surface_laplacian(S, a), surface_gradient(S, a), surface_divergence(S, surface_gradient(S, a)), surface_poisson(S, f),
            final(surface_problem(S, 2; diffusion = (0.1, 0.2), reaction! = logistic!), (u, f)), final(surface_problem(S, 2; diffusion = ((0.1, 0.05), (0, 0.2)), linear = [0 1; -1 0]), (u, f)),
            surface_imex(S, (u, f), (0.0, 0.1); dt = 0.03, diffusion = (0.1, 0.2), reaction! = logistic!),
            surface_second_order(S, u, f, (0.0, 0.1); dt = 0.03, diffusion = 0.5, reaction! = logistic!),
            surface_flow(S, w), surface_flow_energy(S, w), final(flow, (w,))
    end
end

pin("surface on a torus plan") do
    p = plan(TorusDomain((2π, 2π), (16, 14)))
    x, y = nodes(p)
    S = ParametricSurface(p, (2 .+ cos.(y)) .* cos.(x), (2 .+ cos.(y)) .* sin.(x), sin.(y))
    u = smooth_field(S.positions)
    return S.normal, S.bounds, surface_poisson(S, u .- surface_mean(S, u))
end

for (boundary, order) in ((:dirichlet, 4), (:neumann, 2), (0.8, 3))
    pin("mapped ball $boundary") do
        p = plan(BallDomain(6; boundary, degree = 7, oversample = 3 // 2))
        x, y, z = cartesian_nodes(p)
        S = MappedBall(p, x .+ 0.1 .* z .^ 2, 1.1 .* y .- 0.05 .* x .* z, 0.9 .* z .+ 0.05 .* x)
        u = boundary === :dirichlet ? (1 .- x .^ 2 .- y .^ 2 .- z .^ 2) .* (1 .+ x) : smooth_field((x, y, z))
        f = u .- solid_integrate(S, u) / solid_integrate(S, one.(u))
        wall = rough(gridsize(p)[1:2], 2) ./ 10
        geometry = (S.cofactors, S.jacobian, S.flux_tensor, S.wall_area, S.bounds)
        return geometry, solid_gradient(S, analyze(p, u)), solid_laplacian(S, analyze(p, u)), solid_poisson(S, f), solid_poisson(S, u; boundary = wall, shift = 2.0),
            final(solid_problem(S, 2; diffusion = (0.1, 0.2), reaction! = logistic!), (u, f)), final(solid_problem(S, 2; diffusion = [0.1 0.05; 0 0.2], linear = (0.3, -0.1)), (u, f)),
            solid_imex(S, (u, f), (0.0, 0.1); dt = 0.024, diffusion = (0.1, 0.2), order, reaction! = logistic!, boundary = (nothing, t -> t .* wall)),
            solid_second_order(S, u, f, (0.0, 0.05); dt = 0.03, diffusion = 0.5, reaction! = logistic!)
    end
end

pin("surface of a ball as a solid") do
    p = plan(BallDomain(6; boundary = :neumann, oversample = 3 // 2))
    s = p.spheres[1]
    x, y, z = cartesian_nodes(s)
    S = MappedBall(p, 1.2 .* x .+ 0.05 .* y .* z, y, 0.8 .* z)
    E = MM._frame_derivatives(p, S.positions)
    return S.jacobian, S.flux_tensor, MM._distortion(E, quadrature_weights(p), 0.1), MM._eigenvalue_bounds(S.flux_tensor)
end

# An octahedron split twice and stretched; the vertices come from exact arithmetic.
function octahedral_mesh(levels = 2)
    V = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    F = [(1, 3, 5), (3, 2, 5), (2, 4, 5), (4, 1, 5), (3, 1, 6), (2, 3, 6), (4, 2, 6), (1, 4, 6)]
    for _ in 1:levels
        index = Dict{Tuple{Int, Int}, Int}()
        mid(a, b) = get!(index, minmax(a, b)) do
            m = (V[a] .+ V[b]) ./ 2
            push!(V, m ./ sqrt(sum(abs2, m)))
            return length(V)
        end
        F = reduce(vcat, [(ab = mid(a, b); bc = mid(b, c); ca = mid(c, a); [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]) for (a, b, c) in F])
    end
    return [(1.0x + 0.1z^2, 1.2y, 1.5z) for (x, y, z) in V], F
end

pin("mesh map") do
    V, F = octahedral_mesh()
    p = plan(SphereDomain(12))
    m = sphere_map(p, V, F)
    limited = sphere_map(p, V, F; bandlimit = 6)
    return m.vertex_points, (m.X, m.Y, m.Z), m.weights, (limited.X, limited.Y, limited.Z), limited.smoothing,
        MM._progressive_parameterisation(MM._triples(Float64, V), MM._triples(Int, F))
end

pin("Navier-Stokes") do
    flows = map(((2, 2), (2, 3), (3, 3))) do (d, components)
        p = plan(TorusDomain(ntuple(i -> 2π / i, d), ntuple(i -> 12 - 2i, d); oversample = 3 // 2))
        U = synthesize_vector(p, leray_projection(p, analyze_vector(p, ntuple(i -> rough(gridsize(p), i), components))))
        prob = navier_stokes_problem(p; viscosity = 0.02, components, force! = (f, U, ctx, params, t) -> f[1] .+= 0.1 .* U[2])
        return final(prob, U), flow_pressure(p, analyze_vector(p, U))
    end
    p = plan(SphereDomain(9; oversample = 3 // 2))
    return flows, final(vorticity_problem(p; viscosity = 0.01, rotation = 1.0), (synthesize(p, rough_coefficients(p)),))
end

pin("Maxwell") do
    p = plan(TorusDomain((2π, 2π, 2π), (8, 6, 7)))
    x, y, z = nodes(p)
    U = ntuple(i -> rough(gridsize(p), i), 6)
    permittivity = 2 .+ 0.2 .* cos.(x)
    solution = final(maxwell_problem(p; permittivity, permeability = 1.5), U)
    cavity = CavityPlan(5; oversample = 3 // 2)
    V = to_grid(cavity, to_coefficients(cavity, ntuple(i -> rough(gridsize(cavity), i), 6)))
    current!(J, ctx, params, t) = foreach((j, d) -> j .= 0.1 .* d, J, to_grid(ctx.plan, ctx.a)[1:3])
    driven = final(maxwell_problem(cavity; permittivity = 2, current!), V)
    return solution, maxwell_energy(p, solution; permittivity, permeability = 1.5), driven, maxwell_energy(cavity, driven; permittivity = 2)
end

# An external project uses these names and `CylinderModes.X`.
pin("cylinder internals") do
    ρ, w = MM._cylinder_disc_rule(7)
    r, ζ = [0.0, 0.2, 0.55, 1.0], [0.0, 0.3, 1.0]
    disc = [MM._cylinder_disc_functions(m, N, r) for (m, N) in ((0, 2), (0, 9), (1, 6), (2, 2), (5, 11))]
    slab = [MM._cylinder_slab_functions(J, ζ) for J in (2, 3, 8)]
    modes = map(((0, 0.0), (0, 0.5), (0, Inf), (3, 0.0), (3, 2.0), (3, Inf))) do (m, biot)
        q = MM._cylinder_modes(MM._cylinder_disc_functions(m, 9, ρ)[1], w, MM._cylinder_disc_stiffness(m, 9), [biot]; conserved = m == 0 && biot == 0)
        return q.λ, q.X, q.load, q.lift, q.projection, q.mean
    end
    return (ρ, w), map(MM._cylinder_disc_rule, (2, 3, 20)), Tuple(disc), Tuple(slab), modes, map(m -> MM._cylinder_disc_stiffness(m, 9), (0, 3, 9))
end

pin("default stepper, closed domains") do
    torus, sphere = plan(TorusDomain([1.0 0.5; 0.0 0.9], (12, 10))), plan(SphereDomain(9; oversample = 3 // 2))
    u = rough(gridsize(torus))
    return final_by_default(SpectralProblem(torus, 1; symbol = diffusion, nonlinear! = logistic!), (u,)),
        final_by_default(SpectralProblem(torus, 2; symbol = wave, nonlinear! = logistic!), (u, 2 .* u)),
        final_by_default(SpectralProblem(sphere, 1; symbol = diffusion, nonlinear! = logistic!), (synthesize(sphere, rough_coefficients(sphere)),))
end

for (name, domain) in ("ball" => BallDomain(6; boundary = :dirichlet, degree = 8), "annulus" => AnnulusDomain(4, 7; r1 = 0.7, r2 = 1.6, h_inner = Inf, h_outer = 0.7))
    pin("default stepper, $name with moving walls") do
        p = plan(domain)
        walls = NamedTuple(face => rough(MM._wall_size(p, face), 2) for face in keys(wall_faces(p)))
        problem = SpectralProblem(p, 1; symbol = diffusion, nonlinear! = logistic!, walls = (_, t) -> (map(g -> (1 + t) .* g, walls),), diffusion = 0.05)
        return final_by_default(problem, (synthesize(p, rough_coefficients(p)),))
    end
end

pin("default stepper, cylinder") do
    p = plan(CylinderDomain(3, 6, 5; radius = 0.7, height = 1.8, k_r = 2, k_z = 5, heat_capacity = 3, h_side = Inf, h_top = 1))
    source!(q, T, ctx, params, t) = (q .= 0.3 .* T .- 0.1 .* T .^ 3 .+ sin(t))
    return final_by_default(cylinder_problem(p; source!, side = t -> 1 + t), (synthesize(p, rough_coefficients(p)),))
end

const PLATFORM = "julia 1.12.6, alderlake, FFTL 0.3.6, check-bounds 0"

# name => (digest, weighted sum, sum of absolute values)
const RECORDED = Dict{String, Tuple{UInt64, Float64, Float64}}(
    "torus 1D" => (0x54cac4f5eb137838, -7.182506730428754, 241.40196305467722),
    "torus 2D" => (0x57a9e4ec72055532, -9.362939539653363, 6811.921500848745),
    "torus 3D" => (0x0a760bc186847f78, -6.057087462283057, 124.69307646647644),
    "sphere" => (0x1c13ad3c2a2f2553, -97.12901250352255, 1765.5590525895243),
    "ball dirichlet" => (0x6edab9b561539a83, -324.89041278570386, 10566.292619148018),
    "hyperball d = 3 dirichlet" => (0x63e4b85bd535cc96, 60.46166382397689, 4230.184828430799),
    "hyperball d = 4 dirichlet" => (0x9e8f883c52a86f2f, 161.65062425201364, 8493.336500475069),
    "ball neumann" => (0xf0dba1a6fb0a15d0, 413.30696710669355, 31719.345878553257),
    "hyperball d = 3 neumann" => (0x08498ae31f5c71c5, -51.365679243148605, 12260.248803536235),
    "hyperball d = 4 neumann" => (0x782d797aef57ac95, -764.1778298636161, 27955.168095015175),
    "ball 1.5" => (0x29f341976298ae66, 431.5472270473313, 33379.477613931296),
    "hyperball d = 3 1.5" => (0xa8dbe5bb979a3e94, -51.98204886881998, 13040.116607787202),
    "hyperball d = 4 1.5" => (0xaa0eb739b41aad1d, -770.8240103042162, 29714.843673335276),
    "ball kernels = :kernel" => (0x1850a601dfb44a51, 110.86413588531589, 2378.127687716351),
    "ball kernels = :generic" => (0x1850a601dfb44a51, 110.86413588531589, 2378.127687716351),
    "hypersphere" => (0x7323c63ea1c007d2, 1.2246438146936818, 894.6569030748802),
    "cylinder Robin" => (0x2895f633901ae587, -98.48752386370636, 35234.515214393876),
    "cylinder fixed" => (0x914908e2b71d7881, 477.96439105426396, 19526.8555719592),
    "cylinder insulated" => (0xcb3cae8dd6b0ce34, -65.24603675491606, 33830.2010795971),
    "cylinder periodic" => (0x3db5a1c821f749ae, 8.370977250570315, 4716.753494195601),
    "solid torus Neumann, static" => (0x0e3bff56bcaa5456, 50.90468699697972, 7740.259150255163),
    "solid torus Neumann, stepping" => (0x5da577075a397fad, -0.37852477132304585, 179.64845762182418),
    "solid torus Robin, static" => (0xd00dacdb9b3d6d98, 43.34750348696041, 8712.681617819542),
    "solid torus Robin, stepping" => (0xe00a63661d66ef16, -0.3034185176370591, 166.44943940693517),
    "solid torus Dirichlet, static" => (0x8f8a140f4f71e8f0, 108.10575185586501, 14631.99696901893),
    "solid torus Dirichlet, stepping" => (0xd9a765c1efeb2be1, -0.35986947526922564, 535.268317151275),
    "annulus flux" => (0xb4b7699e339069a1, 4.871873271166985, 141.2399058813228),
    "annulus mixed" => (0x96495bdc99ab6893, 4.200159995890272, 53.78018831986535),
    "surface general" => (0x964d172f03136c88, 15.890115272048092, 9629.565330708809),
    "surface conformal" => (0xb8fe5823b2350fc5, 28.060871708340386, 9754.218020805056),
    "surface on a torus plan" => (0x96d2cd017073d496, 20.015283334518656, 803.9249834262143),
    "mapped ball dirichlet" => (0x3771abdd3cb8bca6, 36.51040756120199, 27529.79814727167),
    "mapped ball neumann" => (0xc219135045678d40, 540.6227200209231, 27127.815255072434),
    "mapped ball 0.8" => (0x5353afba32dd4c14, 752.7494326792792, 31230.22029748141),
    "surface of a ball as a solid" => (0xdd263d94dffc7bfc, 17.41254753176684, 8416.249089521367),
    "mesh map" => (0xa877c5e21a2daee4, 2.3367080144601644, 2066.594894500231),
    "Navier-Stokes" => (0x252417dc132fd6af, 2.775702215695964, 424.6973210327293),
    "Maxwell" => (0xc5f42319d19acc9a, -55.340345222082554, 1736.9659585727507),
    "cylinder internals" => (0x916d6a887e7e2add, -1992.1443623777811, 9552.876899108067),
    "default stepper, closed domains" => (0x75f09a069ae76445, -3.868687474672313, 754.2156811573063),
    "default stepper, ball with moving walls" => (0x95d0f186588c32b5, 3.729321514736241, 137.7425018915973),
    "default stepper, annulus with moving walls" => (0xf1e01eaf390b7073, 0.5955190814765601, 33.783521959445494),
    "default stepper, cylinder" => (0xb1db601570634f55, -0.2848686522674571, 74.09326416130186),
)

function run_pins()
    threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        return [name => (v = flat(f()); (digest(v), summary_(v), size_(v))) for (name, f) in PINS]
    finally
        BLAS.set_num_threads(threads)
    end
end

if get(ENV, "PIN_RECORD", "false") == "true"
    println("const PLATFORM = ", repr(platform()))
    foreach(((name, value),) -> println("    ", repr(name), " => ", value, ","), run_pins())
else
    @testset "$name" for (name, (bits, total, magnitude)) in run_pins()
        recorded = RECORDED[name]
        @test total ≈ recorded[2] atol = 1.0e-9 * recorded[3]
        @test magnitude ≈ recorded[3] rtol = 1.0e-9
        platform() == PLATFORM && @test bits == recorded[1]
    end
end

end # module
