# julia --project=bench -t 4 bench/ball_timings.jl
using ModesOnManifolds, JSON3, Printf
using FFTW  # CPU transforms; not a dependency of ModesOnManifolds

const OUTPUT = joinpath(@__DIR__, "results", "ball_timings.json")

# Fastest of `n` runs after a warm-up, in milliseconds.
fastest(f, n) = (f(); 1e3 * minimum(@elapsed(f()) for _ in 1:n))
bistable!(dU, U, ctx, params, t) = (dU[1] .= U[1] .- U[1] .^ 3)
initial(x, y, z) = sin(3x) * cos(2y) + z / 2
real_unknowns(p) = (λ = laplacian_eigenvalues(p); count(!iszero, view(λ, :, 1, :)) + 2 * count(!iszero, view(λ, :, 2:size(λ, 2), :)))

function time_ball(L, oversample)
    d = BallDomain(L; boundary = :neumann, oversample)
    plan(d)
    plan_seconds = @elapsed p = plan(d)
    u = initial.(cartesian_nodes(p)...)
    a = analyze(p, u)
    v, b, g = similar(u), similar(a), gradient(p, a)
    problem = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (0.01 .* λ,), nonlinear! = bistable!)
    stepper = ETDStepper(problem, 0.01)
    state = to_coefficients(p, (u,))
    synthesize!(v, p, a)
    return (; L, oversample, grid = gridsize(p), real_unknowns = real_unknowns(p) + 1, plan_seconds,
        round_trip_error = maximum(abs, analyze!(b, p, v) .- a),
        analyze_ms = fastest(() -> analyze!(b, p, u), 15), synthesize_ms = fastest(() -> synthesize!(v, p, a), 15),
        gradient_ms = fastest(() -> gradient(p, a), 5), divergence_ms = fastest(() -> divergence(p, g), 5),
        etdrk4_step_ms = fastest(() -> step!(stepper, state, 0.0), 5))
end

# Per-step cost on a mapped solid (star-shaped, 1 + 0.6 bump), averaged over a short run.
function time_solid(L, oversample; steps = 20)
    p = plan(BallDomain(L; boundary = :neumann, oversample))
    X = cartesian_nodes(p)
    scale = map((x, y, z) -> 1 + 0.6 * (0.25 * (x^3 - 3x * y^2) + 0.3 * y * z + 0.2 * z^3), X...)
    S = MappedBall(p, map(x -> scale .* x, X)...)
    u = initial.(S.positions...)
    h = 0.01
    imex = solid_imex(S, (u,), (0.0, steps * h); dt = h, diffusion = (0.01,), reaction! = bistable!)
    wave = solid_second_order(S, u, zero(u), (0.0, steps * h); dt = h, diffusion = 1.0)
    split = solid_problem(S, 1; diffusion = (0.01,), reaction! = bistable!)
    stepper = ETDStepper(split, h)
    state = to_coefficients(p, (u,))
    return (; L, oversample, grid = gridsize(p),
        # Two run lengths, so that the start-up steps cancel.
        imex_step_ms = (fastest(() -> solid_imex(S, (u,), (0.0, 2steps * h); dt = h, diffusion = (0.01,), reaction! = bistable!), 2) -
            fastest(() -> solid_imex(S, (u,), (0.0, steps * h); dt = h, diffusion = (0.01,), reaction! = bistable!), 2)) / steps,
        imex_iterations = imex.iterations,
        wave_step_ms = fastest(() -> solid_second_order(S, u, zero(u), (0.0, steps * h); dt = h, diffusion = 1.0), 2) / steps,
        wave_iterations = wave.iterations,
        split_etdrk4_step_ms = fastest(() -> step!(stepper, state, 0.0), 5))
end

function report(r)
    println(join((string(k, "=", v isa AbstractFloat ? @sprintf("%.3g", v) : v) for (k, v) in pairs(r)), "  "))
    flush(stdout)
    return r
end

load_before = Sys.loadavg()
ball = [report(time_ball(L, s)) for (L, s) in ((16, 2), (32, 1), (32, 2), (64, 1), (64, 2), (128, 1))]
solid = [report(time_solid(L, s)) for (L, s) in ((16, 2), (32, 1), (32, 2))]
mkpath(dirname(OUTPUT))
open(OUTPUT, "w") do io
    JSON3.pretty(io, (; julia = string(VERSION), threads = Threads.nthreads(), cpu = Sys.cpu_info()[1].model,
        host = gethostname(), load_before, load_after = Sys.loadavg(), ball, solid))
end
println("wrote ", OUTPUT)
