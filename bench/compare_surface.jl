# Mesh -> sphere -> spectral solve, against Ferrite on the same mesh.
#   julia --project=bench -t 8 bench/compare_surface.jl <shape>... [smoke|deep|resolve|times]
# shape: blob ellipsoid dumbbell spike05 spike1 spike2, or all.
#
# Every shape is a radial graph r(d) over the unit sphere, so besides the mesh
# pipeline ("mesh") the spectral solver also runs on the exact embedding
# ("analytic"), which separates geometry error from solver error. The reference
# is Ferrite P2 on the finest mesh. Errors are area-weighted relative L2 at the
# vertices of the level-3 icosphere, which every finer mesh contains.
# Writes bench/results/compare_surface_<shape>.json.

using LinearAlgebra, SparseArrays, Printf, JSON3
import ModesOnManifolds as HL
using FFTW # CPU transforms; a weak dependency of ModesOnManifolds
include(joinpath(@__DIR__, "meshes.jl"))
include(joinpath(@__DIR__, "ferrite", "problems.jl"))
import .FerriteRef as FR
BLAS.set_num_threads(1)

const SMOKE = "smoke" in ARGS
const DEEP = "deep" in ARGS # only the level-7 mesh pipeline, to follow the geometry error further
const RESOLVE = "resolve" in ARGS # higher bandlimits and a time-step sweep on the level-6 mesh
const TIMES = "times" in ARGS # heat and Allen-Cahn with the step swept on every configuration, for time-to-accuracy
const REPS = SMOKE ? 1 : 3
const BUDGET = 60.0 # seconds per solve; finer time steps are skipped beyond it

## Shapes

const SHAPES = Dict(
    "blob" => d -> _blob_radius(d),
    "ellipsoid" => d -> 1 / norm(d ./ (1.0, 1.2, 1.5)),
    "dumbbell" => d -> 0.3 + 1.2 * d[3]^2,
    # one smooth protrusion of height A towards +z, angular half-width ~0.4
    "spike05" => d -> 1 + 0.5 * exp((d[3] - 1) / 0.08),
    "spike1" => d -> 1 + 1.0 * exp((d[3] - 1) / 0.08),
    "spike2" => d -> 1 + 2.0 * exp((d[3] - 1) / 0.08),
)
const CONCENTRATED = ("dumbbell", "spike05", "spike1", "spike2")

function radial_mesh(r, level)
    s = icosphere(level)
    project(p) = (d = p ./ norm(p); r(d) .* d)
    return (vertices = map(project, s.vertices), triangles = s.triangles, project = project)
end

direction(θ, φ) = (sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ))

## Problems, as functions of the position on the surface

const T_END = Dict("heat" => 0.1, "allen_cahn" => 2.0, "gray_scott" => 500.0)
const EPS = 0.1
const GS = (Du = 8e-4, Dv = 4e-4, F = 0.035, k = 0.06)

source((x, y, z)) = x * y + z^3 / 2 + sin(2x)
heat_u0((x, y, z)) = sin(3x) + y * z
allen_u0((x, y, z)) = 0.3 * sin(4x) * cos(3y) + 0.2z
patch(p) = min(1.0, sum(c -> exp(-20 * sum(abs2, p .- c)),
    ((0.9, 0.0, 0.3), (-0.5, 0.7, 0.0), (-0.3, -0.8, -0.2), (0.0, 0.1, 1.1), (0.2, -0.1, -0.9))))
gs_u0(p) = 1 - 0.5patch(p)
gs_v0(p) = 0.5patch(p)

# time steps of the reference, of the accuracy grid, and of the timing sweeps
const REFERENCE_STEPS = Dict("poisson" => 0, "heat" => 400, "allen_cahn" => 800, "gray_scott" => 1000)
const FIXED_STEPS = Dict("poisson" => 0, "heat" => 40, "allen_cahn" => 100, "gray_scott" => 500)
const SWEEP = Dict("poisson" => [0], "heat" => [5, 10, 20, 40, 80, 160], "allen_cahn" => [25, 50, 100, 200, 400, 800],
    "gray_scott" => [250, 500, 1000])
const PROBLEMS = ["poisson", "heat", "allen_cahn", "gray_scott"]

allen!(dU, U, ctx, q, t) = (dU[1] .= U[1] .- U[1] .^ 3)
function gray!(dU, (u, v), ctx, q, t)
    dU[1] .= GS.F .* (1 .- u) .- u .* v .^ 2
    dU[2] .= u .* v .^ 2 .- (GS.F + GS.k) .* v
end

## Ferrite

function fem_solve(problem, fem, nsteps)
    if problem == "poisson"
        r = FR.solve_poisson(fem, source)
        return r.u, r.factor_time, r.step_time
    end
    T = T_END[problem]
    r = problem == "heat" ? FR.solve_heat(fem, heat_u0; T, dt = T / nsteps) :
        problem == "allen_cahn" ? FR.solve_allen_cahn(fem, allen_u0; ε = EPS, T, dt = T / nsteps) :
        FR.solve_gray_scott(fem, gs_u0, gs_v0; GS..., T, dt = T / nsteps)
    return problem == "gray_scott" ? r.v : r.u, r.factor_time, r.step_time
end

## Spectral

# Returns (setup, run): `run()` gives the coefficients of the compared field.
function spectral_prepare(problem, S, nsteps)
    p = S.plan
    X, Y, Z = S.positions
    on_surface(f) = broadcast((a, b, c) -> f((a, b, c)), X, Y, Z)
    iterations = Ref(0)
    if problem == "poisson"
        f = on_surface(source)
        f .-= HL.surface_mean(S, f)
        return 0.0, () -> (s = HL.surface_poisson(S, f); iterations[] = s.iterations; HL.analyze(p, s.u)), iterations
    end
    U0, prob = if problem == "heat"
        (on_surface(heat_u0),), HL.surface_problem(S, 1; diffusion = (1.0,))
    elseif problem == "allen_cahn"
        (on_surface(allen_u0),), HL.surface_problem(S, 1; diffusion = (EPS^2,), reaction! = allen!)
    else
        (on_surface(gs_u0), on_surface(gs_v0)), HL.surface_problem(S, 2; diffusion = (GS.Du, GS.Dv), reaction! = gray!)
    end
    h = T_END[problem] / nsteps
    setup = @elapsed stepper = HL.ETDStepper(prob, h)
    function run()
        u = HL.to_coefficients(p, U0)
        for k in 0:(nsteps - 1)
            HL.step!(stepper, u, k * h)
        end
        return u[:, :, end]
    end
    return setup, run, iterations
end

## Records

records = []
failures = []

function save(shape, extra)
    out = joinpath(@__DIR__, "results", "compare_surface_$shape$(SMOKE ? "_smoke" : DEEP ? "_deep" : RESOLVE ? "_resolve" : TIMES ? "_times" : "").json")
    mkpath(dirname(out))
    open(out, "w") do io
        JSON3.pretty(io, (; records, failures, extra...); allow_inf = true)
    end
end

function record!(problem, shape, method; resolution, unknowns, nsteps, scheme, error, setup, solve, threads, extra...)
    r = (; problem, case = shape, method, resolution, unknowns, dt = nsteps == 0 ? 0.0 : T_END[problem] / nsteps,
        nsteps, scheme, tol = 0.0, error, setup_seconds = setup, solve_seconds = solve, reps = REPS, threads,
        machine = gethostname(), load = Sys.loadavg()[1], extra...)
    push!(records, r)
    detail = join(("$k=$(v isa AbstractFloat ? @sprintf("%.3g", v) : v)" for (k, v) in pairs(values(extra))), " ")
    @printf("%-10s %-9s %-16s res %3d n %7d steps %5d error %9.2e setup %8.4f solve %9.5f %s\n",
        problem, shape, method, resolution, unknowns, nsteps, error, setup, solve, detail)
    flush(stdout)
    return r
end

function timed(run)
    seconds = @elapsed result = run()
    for _ in 1:REPS
        seconds < 1 || break
        seconds = min(seconds, @elapsed run())
    end
    return result, seconds
end

# A surface for the spectral solver, with its one-off costs. `points` are the
# sphere positions of the comparison vertices.
function mesh_surface(mesh, sphere_points, L, lb, ncompare; threaded)
    planning = @elapsed p = HL.plan(HL.SphereDomain(L; oversample = 2); threaded)
    local m
    embedding = @elapsed m = HL.sphere_map(p, mesh.vertices, mesh.triangles; points = sphere_points, bandlimit = lb)
    construction = @elapsed S = HL.ParametricSurface(p, m.X, m.Y, m.Z)
    points = ntuple(k -> m.vertex_points[k, 1:ncompare], 3)
    return S, points, (; planning, embedding, construction), m
end

function analytic_surface(r, L, compare_directions; threaded)
    planning = @elapsed p = HL.plan(HL.SphereDomain(L; oversample = 2); threaded)
    construction = @elapsed begin
        radius(θ, φ) = r(direction(θ, φ))
        S = HL.ParametricSurface(p, HL.radial_embedding(p, radius)...)
    end
    points = ntuple(k -> [d[k] for d in compare_directions], 3)
    return S, points, (; planning, embedding = 0.0, construction)
end

geometry_numbers(S) = (; area = HL.surface_area(S), defect = HL.conformality_defect(S),
    area_contrast = maximum(S.area_factor) / minimum(S.area_factor), metric_ratio = S.bounds[2] / S.bounds[1])

function run_shape(shape)
    r = SHAPES[shape]
    empty!(records)
    empty!(failures)
    fem_levels = SMOKE ? (3:4) : (3:6)
    reference_level = SMOKE ? 5 : 7
    mesh_levels = SMOKE ? [4] : [4, 5, 6]
    Ls = SMOKE ? [(32, 16)] : shape in CONCENTRATED ?
        [(32, 32), (64, 32), (64, 64), (128, 64), (128, 128), (256, 128)] :
        [(32, 16), (32, 32), (64, 32), (64, 48), (128, 64), (128, 128)]
    analytic_Ls = SMOKE ? [32] : shape in CONCENTRATED ? [32, 64, 128, 256] : [16, 32, 64, 128]
    problems = shape == "blob" || shape == "ellipsoid" ? PROBLEMS : PROBLEMS[1:3]

    if DEEP
        fem_levels, analytic_Ls, mesh_levels, Ls = 1:0, Int[], [7], [(64, 48), (128, 64), (128, 128)]
        problems = problems[1:3]
    end
    if RESOLVE
        fem_levels, analytic_Ls, mesh_levels, Ls = 1:0, [128], [6], [(128, 128), (256, 192), (256, 256)]
        problems = problems[1:3]
    end
    if TIMES
        analytic_Ls, mesh_levels, Ls = [32, 64, 128], [4, 5, 6], [(32, 32), (64, 48)]
        problems = ["heat", "allen_cahn"]
    end
    resolve_steps(problem) = problem == "poisson" ? [0] : problem == "heat" ? [40, 160, 640] : [100, 400]

    comparison = radial_mesh(r, 3)
    ncompare = length(comparison.vertices)
    weights = vertex_areas(comparison)
    directions = [v ./ norm(v) for v in comparison.vertices]
    distance(u, ref) = sqrt(sum(weights .* abs2.(u .- ref)) / sum(weights .* abs2.(ref)))

    # Ferrite: the reference, then P1 and P2 on coarser meshes
    references = Dict{String, Vector{Float64}}()
    reference_info = Dict{String, Any}()
    fine = FR.assemble_surface(radial_mesh(r, reference_level); order = 2)
    coarser = FR.assemble_surface(radial_mesh(r, reference_level - 1); order = 2)
    for problem in problems
        u, _, _ = fem_solve(problem, fine, REFERENCE_STEPS[problem])
        references[problem] = u[1:ncompare]
        v, _, _ = fem_solve(problem, coarser, REFERENCE_STEPS[problem] ÷ 2)
        reference_info[problem] = (; solver = "Ferrite P2", level = reference_level, nsteps = REFERENCE_STEPS[problem],
            error_estimate = distance(v[1:ncompare], references[problem]))
        println(shape, " ", problem, " reference: ", reference_info[problem])
    end
    extra = (; references = reference_info, comparison_points = ncompare)

    # P2-flat sees only the vertices, as the mesh pipeline does; P2 also gets the
    # exact surface at the edge midpoints.
    for (name, order, curved) in (("P1", 1, true), ("P2-flat", 2, false), ("P2", 2, true)), level in fem_levels
        mesh = radial_mesh(r, level)
        fem = FR.assemble_surface(mesh; order, curved)
        assembly = min(fem.assembly_time, FR.assemble_surface(mesh; order, curved).assembly_time)
        for problem in problems
            steps = TIMES || level == fem_levels[end] ? SWEEP[problem] : [FIXED_STEPS[problem]]
            for n in steps
                u, factor, solve = fem_solve(problem, fem, n)
                for _ in 2:REPS
                    solve < 1 || break
                    solve = min(solve, fem_solve(problem, fem, n)[3])
                end
                record!(problem, shape, "ferrite-$name"; resolution = level, unknowns = FR.ndofs_fem(fem), nsteps = n,
                    scheme = problem == "poisson" ? "direct" : problem == "heat" ? "cn" : "sbdf2",
                    error = distance(u[1:ncompare], references[problem]), setup = assembly + factor, solve,
                    threads = 1, assembly_seconds = assembly, factor_seconds = factor)
                solve > BUDGET / 2 && break
            end
        end
    end
    save(shape, extra)

    function spectral_runs(S, points, costs, method, resolution, nsteps_list, problems; threads, geometry...)
        for problem in problems, n in nsteps_list(problem)
            try
                stepper, run, iterations = spectral_prepare(problem, S, n)
                a, solve = timed(run)
                error = distance(HL.evaluate(S.plan, a, points...), references[problem])
                record!(problem, shape, method; resolution, unknowns = (resolution + 1)^2, nsteps = n,
                    scheme = problem == "poisson" ? (iterations[] == 0 ? "direct" : "pcg") : "etdrk4",
                    error = isfinite(error) ? error : Inf, setup = sum(costs) + stepper, solve, threads,
                    costs..., stepper_seconds = stepper, iterations = iterations[], geometry...)
                solve > BUDGET && break
            catch err
                push!(failures, (; problem, method, resolution, nsteps = n, message = sprint(showerror, err)))
                println("FAILED ", problem, " ", method, " L=", resolution, ": ", first(sprint(showerror, err), 300))
            end
        end
    end
    fixed(problem) = [FIXED_STEPS[problem]]
    sweep(problem) = SWEEP[problem]

    # exact geometry
    for L in analytic_Ls, threaded in (RESOLVE ? (true,) : L <= 128 ? (false, true) : (true,))
        S, points, costs = analytic_surface(r, L, directions; threaded)
        spectral_runs(S, points, costs, threaded ? "analytic-mt" : "analytic-serial", L, RESOLVE ? resolve_steps : TIMES || L == 64 ? sweep : fixed,
            problems; threads = threaded ? Threads.nthreads() : 1, geometry_numbers(S)...)
        save(shape, extra)
    end

    # the mesh pipeline
    for level in mesh_levels
        mesh = radial_mesh(r, level)
        local sphere_points, quality
        parameterisation = try
            seconds = @elapsed sphere_points = HL.spherical_parameterisation(mesh.vertices, mesh.triangles)
            quality = HL.parameterisation_quality(mesh.vertices, mesh.triangles, sphere_points)
            seconds
        catch err
            push!(failures, (; stage = "parameterisation", level, message = sprint(showerror, err)))
            println("FAILED parameterisation level=", level, ": ", sprint(showerror, err))
            continue
        end
        @printf("%s level %d: parameterisation %.3f s, mesh area contrast %.3g, angle mean %.3g max %.3g deg, flipped %d, bijective %s\n",
            shape, level, parameterisation, quality.area_contrast, quality.angle_mean, quality.angle_max,
            quality.flipped, quality.bijective)
        for (L, lb) in Ls, threaded in (RESOLVE ? (true,) : L <= 128 ? (false, true) : (true,))
            try
                S, points, costs, m = mesh_surface(mesh, sphere_points, L, lb, ncompare; threaded)
                g = (; level, lb, smoothing_max = m.smoothing.max, smoothing_rms = m.smoothing.rms,
                    mesh_area_contrast = quality.area_contrast, geometry_numbers(S)...)
                timing = (L, lb) == (64, 32) && level == 5
                spectral_runs(S, points, (; parameterisation, costs...), threaded ? "mesh-mt" : "mesh-serial", L,
                    RESOLVE ? resolve_steps : TIMES || timing ? sweep : fixed, problems; threads = threaded ? Threads.nthreads() : 1, g...)
            catch err
                push!(failures, (; stage = "embedding", level, L, lb, message = sprint(showerror, err)))
                println("FAILED embedding level=", level, " L=", L, " lb=", lb, ": ", first(sprint(showerror, err), 300))
            end
        end
        save(shape, extra)
    end
    save(shape, extra)
    println("failures: ", length(failures), "  load ", Sys.loadavg())
end

mesh_triangles(level) = icosphere(level).triangles

const CHOSEN = "all" in ARGS ? ["blob", "ellipsoid", "dumbbell", "spike05", "spike1", "spike2"] : filter(in(keys(SHAPES)), ARGS)
isempty(CHOSEN) && error("name a shape: $(join(keys(SHAPES), ' ')) or all")
# Compile the spectral path so that no setup time includes it.
function warm_up()
    mesh = radial_mesh(SHAPES["blob"], 3)
    sphere_points = HL.spherical_parameterisation(mesh.vertices, mesh.triangles)
    for threaded in (false, true)
        S, points, _, _ = mesh_surface(mesh, sphere_points, 32, 16, 10; threaded)
        analytic_surface(SHAPES["blob"], 32, [(1.0, 0.0, 0.0)]; threaded)
        for problem in PROBLEMS
            _, run, _ = spectral_prepare(problem, S, 2)
            HL.evaluate(S.plan, run(), points...)
        end
    end
end

warm_up()
foreach(run_shape, CHOSEN)
