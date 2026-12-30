# Convergence and timing of the Ferrite reference solvers against exact solutions
# on the unit sphere. Writes bench/results/ferrite_validation.json.
#   julia --project=bench -t 8 bench/ferrite/validate.jl

using JSON3, Printf, LinearAlgebra
using Ferrite: Ferrite
include(joinpath(@__DIR__, "..", "meshes.jl"))
include(joinpath(@__DIR__, "problems.jl"))
using .FerriteRef
BLAS.set_num_threads(1) # threaded OpenBLAS does not speed up these sparse solves and adds timing noise

const λ = 6.0 # -Δ_s(xy) = 6xy, a degree-2 harmonic
harmonic(p) = p[1] * p[2]
const SERIES = [("P1", 1, true, 2:7), ("P2", 2, true, 2:6), ("P2-flat", 2, false, 2:6)]

mnorm(fem, e) = sqrt(dot(e, fem.M * e))
order(e, n) = [NaN; [2 * log(e[i - 1] / e[i]) / log(n[i] / n[i - 1]) for i in 2:length(e)]]

rows = []
for (label, p, curved, levels) in SERIES
    for nsub in levels
        fem = assemble_surface(icosphere(nsub); order = p, curved)
        h = sqrt(4π / ndofs_fem(fem))
        add!(problem, r, exact) = push!(rows, (; problem, element = label, nsub, ndofs = r.ndofs, h,
            error = l2_error(fem, r.u, exact), assembly = fem.assembly_time, r.factor_time, r.step_time, r.time))

        add!("poisson", solve_poisson(fem, harmonic), x -> -harmonic(x) / λ)
        println("done ", label, " nsub=", nsub); flush(stdout)
        label == "P2-flat" && continue
        T = 0.1
        decay(x) = exp(-λ * T) * harmonic(x)
        add!("heat CN, 400 steps", solve_heat(fem, harmonic; T, dt = T / 400), decay)
        nsub <= 6 && add!("heat FBDF, rtol 1e-8", solve_heat(fem, harmonic; T, method = :ode, reltol = 1e-8, abstol = 1e-10), decay)
        T = 1.0
        wave(x) = cos(sqrt(λ) * T) * harmonic(x)
        add!("wave Newmark, 1000 steps", solve_wave(fem, harmonic; T, dt = 1e-3), wave)
        p == 1 && add!("wave leapfrog, 1000 steps", solve_wave(fem, harmonic; T, dt = 1e-3, scheme = :leapfrog), wave)
    end
end

println("\nSpatial convergence (relative L2 error against the exact solution)")
@printf("%-26s %-8s %8s %10s %6s %9s %9s %9s\n", "problem", "element", "unknowns", "error", "order", "assem[s]", "factor[s]", "step[s]")
for key in unique((r.problem, r.element) for r in rows)
    s = filter(r -> (r.problem, r.element) == key, rows)
    for (r, o) in zip(s, order([r.error for r in s], [r.ndofs for r in s]))
        @printf("%-26s %-8s %8d %10.3e %6.2f %9.4f %9.4f %9.4f\n", r.problem, r.element, r.ndofs, r.error, o,
            r.assembly, r.factor_time, r.step_time)
    end
end

# Temporal order against a small-step solve on the same mesh, so that the spatial
# error cancels.
fem = assemble_surface(icosphere(4); order = 2)
smooth(x) = 0.3 + x[1] * x[2] + 0.5x[3]
spot(x) = exp(-8 * ((x[1])^2 + x[2]^2 + (x[3] - 1)^2))
# last entry: exact solution where there is one
cases = [
    ("heat CN", 0.1, (T, dt) -> solve_heat(fem, harmonic; T, dt).u, x -> exp(-λ * 0.1) * harmonic(x)),
    ("wave Newmark", 1.0, (T, dt) -> solve_wave(fem, harmonic; T, dt).u, x -> cos(sqrt(λ)) * harmonic(x)),
    ("allen-cahn SBDF2", 2.0, (T, dt) -> solve_allen_cahn(fem, smooth; ε = 0.1, T, dt).u, nothing),
    ("gray-scott SBDF2", 40.0, (T, dt) -> solve_gray_scott(fem, x -> 1 - 0.5spot(x), x -> 0.25spot(x);
        Du = 2e-3, Dv = 1e-3, F = 0.06, k = 0.062, T, dt).u, nothing),
]
temporal = []
println("\nTemporal self-convergence (M-norm difference from a 2560-step solve, P2, nsub = 4)")
for (problem, T, run, exact) in cases
    reference = run(T, T / 2560)
    previous = NaN
    for n in (10, 20, 40, 80, 160, 320)
        u = run(T, T / n)
        err = mnorm(fem, u - reference) / mnorm(fem, reference)
        error_exact = exact === nothing ? nothing : l2_error(fem, u, exact)
        push!(temporal, (; problem, T, steps = n, error = err, error_exact))
        @printf("%-18s steps %4d  difference %10.3e  order %5.2f", problem, n, err, log2(previous / err))
        exact === nothing ? println() : @printf("  against exact %10.3e\n", error_exact)
        previous = err
    end
end

# Independent checks
checks = Dict{String, Float64}()
# spatially constant data: Allen–Cahn reduces to u' = u - u³
u = solve_allen_cahn(fem, x -> 0.5; ε = 0.1, T = 1.0, dt = 1e-3).u
checks["allen_cahn_constant_maxerror"] = maximum(abs, u .- 0.5ℯ / sqrt(1 + 0.25 * (ℯ^2 - 1)))
r = solve_wave(fem, harmonic; T = 1.0, dt = 0.01)
energy(u, v) = (dot(v, fem.M * v) + dot(u, fem.K * u)) / 2
checks["wave_newmark_energy_drift"] = abs(energy(r.u, r.v) / energy(nodal(fem, harmonic), zeros(r.ndofs)) - 1)
points = [Tuple(normalize([sin(12.9898i), sin(78.233i), sin(37.719i)])) for i in 1:2000]
for p in 1:2, nsub in (3, 4, 5)
    f = assemble_surface(icosphere(nsub); order = p)
    checks["sampler_P$(p)_nsub$(nsub)_maxerror"] = maximum(abs, sampler(f, points) * nodal(f, harmonic) - harmonic.(points))
end
println("\nChecks")
foreach(k -> @printf("%-36s %10.3e\n", k, checks[k]), sort!(collect(keys(checks))))

mkpath(joinpath(@__DIR__, "..", "results"))
open(joinpath(@__DIR__, "..", "results", "ferrite_validation.json"), "w") do io
    JSON3.pretty(io, (; ferrite = string(pkgversion(Ferrite)), julia = string(VERSION),
        julia_threads = Threads.nthreads(), blas_threads = BLAS.get_num_threads(),
        note = "Timings are single shots on a shared, loaded machine; the FEM solves are effectively single-threaded. " *
               "P2 heat CN (400 steps) and P2 wave Newmark (1000 steps) reach their time-step error floor " *
               "(about 1e-7 and 1e-6) on the finest meshes, so their last observed spatial orders drop.",
        spatial = rows, temporal, checks))
end
