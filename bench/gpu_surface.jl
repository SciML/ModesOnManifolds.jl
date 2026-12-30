# Surface solves on the GPU: Gray-Scott time per step on the blob against 8 CPU
# threads, and a check of which surface features run on CuArray at all.
# Check `nvidia-smi` first and choose a free GPU with CUDA_VISIBLE_DEVICES.
#   julia --project=bench -t 8 bench/gpu_surface.jl
# Writes bench/results/gpu_surface.json.

using LinearAlgebra, Printf, JSON3, CUDA
import ModesOnManifolds as HL
using FFTW  # CPU transforms; not a dependency of ModesOnManifolds
include(joinpath(@__DIR__, "meshes.jl"))
CUDA.allowscalar(false)
BLAS.set_num_threads(1)

println(CUDA.name(CUDA.device()), ", free ", round(CUDA.free_memory() / 2^30; digits = 1), " GiB, host threads ", Threads.nthreads())
CUDA.free_memory() > 70 * 2^30 || error("the selected GPU is not an idle 80 GB card")

radial = bumpy_blob(0).radial
gray!(dU, (u, v), ctx, q, t) = begin
    dU[1] .= eltype(u)(0.035) .* (1 .- u) .- u .* v .^ 2
    dU[2] .= u .* v .^ 2 .- eltype(u)(0.095) .* v
end

surface(L, A, T; kw...) = (p = HL.plan(HL.SphereDomain(L; oversample = 2), A, T; kw...);
    HL.ParametricSurface(p, HL.radial_embedding(p, radial)...))

function gray_scott(S)
    X, Y, Z = S.positions
    T = eltype(X)
    patch = @. exp(-20 * ((X - T(0.9))^2 + Y^2 + (Z - T(0.3))^2))
    prob = HL.surface_problem(S, 2; diffusion = (T(4e-4), T(2e-4)), reaction! = gray!)
    u = HL.to_coefficients(S.plan, (1 .- T(0.5) .* patch, T(0.5) .* patch))
    return HL.ETDStepper(prob, one(T)), u
end

function run!(stepper, u, n)
    for k in 0:(n - 1)
        HL.step!(stepper, u, k * stepper.h)
    end
    return u
end

records = []
reference = Dict{Int, Matrix{ComplexF64}}()

for L in (128, 256), (name, A, T) in (("cpu-8", Array, Float64), ("cpu-8", Array, Float32), ("gpu", CuArray, Float64), ("gpu", CuArray, Float32))
    construction = @elapsed S = surface(L, A, T)
    stepper, u = gray_scott(S)
    run!(stepper, u, 2) # compile
    n = 20
    seconds = minimum(1:3) do _
        @elapsed CUDA.@sync run!(stepper, u, n)
    end / n
    # agreement: the same ten steps from the same start
    stepper, u = gray_scott(S)
    a = ComplexF64.(Array(run!(stepper, u, 10))[:, :, 2])
    name == "cpu-8" && T == Float64 && (reference[L] = a)
    difference = norm(a - reference[L]) / norm(reference[L])
    push!(records, (; L, device = name, eltype = string(T), seconds_per_step = seconds, construction_seconds = construction,
        difference_from_cpu_float64 = difference, machine = gethostname(), load = Sys.loadavg()[1], threads = Threads.nthreads()))
    @printf("L=%-4d %-6s %-8s %8.2f ms/step  construction %6.2f s  difference %.1e  load %.1f\n",
        L, name, T, 1e3seconds, construction, difference, Sys.loadavg()[1])
    flush(stdout)
end

# What else runs on CuArray.
features = []
function check(name, f)
    outcome = try
        value = f()
        "ok" * (value === nothing ? "" : " ($value)")
    catch err
        "FAILED: " * first(sprint(showerror, err), 200)
    end
    push!(features, (; name, outcome))
    println(rpad(name, 30), outcome)
    flush(stdout)
end

S = surface(64, CuArray, Float64)
X, Y, Z = S.positions
f = sin.(3 .* X) .+ Y .* Z
a = HL.analyze(S.plan, f)
check("surface_laplacian", () -> (HL.surface_laplacian(S, a); nothing))
check("surface_gradient/divergence", () -> (HL.surface_divergence(S, HL.surface_gradient(S, a)); nothing))
check("surface_poisson", () -> "$(HL.surface_poisson(S, f .- HL.surface_mean(S, f)).iterations) CG iterations")
check("surface_imex", () -> "$(HL.surface_imex(S, (f,), (0.0, 0.1); dt = 0.05, diffusion = (1.0,)).iterations) CG iterations")
check("surface_second_order", () -> "$(HL.surface_second_order(S, f, zero(f), (0.0, 0.1); dt = 0.05, diffusion = 1.0).iterations) CG iterations")
check("mobius_embedding", () -> (HL.mobius_embedding(S.plan; strength = 0.3); nothing))
check("kernels = :generic", () -> (surface(64, CuArray, Float64; kernels = :generic); nothing))
check("evaluate at points", () -> (HL.evaluate(S.plan, a, CuArray([0.3, 0.4]), CuArray([0.1, 0.2])); nothing))
mesh = bumpy_blob(3)
check("sphere_map on a CuArray plan", () -> (HL.sphere_map(S.plan, mesh.vertices, mesh.triangles; bandlimit = 16); nothing))

open(joinpath(@__DIR__, "results", "gpu_surface.json"), "w") do io
    JSON3.pretty(io, (; records, features, device = CUDA.name(CUDA.device())))
end
