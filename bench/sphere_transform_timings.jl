# julia --project=bench -t 8 bench/sphere_transform_timings.jl
using ModesOnManifoldsCore, BenchmarkTools, JSON3, Random, LinearAlgebra, FastTransforms, FFTW, CUDA

const OUTPUT = joinpath(@__DIR__, "results", "sphere_transform_timings.json")

BenchmarkTools.DEFAULT_PARAMETERS.seconds = 2.0

function random_coefficients(L, T)
    a = randn(Xoshiro(1), Complex{T}, L + 1, L + 1) .* [l >= m for l in 0:L, m in 0:L]
    a[:, 1] .= real.(a[:, 1])
    return a
end

where_run(device) = (; machine = gethostname(), device, loadavg = round.(Sys.loadavg(); digits = 1))
cpu_name() = Sys.cpu_info()[1].model

table_MB(L, T, oversample) = length(plan(SphereDomain(L; oversample), Array, T).table) * sizeof(T) / 1.0e6

measure(trial) = (;
    milliseconds = minimum(trial).time / 1.0e6, allocations = minimum(trial).allocs,
    bytes = minimum(trial).memory,
)

function time_ours(L, T, oversample; threaded, kernels = :auto)
    d = SphereDomain(L; oversample)
    p = plan(d, Array, T; threaded, kernels)
    a = random_coefficients(L, T)
    u = synthesize(p, a)
    b = similar(a)
    err = maximum(abs, analyze!(b, p, u) - a)
    return (;
        solver = "ModesOnManifoldsCore", L, T = string(T), oversample, nlat = d.nlat, nlon = d.nlon,
        kernels = string(kernels), tasks = threaded ? Threads.nthreads() : 1,
        analyze = measure(@benchmark analyze!($b, $p, $u)),
        synthesize = measure(@benchmark synthesize!($u, $p, $a)),
        roundtrip_error = err, where_run(cpu_name())...,
    )
end

# FastTransforms: equiangular (L+1) x (2L+1) grid, no dealiasing, Float64 only
# here. A transform is the sphere-to-Fourier conversion plus the 2D Fourier step,
# done in place on a copy of the input.
fasttransforms_plans(F) = (plan_sph2fourier(F), plan_sph_synthesis(F), plan_sph_analysis(F))
ft_synthesize!(X, F, P, PS) = lmul!(PS, lmul!(P, copyto!(X, F)))
ft_analyze!(X, U, P, PA) = ldiv!(P, lmul!(PA, copyto!(X, U)))

function time_fasttransforms(L, tasks)
    FastTransforms.ft_set_num_threads(tasks)
    F = sphrandn(Float64, L + 1, 2L + 1)
    P, PS, PA = fasttransforms_plans(F)
    X = similar(F)
    U = copy(ft_synthesize!(X, F, P, PS))
    err = maximum(abs, ft_analyze!(X, U, P, PA) - F)
    return (;
        solver = "FastTransforms", L, T = "Float64", oversample = 1.0, nlat = L + 1, nlon = 2L + 1,
        kernels = "libfasttransforms", tasks,
        analyze = measure(@benchmark ft_analyze!($X, $U, $P, $PA)),
        synthesize = measure(@benchmark ft_synthesize!($X, $F, $P, $PS)),
        roundtrip_error = err, where_run(cpu_name())...,
    )
end

# Same field through both libraries. FastTransforms stores real orthonormal
# harmonics without the Condon-Shortley phase: column 1 is m = 0, columns 2m and
# 2m+1 are sin(mφ) and cos(mφ), rows are degrees l = m, m+1, ...
function cross_check(L)
    a = random_coefficients(L, Float64)
    F = sphzeros(Float64, L + 1, 2L + 1)
    F[:, 1] .= real.(a[:, 1])
    for m in 1:L
        F[1:(L - m + 1), 2m + 1] .= sqrt(2) * (-1)^m .* real.(a[(m + 1):end, m + 1])
        F[1:(L - m + 1), 2m] .= -sqrt(2) * (-1)^m .* imag.(a[(m + 1):end, m + 1])
    end
    P, PS, _ = fasttransforms_plans(F)
    theirs = ft_synthesize!(similar(F), F, P, PS)
    θ = [π * (n + 0.5) / (L + 1) for n in 0:L, k in 0:2L]
    φ = [2π * k / (2L + 1) for n in 0:L, k in 0:2L]
    ours = evaluate(plan(SphereDomain(L)), a, θ, φ)
    return maximum(abs, ours - theirs) / maximum(abs, theirs)
end

function time_cuda(L, T, oversample, kernels)
    d = SphereDomain(L; oversample)
    p = plan(d, CuArray, T; kernels)
    a = CuArray(random_coefficients(L, T))
    u = synthesize(p, a)
    b = similar(a)
    err = maximum(abs, analyze!(b, p, u) - a)
    return (;
        solver = "ModesOnManifoldsCore", L, T = string(T), oversample, nlat = d.nlat, nlon = d.nlon,
        kernels = "cuda-" * string(kernels), tasks = 1,
        analyze = measure(@benchmark CUDA.@sync analyze!($b, $p, $u)),
        synthesize = measure(@benchmark CUDA.@sync synthesize!($u, $p, $a)),
        roundtrip_error = err, where_run(CUDA.name(CUDA.device()))...,
    )
end

function report(r)
    println(
        rpad(r.solver, 15), " L=", lpad(r.L, 4), " ", r.T, " grid=", r.nlat, "x", r.nlon,
        " kernels=", r.kernels, " tasks=", r.tasks,
        " analyze=", round(r.analyze.milliseconds; sigdigits = 3), " ms (", r.analyze.allocations, " allocs)",
        " synthesize=", round(r.synthesize.milliseconds; sigdigits = 3), " ms (", r.synthesize.allocations, " allocs)",
        " err=", round(r.roundtrip_error; sigdigits = 2),
    )
    flush(stdout)
    return r
end

function main()
    # FFTW.jl's threading spawns a task per execution, also inside libfasttransforms.
    FFTW.set_num_threads(1)
    load_before = Sys.loadavg()
    checks = map((16, 64, 256)) do L
        relative_error = cross_check(L)
        println("cross-check with FastTransforms, L=", L, ": relative max difference ", relative_error)
        (; L, relative_error)
    end
    results = Any[]
    for L in (64, 128, 256, 512)
        for T in (Float64, Float32), oversample in (1.5, 1.0), threaded in (false, true)
            push!(results, report(time_ours(L, T, oversample; threaded)))
        end
        push!(results, report(time_ours(L, Float64, 1.5; threaded = false, kernels = :generic)))
        # The GPU kernel on the CPU backend (it uses every Julia thread), against the loops above.
        for T in (Float64, Float32)
            push!(results, report(time_ours(L, T, 1.0; threaded = true, kernels = :kernel)))
        end
        for tasks in unique((1, Threads.nthreads()))
            push!(results, report(time_fasttransforms(L, tasks)))
        end
    end
    gpu = nothing
    if CUDA.functional()
        CUDA.allowscalar(false)
        gpu = CUDA.name(CUDA.device())
        println("CUDA device: ", gpu)
        for L in (64, 128, 256, 512, 1024), T in (Float64, Float32), kernels in (:generic, :kernel)
            push!(results, report(time_cuda(L, T, 1.0, kernels)))
        end
    end
    tables = [(; L, T = string(T), MB = table_MB(L, T, 1.0)) for L in (64, 128, 256, 512, 1024) for T in (Float64, Float32)]
    foreach(t -> println("table L=", t.L, " ", t.T, " ", round(t.MB; sigdigits = 3), " MB"), tables)
    mkpath(dirname(OUTPUT))
    open(OUTPUT, "w") do io
        JSON3.pretty(io, (; julia = string(VERSION), threads = Threads.nthreads(), cpu = Sys.cpu_info()[1].model, host = gethostname(), gpu, table_megabytes_oversample_1 = tables,
            load_before, load_after = Sys.loadavg(), cross_check = checks, results))
    end
    println("wrote ", OUTPUT)
end

main()
