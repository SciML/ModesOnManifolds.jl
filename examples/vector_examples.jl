# Vector problems on the flat torus.
#   julia --project=lib/ModesOnManifoldsCore/test -t 4 examples/vector_examples.jl                    short examples
#   julia --project=lib/ModesOnManifoldsCore/test -t 4 examples/vector_examples.jl tgv 64 0.025       3D Taylor-Green, grid size, time step
#   julia --project=bench examples/vector_examples.jl tgv 256 0.005 gpu      the same on CuArray
# The Taylor-Green run writes bench/results/taylor_green_<n>.json.
using ModesOnManifoldsCore, Printf

# Time, volume-averaged energy and dissipation rate -dE/dt of the 512³ dealiased
# pseudo-spectral reference solution of the International Workshops on High-Order CFD
# Methods, case C3.5, Re = 1600 (`spectral_Re1600_512.gdiag`, every 50th row). The case
# follows van Rees, Leonard, Pullin & Koumoutsakos, J. Comput. Phys. 230 (2011) 2794.
const TGV_REFERENCE = [
    0.0 0.125 0.00046874284
    0.5 0.124763794961 0.00048024611
    1.0 0.124515267367 0.000518820935
    1.5 0.124239364141 0.00059118405
    2.0 0.12391676584 0.00070756353
    2.5 0.123522320851 0.0008808951
    3.0 0.123023878593 0.001126516665
    3.5 0.122378829633 0.00147698172
    4.0 0.121508194351 0.002066236485
    4.5 0.120240669174 0.00306119969
    5.0 0.118435751357 0.004127097335
    5.5 0.116171478798 0.00487154051
    6.0 0.11358111274 0.005530986305
    6.5 0.110562813719 0.00662506948
    7.0 0.107024732124 0.00736477023
    7.5 0.103042894058 0.00872999235
    8.0 0.0982898834307 0.010372895103
    8.5 0.0927022036619 0.01192070771
    9.0 0.086403858222 0.012854539499
    9.5 0.0802313340297 0.0117293374665
    10.0 0.0744791681585 0.011272054483
    10.5 0.0689142664922 0.0108926845245
    11.0 0.0636647088821 0.010097898541
    11.5 0.0588385261774 0.0092078474785
    12.0 0.0544416581953 0.0083608857475
]
const TGV_PEAK = (time = 8.97, dissipation = 0.012857528187)

function taylor_green(n, dt, ArrayType; tend = 12.0, options...)
    every, steps = round(Int, 0.05 / dt), round(Int, tend / dt)
    every * dt ≈ 0.05 || throw(ArgumentError("the time step must divide the sampling interval 0.05"))
    ν = 1 / 1600
    p = plan(TorusDomain((2π, 2π, 2π), (n, n, n); oversample = 3 // 2), ArrayType; options...)
    x, y, z = nodes(p)
    prob = navier_stokes_problem(p; viscosity = ν)
    u = to_coefficients(p, (sin.(x) .* cos.(y) .* cos.(z), .-cos.(x) .* sin.(y) .* cos.(z), zero(x)))
    stepper = ETDStepper(prob, dt)
    mean_square(v) = sum(c -> integrate(p, abs2.(synthesize(p, c))), v) / (2π)^3
    parts() = ntuple(i -> u[:, :, :, i], 3)
    history = NTuple{3,Float64}[]
    divergence = 0.0
    step!(stepper, copy(u), 0.0)    # compile
    seconds = @elapsed for k in 0:steps
        if k % every == 0
            v = parts()
            push!(history, (k * dt, mean_square(v) / 2, ν * mean_square(spectral_curl(p, v))))
            isfinite(history[end][2]) || error("the run blew up at t = $(k * dt)")
            divergence = max(divergence, maximum(abs, spectral_divergence(p, v)))
        end
        k < steps && step!(stepper, u, k * dt)
    end

    @printf("3D Taylor-Green, Re = 1600, grid %d³ (wavenumbers below %d kept), dt = %g, %s\n", n, cld(n, 3), dt, ArrayType)
    @printf("%5s %12s %10s %12s %10s\n", "t", "energy", "rel. diff", "dissipation", "rel. diff")
    worst = 0.0
    for (t, E, ε) in eachrow(TGV_REFERENCE)
        (_, e, d) = history[round(Int, t / 0.05)+1]
        worst = max(worst, abs(d - ε) / TGV_PEAK.dissipation)
        @printf("%5.1f %12.8f %10.1e %12.8f %10.1e\n", t, e, e / E - 1, d, d / ε - 1)
    end
    peak = argmax(last.(history))
    @printf("peak dissipation %.6f at t = %.2f, reference %.6f at t = %.2f\n", history[peak][3], history[peak][1], TGV_PEAK.dissipation, TGV_PEAK.time)
    @printf("largest dissipation difference %.2f %% of the peak; largest |div u| coefficient %.1e\n", 100worst, divergence)
    @printf("%d steps in %.1f s, %.1f ms per step with diagnostics\n", steps, seconds, 1e3seconds / steps)
    mkpath("bench/results")
    open("bench/results/taylor_green_$n.json", "w") do io
        rows = join(("[$t, $e, $d]" for (t, e, d) in history), ", ")
        print(io, """{"n": $n, "dt": $dt, "backend": "$ArrayType", "seconds": $seconds, "columns": ["t", "energy", "dissipation"], "history": [$rows]}\n""")
    end
end

function short_examples()
    # Decaying 2D turbulence in vorticity form: energy is nearly kept, enstrophy is not.
    p = plan(TorusDomain((2π, 2π), (128, 128); oversample = 3 // 2))
    ω0 = synthesize(p, exp.(laplacian_eigenvalues(p) ./ 40) .* analyze(p, 20 .* randn(128, 128)))
    ω0 .-= integrate(p, ω0) / (2π)^2
    ω = solve(vorticity_problem(p; viscosity = 1e-3), (ω0,), (0.0, 10.0); dt = 0.01).u[end][1]
    energy(ω) = sum(a -> integrate(p, abs2.(synthesize(p, a))), vorticity_velocity(p, analyze(p, ω))) / 2
    @printf("2D turbulence:   energy %.4f -> %.4f, enstrophy %.3f -> %.3f\n", energy(ω0), energy(ω),
        integrate(p, abs2.(ω0)) / 2, integrate(p, abs2.(ω)) / 2)

    # A light pulse crosses a vacuum box in one exact step of any length.
    x, y = nodes(p)
    pulse(s) = exp.(4 .* (cos.(x .- s) .- 1)) .* cos.(8 .* (x .- s))
    zero_field = zero(x)
    U = solve(maxwell_problem(p), (zero_field, zero_field, pulse(0), zero_field, .-pulse(0), zero_field), (0.0, 25.0); dt = 25.0).u[end]
    @printf("light pulse:     error after one step of 25: %.1e\n", maximum(abs, U[3] .- pulse(25.0)))

    # The same pulse through a slab of higher permittivity.
    ε = 1 .+ 0.8 .* exp.(-4 .* (cos.(x .- π) .+ 1))
    fields = (zero_field, zero_field, pulse(0), zero_field, .-pulse(0), zero_field)
    V = solve(maxwell_problem(p; permittivity = ε), fields, (0.0, 5.0); dt = 0.01).u[end]
    @printf("dielectric slab: relative energy change %.1e\n", maxwell_energy(p, V; permittivity = ε) / maxwell_energy(p, fields; permittivity = ε) - 1)
end

if get(ARGS, 1, "") == "tgv"
    n, dt = parse(Int, ARGS[2]), parse(Float64, ARGS[3])
    if get(ARGS, 4, "") == "gpu"
        @eval using CUDA
        Base.invokelatest() do
            CUDA.allowscalar(false)
            println(CUDA.name(CUDA.device()))
            taylor_green(n, dt, CuArray)
        end
    else
        taylor_green(n, dt, Array; threads = Threads.nthreads())
    end
else
    short_examples()
end
