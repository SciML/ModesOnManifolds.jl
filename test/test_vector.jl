using Test, ModesOnManifolds, JLArrays, FFTW, LinearAlgebra
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

module VectorTests

using Test, ModesOnManifolds, JLArrays, LinearAlgebra, Printf, Random

maxmod(x) = maximum(abs, x)
maxmod(x::Tuple) = maximum(maxmod, x)
maxdiff(x, y) = maximum(abs, x .- y)
maxdiff(x::Tuple, y::Tuple) = maximum(map(maxdiff, x, y))
orders(e) = log2.(e[1:end-1] ./ e[2:end])
final(prob, U0, T; kw...) = solve(prob, U0, (0.0, T); kw...).u[end]

function convergence(title, dts, errors)
    @printf("%s\n    %10s %12s %7s\n", title, "dt", "max error", "order")
    for (i, (dt, e)) in enumerate(zip(dts, errors))
        i == 1 ? @printf("    %10.5f %12.3e\n", dt, e) : @printf("    %10.5f %12.3e %7.2f\n", dt, e, orders(errors)[i-1])
    end
    return orders(errors)
end

torus(d, n; L = 2π, ArrayType = Array, T = Float64, oversample = 3 // 2) =
    plan(TorusDomain(ntuple(_ -> L, d), ntuple(_ -> n, d); oversample), ArrayType, T)
random_field(p, n; seed = 1) = (rng = MersenneTwister(seed); proto = laplacian_eigenvalues(p);
    ntuple(_ -> copyto!(similar(proto, gridsize(p)), randn(rng, eltype(proto), gridsize(p))), n))
smooth(p, v; k = 3) = map(a -> exp.(laplacian_eigenvalues(p) ./ k^2) .* a, v)

# Coefficients of the nonlinear term alone, as a tuple of fields.
function nonlinear_part(prob, A::Tuple)
    p = prob.plan
    u = ModesOnManifolds.new_state(p, length(A))
    foreach((i, a) -> selectdim(u, ndims(u), i) .= a, eachindex(A), A)
    out = ModesOnManifolds.nonlinear_term!(zero(u), ETDStepper(prob, 0.1; alg = SpectralETD1()), u, 0.0)
    return ntuple(i -> collect_field(out, i), length(A))
end
collect_field(u, i) = copy(selectdim(u, ndims(u), i))
inner(p, a::Tuple, b::Tuple) = integrate(p, reduce((x, y) -> x .+ y, map((x, y) -> synthesize(p, x) .* synthesize(p, y), a, b)))

const TORI = [
    ("1D", TorusDomain((3.0,), (24,)), 3),
    ("2D box", TorusDomain((2π, 1.5), (24, 18)), 2),
    ("2D hexagonal", TorusDomain([1.0 0.5; 0.0 sqrt(3) / 2], (20, 20)), 2),
    ("2D box, 3 components", TorusDomain((2π, 1.5), (24, 18)), 3),
    ("3D skewed", TorusDomain([1.0 0.2 0.1; 0.0 1.3 0.3; 0.0 0.0 0.9], (12, 10, 15)), 3),
]

@testset "torus vector calculus $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    @testset "$name" for (name, domain, n) in TORI
        p = plan(domain, ArrayType)
        d = length(domain.n)
        v = analyze_vector(p, random_field(p, n))   # Nyquist modes included
        s = analyze(p, random_field(p, 1; seed = 2)[1])
        k = maximum(sqrt, abs.(Array(laplacian_eigenvalues(p))))
        tol = 1e-12 * k^2 * maxmod(v)

        @test maxdiff(synthesize_vector(p, v), random_field(p, n)) < 1e-12
        @test maxmod(spectral_divergence(p, leray_projection(p, v))) < tol
        @test maxdiff(leray_projection(p, leray_projection(p, v)), leray_projection(p, v)) < tol
        grad = (spectral_gradient(p, s)..., ntuple(_ -> zero(s), n - d)...)
        @test maxmod(spectral_curl(p, grad)) < tol
        n == 3 && @test maxmod(spectral_divergence(p, spectral_curl(p, v))) < k * tol
        d == n == 2 && @test maxmod(spectral_divergence(p, skew_gradient(p, s))) < tol

        # Same operators as the grid-based primitives of interface.jl.
        @test maxdiff(synthesize_vector(p, spectral_gradient(p, s)), gradient(p, s)) < k * 1e-12
        n == d && @test maxdiff(divergence(p, synthesize_vector(p, v)), spectral_divergence(p, v)) < tol

        h = helmholtz_decomposition(p, v)
        solenoidal = n == 2 ? skew_gradient(p, h.stream) : spectral_curl(p, h.stream)
        potential = (spectral_gradient(p, h.potential)..., ntuple(_ -> zero(s), n - d)...)
        @test maxdiff(map((a, b, c) -> a .+ b .+ c, potential, solenoidal, h.harmonic), v) < tol
        @test maxdiff(leray_projection(p, v), map(+, solenoidal, h.harmonic)) < tol
        @test maxdiff(h.solenoidal, solenoidal) < tol

        # Identities that need the Nyquist index empty.
        q = plan(TorusDomain(domain.lattice, domain.n; oversample = 1.1), ArrayType)
        w = analyze_vector(q, random_field(q, n))
        curlcurl = n == 2 ? map(-, skew_gradient(q, spectral_curl(q, w))) : spectral_curl(q, spectral_curl(q, w))
        graddiv = (spectral_gradient(q, spectral_divergence(q, w))..., ntuple(_ -> zero(s), n - d)...)
        @test maxdiff(vector_laplacian(q, w), map(-, graddiv, curlcurl)) < tol
        n == d && @test maxdiff(inverse_laplacian(q, spectral_divergence(q, spectral_gradient(q, w[1]))), w[1] .- helmholtz_decomposition(q, w).harmonic[1]) < tol
    end

    @testset "$(d)D, grid $n" for (d, n) in ((4, (8, 7, 6, 8)), (4, (7, 5, 9, 7)), (5, (6, 5, 6, 5, 6)), (5, (5, 5, 7, 5, 5)))
        p = plan(TorusDomain(ntuple(i -> 2π + i / 5, d), n), ArrayType)
        v = analyze_vector(p, random_field(p, d))
        h = helmholtz_decomposition(p, v)
        tol = 1e-12 * maximum(abs, laplacian_eigenvalues(p)) * maxmod(v)
        @test h.stream === nothing
        @test maxdiff(map((a, b, c) -> a .+ b .+ c, spectral_gradient(p, h.potential), h.solenoidal, h.harmonic), v) < tol
        @test maxmod(spectral_divergence(p, h.solenoidal)) < tol
        @test maxdiff(leray_projection(p, v), map(+, h.solenoidal, h.harmonic)) < tol
        @test maxmod(leray_projection(p, spectral_gradient(p, h.potential))) < tol
        # The harmonic part is the mean and, on even grids only, the pure Nyquist modes.
        mean(c) = integrate(p, synthesize(p, c)) / prod(ntuple(i -> 2π + i / 5, d))
        for (a, b) in zip(v, h.harmonic)
            @test mean(b) ≈ mean(a) atol = 1e-13
            @test all(isodd, n) == (maxmod(synthesize(p, b) .- mean(a)) < 1e-12)
        end
        @test_throws ArgumentError spectral_curl(p, v)
        @test_throws ArgumentError spectral_curl(p, v[1:3])
        @test_throws ArgumentError flow_pressure(p, v)
        @test_throws ArgumentError vorticity_problem(p; viscosity = 1)
        @test_throws ArgumentError navier_stokes_problem(p; viscosity = 1)
        @test_throws ArgumentError maxwell_problem(p)
    end

    @testset "exact plane wave" begin
        p = plan(TorusDomain((2π, 4π, 3.0), (16, 16, 16)), ArrayType)
        x, y, z = nodes(p)
        k = (2, -1.5, 2π)
        phase = k[1] .* x .+ k[2] .* y .+ k[3] .* z
        c = (0.3, -1.1, 0.7)
        v = analyze_vector(p, map(ci -> ci .* cos.(phase), c))
        curl = synthesize_vector(p, spectral_curl(p, v))
        @test maxdiff(curl, map(a -> -a .* sin.(phase), Tuple(cross(collect(k), collect(c))))) < 1e-12
        @test maxdiff(synthesize(p, spectral_divergence(p, v)), -sum(k .* c) .* sin.(phase)) < 1e-12
        @test maxdiff(synthesize_vector(p, vector_laplacian(p, v)), map(ci -> -sum(abs2, k) * ci .* cos.(phase), c)) < 1e-11
    end
end

taylor_green(x, y, t, ν; U = (0, 0), a = 1) = (
    U[1] .+ a .* exp(-2ν * t) .* cos.(x .- U[1] * t) .* sin.(y .- U[2] * t),
    U[2] .- a .* exp(-2ν * t) .* sin.(x .- U[1] * t) .* cos.(y .- U[2] * t))

@testset "Navier-Stokes, exact solutions $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = torus(2, 24; ArrayType)
    x, y = nodes(p)
    ν, U = 0.05, (1.0, -0.6)
    prob = navier_stokes_problem(p; viscosity = ν)

    # The nonlinear term of the vortex at rest is a gradient, so any step is exact.
    rest = final(prob, taylor_green(x, y, 0.0, ν), 4.0; dt = 2.0)
    @printf("2D Taylor-Green at rest, two steps of 2.0: max error %.2e\n", maxdiff(rest, taylor_green(x, y, 4.0, ν)))
    @test maxdiff(rest, taylor_green(x, y, 4.0, ν)) < 1e-13
    pressure = flow_pressure(p, analyze_vector(p, taylor_green(x, y, 0.0, ν)))
    @test maxdiff(pressure, .-(cos.(2 .* x) .+ cos.(2 .* y)) ./ 4) < 1e-13

    # A mean flow makes it a travelling vortex and exercises the nonlinear term.
    dts = (0.2, 0.1, 0.05, 0.025)
    errors = [maxdiff(final(prob, taylor_green(x, y, 0.0, ν; U), 2.0; dt), taylor_green(x, y, 2.0, ν; U)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.3, convergence("2D Taylor-Green in a mean flow, velocity form, $(nameof(ArrayType))", dts, errors))
    @test errors[end] < 1e-6

    vorticity(t) = -2 * exp(-2ν * t) .* cos.(x .- U[1] * t) .* cos.(y .- U[2] * t)
    # The mean flow is in the exact linear part of the vorticity form.
    swept = vorticity_problem(p; viscosity = ν, mean_flow = U)
    @test maxdiff(final(swept, (vorticity(0.0),), 2.0; dt = 1.0)[1], vorticity(2.0)) < 1e-13

    # Rossby wave: ω = -β k_x / k² for a single mode, which is an exact nonlinear solution.
    β = 3.0
    rossby(t) = cos.(2 .* x .+ 3 .* y .+ β * 2 / 13 * t)
    @test maxdiff(final(vorticity_problem(p; viscosity = 0, beta = β), (rossby(0.0),), 5.0; dt = 2.5)[1], rossby(5.0)) < 1e-12

    # ABC flow: curl u = u, so it decays as exp(-νt); swept by a mean flow as above.
    p = torus(3, 16; ArrayType)
    x, y, z = nodes(p)
    V = (1.0, -0.6, 0.4)
    abc(t) = (e = exp(-ν * t); (X, Y, Z) = (x .- V[1] * t, y .- V[2] * t, z .- V[3] * t);
        (V[1] .+ e .* (sin.(Z) .+ 0.7 .* cos.(Y)), V[2] .+ e .* (0.8 .* sin.(X) .+ cos.(Z)), V[3] .+ e .* (0.7 .* sin.(Y) .+ 0.8 .* cos.(X))))
    dts = (0.2, 0.1, 0.05)
    errors = [maxdiff(final(navier_stokes_problem(p; viscosity = ν), abc(0.0), 1.0; dt), abc(1.0)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.3, convergence("3D ABC flow in a mean flow, $(nameof(ArrayType))", dts, errors))
end

@testset "Navier-Stokes, forcing and three components $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = torus(2, 24; ArrayType)
    x, y = nodes(p)
    ν = 0.05
    # Kolmogorov flow is an equilibrium of the forced equations, which ETDRK4 keeps.
    shear = (sin.(y), zero(y))
    drive_velocity!(f, U, ctx, q, t) = (f[1] .= ν .* sin.(y))
    kolmogorov = final(navier_stokes_problem(p; viscosity = ν, force! = drive_velocity!), shear, 5.0; dt = 0.25)
    @test maxdiff(kolmogorov, shear) < 1e-12
    drive_vorticity!(f, U, ctx, q, t) = (f[1] .= .-ν .* cos.(y))
    @test maxdiff(final(vorticity_problem(p; viscosity = ν, force! = drive_vorticity!), (.-cos.(y),), 5.0; dt = 0.25)[1], .-cos.(y)) < 1e-12
    # From rest the forced shear grows as 1 - exp(-νt); a constant force is integrated exactly.
    started = final(navier_stokes_problem(p; viscosity = ν, force! = drive_velocity!), (zero(y), zero(y)), 5.0; dt = 0.25)
    @test maxdiff(started, map(c -> (1 - exp(-5ν)) .* c, shear)) < 1e-12

    # Out-of-plane velocity equal to the stream function: carried by the flow, decays with it.
    U = (1.0, -0.6)
    exact(t) = (taylor_green(x, y, t, ν; U)..., exp(-2ν * t) .* cos.(x .- U[1] * t) .* cos.(y .- U[2] * t))
    dts = (0.1, 0.05, 0.025)
    errors = [maxdiff(final(navier_stokes_problem(p; viscosity = ν, components = 3), exact(0.0), 1.0; dt), exact(1.0)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.3, convergence("2D flow with three components, $(nameof(ArrayType))", dts, errors))

    # The SciML form evaluates the same coefficient-space term.
    prob = navier_stokes_problem(p; viscosity = ν)
    ode = split_ode_problem(prob, exact(0.0)[1:2], (0.0, 1.0))
    du = zero(ode.u0)
    ode.f.f2(du, ode.u0, nothing, 0.0)
    N = nonlinear_part(prob, analyze_vector(p, exact(0.0)[1:2]))
    @test maxmod(N) > 0.1
    @test maxdiff(du, vcat(vec(N[1]), vec(N[2]))) < 1e-14
end

@testset "Navier-Stokes, conservation $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    @testset "d = $d, $n components" for (d, n, N) in ((2, 2, 32), (2, 3, 32), (3, 3, 24))
        p = torus(d, N; ArrayType)
        v = leray_projection(p, smooth(p, analyze_vector(p, random_field(p, n)); k = 6))
        N = nonlinear_part(navier_stokes_problem(p; viscosity = 0, components = n), v)
        scale = sqrt(inner(p, v, v) * inner(p, N, N))
        @printf("%d-D, %d components: energy transfer %.1e, divergence %.1e (relative)\n", d, n,
            inner(p, v, N) / scale, maxmod(spectral_divergence(p, N)) / maxmod(N))
        @test abs(inner(p, v, N)) < 1e-13 * scale
        @test maxmod(spectral_divergence(p, N)) < 1e-13 * maxmod(N)
        if n == 2
            ω = spectral_curl(p, v)
            M = nonlinear_part(vorticity_problem(p; viscosity = 0), (ω,))[1]
            # The vorticity form has its mean flow V in the linear part, as -V·∇ω.
            V = map(a -> integrate(p, synthesize(p, a)) / (2π)^2, v)
            sweep = spectral_divergence(p, map(Vi -> Vi .* ω, V))
            @test maxdiff(M .- sweep, spectral_curl(p, N)) < 1e-12 * maxmod(M)
            ψ = inverse_laplacian(p, ω)
            size2 = sqrt(inner(p, (M,), (M,)))
            @test abs(inner(p, (ω,), (M,))) < 1e-13 * size2 * sqrt(inner(p, (ω,), (ω,)))
            @test abs(inner(p, (ψ,), (M,))) < 1e-13 * size2 * sqrt(inner(p, (ψ,), (ψ,)))
        else
            # Unforced inviscid flow also conserves helicity.
            ω = spectral_curl(p, v)
            @test abs(inner(p, ω, N)) < 1e-13 * scale * 8
        end
    end
end

# Composite Simpson rule on equispaced samples.
simpson(f, h) = h / 3 * (f[1] + f[end] + 4sum(f[2:2:end-1]) + 2sum(f[3:2:end-2]))

@testset "energy and enstrophy budgets" begin
    # dE/dt = -2ν Z in 2D and 3D; dZ/dt = -2ν P in 2D, P = ½∫|∇ω|².
    ν = 0.01
    energy(p, v) = inner(p, v, v) / 2
    p = torus(2, 64)
    prob = navier_stokes_problem(p; viscosity = ν)
    v0 = leray_projection(p, smooth(p, analyze_vector(p, random_field(p, 2)); k = 3))
    v0 = map(a -> a ./ sqrt(energy(p, v0) / 20), v0)
    println("2D decaying turbulence, budgets over t = 1:")
    residuals = map((0.01, 0.005, 0.0025)) do dt
        states = map(U -> analyze_vector(p, U), solve(prob, synthesize_vector(p, v0), (0.0, 1.0); dt, saveat = dt).u)
        E = [energy(p, v) for v in states]
        Z = [energy(p, (spectral_curl(p, v),)) for v in states]
        P = [energy(p, spectral_gradient(p, spectral_curl(p, v))) for v in states]
        @test maximum(v -> maxmod(spectral_divergence(p, v)), states) < 1e-13 * maxmod(v0) * 20
        e, z = E[end] - E[1] + 2ν * simpson(Z, dt), Z[end] - Z[1] + 2ν * simpson(P, dt)
        @printf("    dt = %.4f  energy loss %.4f, residual %9.2e   enstrophy loss %.4f, residual %9.2e\n", dt, E[1] - E[end], e, Z[1] - Z[end], z)
        (abs(e), abs(z))
    end
    @test residuals[end][1] < 1e-7 && residuals[end][2] < 1e-5
    # The enstrophy residual changes sign near dt = 0.01, so only the last halving is clean.
    @test last(orders(collect(first.(residuals)))) > 3.5 && last(orders(collect(last.(residuals)))) > 3.5
end

# Volume-averaged energy and dissipation rate from the 512³ dealiased pseudo-spectral
# reference solution of the International Workshops on High-Order CFD Methods, case C3.5
# (`spectral_Re1600_512.gdiag`); the case follows van Rees, Leonard, Pullin & Koumoutsakos,
# J. Comput. Phys. 230 (2011) 2794. Peak: 1.285753e-2 at t = 8.97.
const TGV_REFERENCE = [
    1.0 0.124515267367 0.000518820935
    2.0 0.12391676584 0.00070756353
    3.0 0.123023878593 0.001126516665
    4.0 0.121508194351 0.002066236485
]

@testset "3D Taylor-Green, Re = 1600, early times" begin
    # examples/vector_examples.jl continues this through the dissipation peak.
    p = torus(3, 48)
    x, y, z = nodes(p)
    ν = 1 / 1600
    u0 = (sin.(x) .* cos.(y) .* cos.(z), .-cos.(x) .* sin.(y) .* cos.(z), zero(x))
    sol = solve(navier_stokes_problem(p; viscosity = ν), u0, (0.0, 3.0); dt = 0.05, saveat = 1.0)
    println("3D Taylor-Green at Re = 1600 on 48³ (32³ after dealiasing) against the 512³ reference")
    @printf("    %4s %14s %10s %14s %10s\n", "t", "energy", "rel. diff", "dissipation", "rel. diff")
    for (t, U) in zip(sol.t[2:end], sol.u[2:end])
        v = analyze_vector(p, U)
        E, ε = inner(p, v, v) / 2(2π)^3, ν * inner(p, spectral_curl(p, v), spectral_curl(p, v)) / (2π)^3
        _, Eref, εref = TGV_REFERENCE[round(Int, t), :]
        @printf("    %4.1f %14.8f %10.1e %14.8f %10.1e\n", t, E, E / Eref - 1, ε, ε / εref - 1)
        @test abs(E / Eref - 1) < 1e-4
        @test abs(ε / εref - 1) < 1e-2
        @test maxmod(spectral_divergence(p, v)) < 1e-14
    end
end

# Independent closed form for one step of length t of the source-free equations.
function vacuum_exact(p, v, t, ε, μ)
    D, B = v[1:3], v[4:6]
    ω = sqrt.(.-laplacian_eigenvalues(p) ./ (ε * μ))
    c, s = cos.(ω .* t), ifelse.(ω .== 0, t, sin.(ω .* t) ./ ω)
    curlB, curlD = spectral_curl(p, B), spectral_curl(p, D)
    return (map((a, b) -> c .* a .+ s .* b ./ μ, D, curlB)..., map((a, b) -> c .* a .- s .* b ./ ε, B, curlD)...)
end

@testset "Maxwell in vacuum $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    ε, μ = 2.0, 0.7
    println("Maxwell, source free, random divergence-free fields, one step, $(nameof(ArrayType))")
    @printf("    %2s %8s %10s %12s %12s %12s\n", "d", "h", "h c k_max", "max error", "div D, div B", "energy drift")
    for (d, n) in ((1, 32), (2, 24), (3, 12)), h in (0.1, 10.0, 1000.0)
        p = torus(d, n; ArrayType)
        random = analyze_vector(p, random_field(p, 6))
        v = (leray_projection(p, random[1:3])..., leray_projection(p, random[4:6])...)
        U0 = synthesize_vector(p, v)
        U = final(maxwell_problem(p; permittivity = ε, permeability = μ), U0, h; dt = h)
        w = analyze_vector(p, U)
        error = maxdiff(U, synthesize_vector(p, vacuum_exact(p, v, h, ε, μ))) / maxmod(U0)
        div = max(maxmod(spectral_divergence(p, w[1:3])), maxmod(spectral_divergence(p, w[4:6]))) / maxmod(v)
        energy(X) = maxwell_energy(p, X; permittivity = ε, permeability = μ)
        drift = abs(energy(U) / energy(U0) - 1)
        kmax = maximum(sqrt, .-Array(laplacian_eigenvalues(p)) .* (Array(abs.(p.filter .* one.(laplacian_eigenvalues(p)))) .> 0))
        phase = h * kmax / sqrt(ε * μ)
        @printf("    %2d %8.1f %10.1f %12.2e %12.2e %12.2e\n", d, h, phase, error, div, drift)
        @test error < 1e-14 * (50 + 10phase)
        @test div < 1e-13 * kmax
        @test drift < 1e-14 * (50 + 10phase)
    end
end

@testset "Maxwell in vacuum without dealiasing" begin
    # All modes of odd grids are exact. On even grids the Nyquist index is not: a curl
    # vanishes there, so those modes stand still.
    for (n, exact) in ((15, true), (16, false))
        p = torus(2, n; oversample = 1)
        v = (leray_projection(p, analyze_vector(p, random_field(p, 3)))..., leray_projection(p, analyze_vector(p, random_field(p, 3; seed = 2)))...)
        U = final(maxwell_problem(p), synthesize_vector(p, v), 10.0; dt = 10.0)
        difference = map((a, b) -> abs.(a .- b), analyze_vector(p, U), vacuum_exact(p, v, 10.0, 1, 1))
        k = wavenumbers(p; nyquist = true)
        below = (2 .* abs.(k[1]) .< n) .& (2 .* abs.(k[2]) .< n)
        inside, all_modes = maximum(d -> maximum(d .* below), difference), maxmod(difference)
        @printf("Maxwell, 2D, n = %d, all modes kept: coefficient error %.1e below Nyquist, %.1e with it\n", n, inside, all_modes)
        @test inside < 1e-13
        @test (all_modes < 1e-13) == exact
    end
end

@testset "Maxwell with currents $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = torus(3, 12; ArrayType)
    x, y, z = nodes(p)
    profile = cos.(x .+ 2 .* y .- z)
    j, Ω = (1.0, 0.0, 1.0), 1.7      # transverse to k = (1, 2, -1)
    ε, μ = 2.0, 0.7
    ω = sqrt(6 / (ε * μ))
    drive!(J, ctx, q, t) = foreach((Ji, ji) -> Ji .= ji * cos(Ω * t) .* profile, J, j)
    prob = maxwell_problem(p; permittivity = ε, permeability = μ, current! = drive!)
    zeros6 = ntuple(_ -> zero(profile), 6)
    amplitude(t) = (Ω * sin(Ω * t) - ω * sin(ω * t)) / (ω^2 - Ω^2)
    dts = (0.4, 0.2, 0.1, 0.05)
    errors = [maxdiff(final(prob, zeros6, 4.0; dt)[1:3], map(ji -> ji * amplitude(4.0) .* profile, j)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.3, convergence("Maxwell driven by a plane-wave current, $(nameof(ArrayType))", dts, errors))

    # A steady current that is not divergence free builds up charge at the exact rate.
    charging!(J, ctx, q, t) = (J[1] .= sin.(x) .* cos.(y); J[3] .= cos.(z))
    U = final(maxwell_problem(p; current! = charging!), zeros6, 3.0; dt = 1.0)
    charge = synthesize(p, spectral_divergence(p, analyze_vector(p, U[1:3])))
    @test maxdiff(charge, -3 .* (cos.(x) .* cos.(y) .- sin.(z))) < 1e-12
    @test maxmod(spectral_divergence(p, analyze_vector(p, U[4:6]))) < 1e-13
end

@testset "Maxwell, radiation of a localised current" begin
    p = torus(2, 128)
    x, y = nodes(p)
    r = hypot.(x .- π, y .- π)
    σ = 0.2                              # resolved to round-off: exp(-(σ k_max)²/2) = 5e-16
    source = exp.(.-r .^ 2 ./ (2σ^2))
    antenna!(J, ctx, q, t) = (J[3] .= sin(4t)^2 .* source)
    prob = maxwell_problem(p; current! = antenna!)
    dt, T = 0.0125, 1.5
    sol = solve(prob, ntuple(_ -> zero(r), 6), (0.0, T); dt, saveat = dt)
    work = [-integrate(p, U[3] .* sin(4t)^2 .* source) for (t, U) in zip(sol.t, sol.u)]
    radiated, supplied = maxwell_energy(p, sol.u[end]), simpson(work, dt)
    ahead = r .> T + 8σ
    front = maximum(abs.(sol.u[end][3]) .* ahead)
    @printf("Localised 2D current to t = %.1f: field energy %.8f, work done by the source %.8f, field ahead of the light cone %.1e of the peak\n",
        T, radiated, supplied, front / maxmod(sol.u[end][3]))
    @test count(ahead) > 100
    @test front < 1e-12 * maxmod(sol.u[end][3])
    @test abs(radiated - supplied) < 1e-6 * radiated
end

@testset "Maxwell, variable permittivity $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = torus(2, 48; ArrayType)
    x, y = nodes(p)
    ε = 1 .+ 0.4 .* exp.(sin.(x) .* cos.(y))
    phase(t) = x .+ 2 .* y .- t
    # Both polarisations of a chosen travelling field, made exact by its current.
    exact(t) = (c = cos.(phase(t)); (-0.4 .* ε .* c, 0.2 .* ε .* c, ε .* c, 2 .* c, .-c, c))
    function current!(J, ctx, q, t)
        s = sin.(phase(t))
        J[1] .= (0.4 .* ε .- 2) .* s
        J[2] .= (1 .- 0.2 .* ε) .* s
        J[3] .= (5 .- ε) .* s
    end
    prob = maxwell_problem(p; permittivity = ε, current!)
    dts = (0.1, 0.05, 0.025, 0.0125)
    errors = [maxdiff(final(prob, exact(0.0), 1.0; dt), exact(1.0)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.4, convergence("Maxwell, permittivity in $(round.(extrema(ε); digits = 2)), $(nameof(ArrayType))", dts, errors))
end

# Largest amplification factor per step, from the matrix of the one-step map on real
# coordinates (real and imaginary parts of the retained modes).
function spectral_radius(prob, h)
    p = prob.plan
    s = ETDStepper(prob, h)
    u = ModesOnManifolds.new_state(p, 6)
    kept = findall(abs.(p.filter .* one.(laplacian_eigenvalues(p))) .> 0)
    coordinates = [(k, i, unit) for k in kept, i in 1:6, unit in (1.0 + 0im, 1.0im) if !(k == kept[1] && unit == 1im)]
    columns = map(coordinates) do (k, i, unit)
        fill!(u, 0)
        u[k, i] = unit
        step!(s, u, 0.0)
        [real(conj(e) * u[m, l]) for (m, l, e) in coordinates]
    end
    return maximum(abs, eigvals(reduce(hcat, columns)))
end

@testset "Maxwell, stability with variable permittivity" begin
    println("Free fields in a variable permittivity (1D): spectral radius ρ of one step, z = h k_max c₀ max|ε₀/ε - 1|")
    @printf("    %4s %9s %6s %9s %12s %18s\n", "n", "contrast", "z", "h", "ρ - 1", "growth rate")
    for n in (24, 48), a in (0.1, 0.3, 0.6)
        p = torus(1, n)
        inverse_ε = 1 .+ a .* sin.(nodes(p)[1])           # 1/ε₀ = 1
        prob = maxwell_problem(p; permittivity = 1 ./ inverse_ε)
        z0 = (n ÷ 3 - 1) * maximum(abs, inverse_ε .- 1)
        for z in (0.25, 0.5, 1.0, 2.0, 4.0)
            h = z / z0
            ρ = spectral_radius(prob, h)
            @printf("    %4d %9.2f %6.2f %9.4f %12.2e %18.2e\n", n, a, z, h, ρ - 1, log(ρ) / h)
            z <= 0.25 && @test ρ - 1 < 1e-3
        end
    end

    println("2D, random smooth fields, contrast 0.6, to t = 20")
    @printf("    %6s %9s %14s %10s\n", "z", "h", "energy change", "div D, B")
    p = torus(2, 48)
    x, y = nodes(p)
    ε = 1 ./ (1 .+ 0.6 .* sin.(x) .* cos.(y))
    v = smooth(p, analyze_vector(p, random_field(p, 6)))
    U0 = synthesize_vector(p, (leray_projection(p, v[1:3])..., leray_projection(p, v[4:6])...))
    energy(U) = maxwell_energy(p, U; permittivity = ε)
    changes = map((0.25, 0.5, 1.0)) do z
        h = z / (0.6 * 15 * sqrt(2))
        U = final(maxwell_problem(p; permittivity = ε), U0, 20.0; dt = h)
        w = analyze_vector(p, U)
        div = max(maxmod(spectral_divergence(p, w[1:3])), maxmod(spectral_divergence(p, w[4:6]))) / maxmod(w)
        @printf("    %6.2f %9.4f %14.2e %10.1e\n", z, h, energy(U) / energy(U0) - 1, div)
        @test div < 1e-12
        abs(energy(U) / energy(U0) - 1)
    end
    @test changes[1] < 1e-6
end

@testset "Float32 and allocations" begin
    p = torus(3, 16; T = Float32)
    v = leray_projection(p, analyze_vector(p, random_field(p, 3)))
    U = final(navier_stokes_problem(p; viscosity = 0.1f0), synthesize_vector(p, v), 0.1; dt = 0.05)
    @test eltype(U[1]) == Float32 && all(isfinite, U[1])
    U = final(maxwell_problem(p; permittivity = 1 .+ 0.1f0 .* cos.(nodes(p)[1])), (U..., U...), 0.1; dt = 0.05)
    @test eltype(U[1]) == Float32 && all(isfinite, U[1])

    for (d, n) in ((2, 64), (3, 32))
        p = torus(d, n)
        prob = navier_stokes_problem(p; viscosity = 0.1)
        s, u = ETDStepper(prob, 0.01), to_coefficients(p, synthesize_vector(p, leray_projection(p, analyze_vector(p, random_field(p, d)))))
        step!(s, u, 0.0)
        bytes = @allocated step!(s, u, 0.0)
        println("Navier-Stokes step, d = $d, n = $n: $bytes bytes allocated ($(sizeof(u)) in the state)")
        @test bytes < sizeof(u) / 10
    end
end

sphere(L; ArrayType = Array, T = Float64, oversample = 3 // 2) = plan(SphereDomain(L; oversample), ArrayType, T)

# Random coefficients of a real field with degrees 1:lmax.
function random_harmonics(p, lmax; seed = 1)
    rng, L = MersenneTwister(seed), p.domain.L
    a = [1 <= l <= lmax && m <= l ? complex(randn(rng), m == 0 ? 0.0 : randn(rng)) : 0.0im for l in 0:L, m in 0:L]
    λ = laplacian_eigenvalues(p)
    return copyto!(similar(λ, complex(eltype(λ))), a)
end

@testset "sphere vector calculus $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = sphere(21; ArrayType)
    x, y, z = cartesian_nodes(p)
    v = (random_harmonics(p, 21), random_harmonics(p, 21; seed = 2))
    s = random_harmonics(p, 21; seed = 3)
    V = synthesize_vector(p, v)
    roundtrip = maxdiff(analyze_vector(p, V), v)
    @printf("sphere, L = 21, %s: vector transform round trip %.1e\n", nameof(ArrayType), roundtrip)
    @test roundtrip < 1e-12

    # Against the existing scalar gradient and its adjoint.
    @test maxdiff(synthesize_vector(p, spectral_gradient(p, s)), gradient(p, s)) < 1e-11
    @test maxdiff(divergence(p, V), spectral_divergence(p, v)) < 1e-10
    rotated = ((a, b) -> (b, .-a))(V...)                      # -r × v, whose divergence is curl v
    @test maxdiff(divergence(p, rotated), spectral_curl(p, v)) < 1e-10
    grad = gradient(p, s)
    @test maxdiff(synthesize_vector(p, skew_gradient(p, s)), (.-grad[2], grad[1])) < 1e-11

    # Parseval: ∫|v|² = -<Φ, ΔΦ> - <Ψ, ΔΨ>.
    norm2 = -integrate(p, synthesize(p, v[1]) .* synthesize(p, spectral_divergence(p, v)) .+ synthesize(p, v[2]) .* synthesize(p, spectral_curl(p, v)))
    @test integrate(p, abs2.(V[1]) .+ abs2.(V[2])) ≈ norm2 rtol = 1e-12

    @test maxmod(spectral_divergence(p, leray_projection(p, v))) == 0
    h = helmholtz_decomposition(p, v)
    @test maxdiff(map(+, spectral_gradient(p, h.potential), skew_gradient(p, h.stream)), v) == 0
    @test maxdiff(map(+, spectral_gradient(p, h.potential), h.solenoidal), v) == 0
    curlcurl = map(-, skew_gradient(p, spectral_curl(p, v)))
    @test maxdiff(vector_laplacian(p, v), map(-, spectral_gradient(p, spectral_divergence(p, v)), curlcurl)) == 0

    # x∇y has divergence -3xy and curl z on the unit sphere.
    gy = gradient(p, analyze(p, y))
    a = analyze_vector(p, (x .* gy[1], x .* gy[2]))
    @test maxdiff(synthesize(p, spectral_divergence(p, a)), -3 .* x .* y) < 1e-12
    @test maxdiff(synthesize(p, spectral_curl(p, a)), z) < 1e-12
    # A rigid rotation has no viscous force, although its Hodge Laplacian is -2v.
    rigid = skew_gradient(p, analyze(p, .-z))
    @test maxdiff(synthesize_vector(p, rigid), (zero(x), sqrt.(1 .- z .^ 2))) < 1e-13
    @test maxmod(vector_laplacian(p, rigid; curvature = 2)) < 1e-14 * 22 * 21
end

# Σ over degree l times a shift in longitude by `angle`.
shifted(p, a, angle) = a .* cis.(-angle .* imag.(derivative_symbols(p).∂φ))

@testset "barotropic vorticity on the sphere $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = sphere(21; ArrayType)
    z = cartesian_nodes(p)[3]
    Ω, spin, l = 10.0, 0.7, 5
    # Rossby-Haurwitz wave: a rigid rotation plus any harmonics of one degree l turns
    # rigidly with angular velocity c. An exact solution of the nonlinear equation.
    wave = random_harmonics(p, l) .* (laplacian_eigenvalues(p) .== -l * (l + 1))
    c = spin - 2 * (Ω + spin) / (l * (l + 1))
    exact(t) = 2spin .* z .+ synthesize(p, shifted(p, wave, c * t))
    prob = vorticity_problem(p; viscosity = 0, rotation = Ω)
    dts = (0.1, 0.05, 0.025)
    errors = [maxdiff(final(prob, (exact(0.0),), 2.0; dt)[1], exact(2.0)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.4, convergence("Rossby-Haurwitz wave, l = 5, amplitude $(round(maxmod(exact(0.0)); digits = 2)), $(nameof(ArrayType))", dts, errors))

    # Without the rigid part the products vanish and the rotation term alone is exact.
    linear(t) = synthesize(p, shifted(p, wave, -2Ω / (l * (l + 1)) * t))
    @test maxdiff(final(prob, (linear(0.0),), 5.0; dt = 0.05)[1], linear(5.0)) < 1e-9
    @test maxdiff(final(vorticity_problem(p; viscosity = 0.1, rotation = Ω), (2 .* z,), 1.0; dt = 0.5)[1], 2 .* z) < 1e-13

    # A zonal flow of degree 2 held against viscosity, which damps it at the rate 4ν.
    zonal = 3 .* z .^ 2 .- 1
    hold!(f, U, ctx, q, t) = (f[1] .= 0.4 .* zonal)
    @test maxdiff(final(vorticity_problem(p; viscosity = 0.1, rotation = Ω, force! = hold!), (zonal,), 5.0; dt = 0.25)[1], zonal) < 1e-12
end

@testset "barotropic vorticity, conservation" begin
    p = sphere(31)
    ω0 = random_harmonics(p, 10) .* 0.3
    prob = vorticity_problem(p; viscosity = 0, rotation = 5.0)
    M = nonlinear_part(prob, (ω0,))
    ψ0 = inverse_laplacian(p, ω0)
    size1 = sqrt(inner(p, M, M))
    transfers = (inner(p, (ψ0,), M) / size1 / sqrt(inner(p, (ψ0,), (ψ0,))), inner(p, (ω0,), M) / size1 / sqrt(inner(p, (ω0,), (ω0,))))
    @printf("sphere, relative transfer by the nonlinear term: energy %.1e, enstrophy %.1e\n", transfers...)
    @test maxmod(transfers) < 1e-13
    invariants(ω) = (a = analyze(p, ω); (-inner(p, (a,), (inverse_laplacian(p, a),)) / 2, inner(p, (a,), (a,)) / 2))
    U0 = synthesize(p, ω0)
    dts = (0.04, 0.02, 0.01)
    drifts = map(dt -> abs.(invariants(final(prob, (U0,), 2.0; dt)[1]) ./ invariants(U0) .- 1), dts)
    println("sphere, inviscid flow to t = 2: relative drift")
    @printf("    %8s %10s %10s\n", "dt", "energy", "enstrophy")
    foreach((dt, d) -> @printf("    %8.3f %10.2e %10.2e\n", dt, d...), dts, drifts)
    @test all(o -> o > 3.5, orders(collect(first.(drifts)))) && all(o -> o > 3.5, orders(collect(last.(drifts))))
end

# Williamson, Drake, Hack, Jakob & Swarztrauber, J. Comput. Phys. 102 (1992) 211.
# Metres and days: in seconds the entries of the gravity-wave block span 12 decades.
const EARTH = (a = 6.37122e6, Ω = 7.292e-5 * 86400, g = 9.80616 * 86400^2)

# Test case 2: rigid rotation about an axis tilted by α, in geostrophic balance.
function geostrophic_flow(p, α)
    (; a, Ω) = EARTH
    x, _, z = cartesian_nodes(p)
    s = cos(α) .* z .- sin(α) .* x
    u0, Φ0 = 2π / 12, 2.94e4 * 86400^2 / a^2
    φ = Φ0 .- (Ω * u0 + u0^2 / 2) .* s .^ 2
    mean = integrate(p, φ) / 4π
    return (φ .- mean, 2u0 .* s, zero(s)), mean, 2Ω .* s
end

# Test case 6: Rossby-Haurwitz wave with zonal wavenumber 4.
function haurwitz_flow(p)
    (; a, Ω, g) = EARTH
    ω = K = 7.848e-6 * 86400
    R = 4
    z, λ = cartesian_nodes(p)[3], nodes(p)[2]
    C = sqrt.(1 .- z .^ 2)
    A = @. ω / 2 * (2Ω + ω) * C^2 + K^2 / 4 * ((R + 1) * C^(2R + 2) + (2R^2 - R - 2) * C^(2R) - 2R^2 * C^(2R - 2))
    B = @. 2 * (Ω + ω) * K / ((R + 1) * (R + 2)) * C^R * ((R^2 + 2R + 2) - (R + 1)^2 * C^2)
    D = @. K^2 / 4 * C^(2R) * ((R + 1) * C^2 - (R + 2))
    φ = @. g * 8e3 / a^2 + A + B * cos(R * λ) + D * cos(2R * λ)
    vorticity = @. 2ω * z - K * z * C^R * (R^2 + 3R + 2) * cos(R * λ)
    mean = integrate(p, φ) / 4π
    return (φ .- mean, vorticity, zero(φ)), mean, 2Ω .* z .+ zero(φ)
end

@testset "shallow water $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    # Linear gravity waves over a resting fluid are exact at any step.
    p = sphere(10; ArrayType)
    Φ0, amplitude = 4.0, 1e-7
    φ0 = synthesize(p, random_harmonics(p, 10))
    prob = shallow_water_problem(p; mean_geopotential = Φ0, coriolis = 0)
    U = final(prob, (amplitude .* φ0, zero(φ0), zero(φ0)), 3.0; dt = 3.0)
    oscillation = synthesize(p, cos.(3 .* sqrt.(.-Φ0 .* laplacian_eigenvalues(p))) .* analyze(p, φ0))
    error = maxdiff(U[1] ./ amplitude, oscillation) / maxmod(oscillation)
    @printf("shallow water, gravity waves of relative amplitude %.0e, one step of 3: error %.1e, %s\n", amplitude, error, nameof(ArrayType))
    @test error < 1e-5          # the nonlinear terms, of the order of the amplitude

    # Weak vorticity on a fluid at rest decays at the viscous rate ν(l(l+1) - 2).
    ω0 = synthesize(p, random_harmonics(p, 3) .* (laplacian_eigenvalues(p) .== -12))
    U = final(shallow_water_problem(p; mean_geopotential = Φ0, coriolis = 0, viscosity = 0.1), (zero(φ0), amplitude .* ω0, zero(φ0)), 1.0; dt = 0.5)
    @test maxdiff(U[2] ./ amplitude, exp(-1.0) .* ω0) < 1e-5 * maxmod(ω0)
end

@testset "shallow water, Williamson test cases" begin
    (; a, g) = EARTH
    seconds = 1 / 86400
    heights(φ, mean) = (φ .+ mean) .* (a^2 / g)
    println("Williamson test case 2, steady geostrophic flow, relative errors of the height after 5 days")
    @printf("    %4s %6s %8s %10s %10s %14s\n", "L", "α", "dt (s)", "l2", "l∞", "max |δ| (1/d)")
    for (L, α, dt) in ((21, 0.0, 3600.0), (42, 0.0, 1800.0), (42, π / 2 - 0.05, 1800.0), (42, π / 2 - 0.05, 3600.0))
        p = sphere(L)
        U0, mean, f = geostrophic_flow(p, α)
        U = final(shallow_water_problem(p; mean_geopotential = mean, coriolis = f), U0, 5.0; dt = dt * seconds)
        h, h0 = heights(U[1], mean), heights(U0[1], mean)
        l2, linf = sqrt(integrate(p, (h .- h0) .^ 2) / integrate(p, h0 .^ 2)), maxdiff(h, h0) / maxmod(h0)
        @printf("    %4d %6.2f %8.0f %10.1e %10.1e %14.1e\n", L, α, dt, l2, linf, maxmod(U[3]))
        @test linf < 1e-10
    end

    # Case 6 has no closed form. Its initial height is in balance: ∂t δ = 0.
    p = sphere(42)
    U0, mean, f = haurwitz_flow(p)
    prob = shallow_water_problem(p; mean_geopotential = mean, coriolis = f)
    A = map(u -> analyze(p, u), U0)
    balance = nonlinear_part(prob, A)[3] .- laplacian(p, A[1])
    @printf("Williamson test case 6: initial ∂t δ relative to Δφ %.1e\n", maxmod(balance) / maxmod(laplacian(p, A[1])))
    @test maxmod(balance) < 1e-12 * maxmod(laplacian(p, A[1]))

    T = 5.0
    fine = sphere(85)
    V0, fine_mean, fine_f = haurwitz_flow(fine)
    reference = analyze(fine, final(shallow_water_problem(fine; mean_geopotential = fine_mean, coriolis = fine_f), V0, T; dt = 300seconds)[1])
    before = shallow_water_invariants(p, U0; mean_geopotential = mean, coriolis = f)
    println("Williamson test case 6 after 5 days; height error against L = 85, dt = 300 s; relative change of the invariants")
    @printf("    %4s %8s %10s %10s %10s %10s\n", "L", "dt (s)", "l2 height", "mass", "energy", "pot. enst.")
    errors = map((3600.0, 1800.0, 900.0)) do dt
        U = final(prob, U0, T; dt = dt * seconds)
        after = shallow_water_invariants(p, U; mean_geopotential = mean, coriolis = f)
        error = U[1] .- synthesize(p, reference[1:43, 1:43])
        l2 = sqrt(integrate(p, error .^ 2) / integrate(p, (U[1] .+ mean) .^ 2))
        change = map((x, y) -> x / y - 1, values(after), values(before))
        @printf("    %4d %8.0f %10.1e %10.1e %10.1e %10.1e\n", 42, dt, l2, change...)
        @test abs(change[1]) < 1e-12
        l2
    end
    @test errors[end] < 1e-3
end

# ---- flow on curved closed surfaces ----

bumpy_radius(θ, φ) = (x = sin(θ) * cos(φ); y = sin(θ) * sin(φ); z = cos(θ); 1 + 0.15 * (x^3 - 3x * y^2) + 0.2 * y * z + 0.1 * z^3)
unit(X, Y, Z) = (r = sqrt.(X .^ 2 .+ Y .^ 2 .+ Z .^ 2); (X ./ r, Y ./ r, Z ./ r))
# The round sphere in other coordinates: conformal, and stretched along the axes.
warped_sphere(p) = ParametricSurface(p, mobius_embedding(p; strength = 0.25, axis = (1, 2, 2))...)
stretched_sphere(p) = ((x, y, z) = cartesian_nodes(p); ParametricSurface(p, unit(x, 1.2 .* y, 0.85 .* z)...))

@testset "surface flow, isometric to the sphere $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    coarse = sphere(8; ArrayType)
    spin, l, Ω = 0.7, 5, 1.3       # seen from a frame rotating at Ω
    wave = random_harmonics(coarse, l) .* (laplacian_eigenvalues(coarse) .== -l * (l + 1))
    c = spin - 2(spin + Ω) / (l * (l + 1))
    for (name, surface) in (("conformal", warped_sphere), ("not conformal", stretched_sphere))
        p = sphere(32; ArrayType, oversample = 2)
        S = surface(p)
        @test S.conformal == (name == "conformal")      # direct solve or conjugate gradients
        ρ, q = area_factor(S), S.positions
        exact(t, ν) = 2spin .* q[3] .+ exp(-28ν * t) .* evaluate(coarse, shifted(coarse, wave, c * t), q...)
        K = gauss_curvature(S)
        @test maxmod(K .- 1) < 1e-6
        @test abs(surface_integrate(S, K) - 4π) < 1e-10
        for ν in (0.0, 0.02)
            prob = surface_vorticity_problem(S; viscosity = ν, coriolis = 2Ω .* q[3])
            dts = (0.1, 0.05, 0.025)
            errors = [maxdiff(final(prob, (ρ .* exact(0.0, ν),), 1.0; dt)[1] ./ ρ, exact(1.0, ν)) for dt in dts]
            rates = convergence("Rossby-Haurwitz wave on a reparametrised sphere, $name, area factor $(round.(extrema(ρ); digits = 2)), ν = $ν, $(nameof(ArrayType))", dts, errors)
            @test all(o -> abs(o - 4) < 0.5, rates)
        end
    end
end

@testset "surface flow, space convergence" begin
    println("Rossby-Haurwitz wave on the Möbius-warped sphere, t = 0.5, dt = 0.005, ν = 0.02")
    @printf("    %4s %12s %14s\n", "L", "max error", "|K - 1|")
    coarse = sphere(8)
    wave = random_harmonics(coarse, 5) .* (laplacian_eigenvalues(coarse) .== -30)
    errors = map((12, 20, 28, 36)) do L
        p = sphere(L; oversample = 2)
        S = warped_sphere(p)
        @test S.conformal || L == 12
        ρ, q = area_factor(S), S.positions
        exact(t) = 1.4 .* q[3] .+ exp(-0.56t) .* evaluate(coarse, shifted(coarse, wave, (0.7 - 1.4 / 30) * t), q...)
        e = maxdiff(final(surface_vorticity_problem(S; viscosity = 0.02), (ρ .* exact(0.0),), 0.5; dt = 0.005)[1] ./ ρ, exact(0.5))
        @printf("    %4d %12.3e %14.3e\n", L, e, maxmod(gauss_curvature(S) .- 1))
        e
    end
    @test errors[end] < 1e-7 && errors[end] < 1e-4 * errors[1]
end

@testset "surface flow, spheroid and bumpy surface" begin
    # Rotation of a body of revolution about its axis is steady at any viscosity.
    p = sphere(32; oversample = 2)
    x, y, z = cartesian_nodes(p)
    S = ParametricSurface(p, x, y, 0.7 .* z)
    X, Y, _ = S.positions
    w0 = surface_vorticity_density(S, (.-Y, X, zero(X)))
    flow = surface_flow(S, w0)
    @test maxdiff(flow.velocity, (.-Y, X, zero(X))) < 1e-9
    @test surface_flow_energy(S, w0) ≈ surface_integrate(S, X .^ 2 .+ Y .^ 2) / 2 rtol = 1e-10
    w = final(surface_vorticity_problem(S; viscosity = 0.1), (w0,), 2.0; dt = 0.05)[1]
    @printf("rotating spheroid 1:1:0.7 (curvature %.2f to %.2f), ν = 0.1, t = 2: change %.1e\n", extrema(gauss_curvature(S))..., maxdiff(w, w0) / maxmod(w0))
    @test maxdiff(w, w0) < 1e-8 * maxmod(w0)

    p = sphere(42; oversample = 2)
    S = ParametricSurface(p, radial_embedding(p, bumpy_radius)...)
    K, ρ = gauss_curvature(S), area_factor(S)
    @test abs(surface_integrate(S, K) - 4π) < 1e-6
    w0 = synthesize(p, 0.5 .* random_harmonics(p, 6))
    prob = surface_vorticity_problem(S; viscosity = 0)
    a = analyze(p, w0)
    N = nonlinear_part(prob, (a,))[1]
    ψ = analyze(p, surface_flow(S, w0).stream)
    @printf("bumpy surface: curvature %.2f to %.2f, area factor %.2f to %.2f, conformality defect %.2f\n", extrema(K)..., extrema(ρ)..., conformality_defect(S))
    transfer = inner(p, (ψ,), (N,)) / sqrt(inner(p, (ψ,), (ψ,)) * inner(p, (N,), (N,)))
    @printf("    energy transfer by the nonlinear term %.1e (relative)\n", transfer)
    @test abs(transfer) < 1e-9

    # dE/dt = -ν (∫ω² - 2∫K|u|²)
    ν = 0.02
    prob = surface_vorticity_problem(S; viscosity = ν)
    residuals = map((0.02, 0.01)) do dt
        sol = solve(prob, (w0,), (0.0, 0.4); dt, saveat = dt)
        states = first.(sol.u)
        loss = map(states) do w
            f = surface_flow(S, w)
            ν * (surface_integrate(S, f.vorticity .^ 2) - 2surface_integrate(S, K .* sum(map(v -> v .^ 2, f.velocity))))
        end
        E = map(w -> surface_flow_energy(S, w), (first(states), last(states)))
        residual = abs(E[2] - E[1] + simpson(loss, dt)) / E[1]
        @printf("    ν = %.2f, dt = %.3f: energy %.5f to %.5f, budget residual %.1e\n", ν, dt, E..., residual)
        residual
    end
    @test residuals[end] < 1e-6

    # On the round sphere a source 0.4 ω balances the decay of a degree-2 zonal flow, 0.1 (6 - 2).
    S = ParametricSurface(sphere(16; oversample = 2), cartesian_nodes(sphere(16; oversample = 2))...)
    z = S.positions[3]
    zonal = 3 .* z .^ 2 .- 1
    hold!(f, U, ctx, q, t) = (f[1] .= 0.4 .* U[1])
    # There a wave of one degree is steady but for the filter.
    p = S.plan
    wave = synthesize(p, random_harmonics(p, 5) .* (laplacian_eigenvalues(p) .== -30))
    @test maxdiff(final(surface_vorticity_problem(S; viscosity = 0, filter = λ -> 0.01 .* λ), (wave,), 1.0; dt = 0.05)[1], exp(-0.3) .* wave) < 1e-7
    @test maxdiff(final(surface_vorticity_problem(S; viscosity = 0.1, coriolis = 20 .* z, force! = hold!), (zonal,), 1.0; dt = 0.05)[1], zonal) < 1e-7
end

# ---- electromagnetic fields in a conducting ball ----

# x j_l(x) and its derivative, by upward recurrence in extended precision.
function riccati(l, x)
    a, b = sin(big(x)), sin(big(x)) / x - cos(big(x))
    for n in 1:l-1
        a, b = b, (2n + 1) / big(x) * b - a
    end
    return Float64(b), Float64(a - l * b / big(x))
end
function first_zeros(f, count)
    xs, found = range(0.5, 40, 8001), Float64[]
    for (lo, hi) in zip(xs, xs[2:end])
        f(lo) * f(hi) < 0 || continue
        for _ in 1:60
            mid = (lo + hi) / 2
            f(lo) * f(mid) <= 0 ? (hi = mid) : (lo = mid)
        end
        push!(found, (lo + hi) / 2)
        length(found) == count && return found
    end
end

@testset "cavity resonances" begin
    p = CavityPlan(24)
    println("Resonances of the unit ball with conducting wall, L = 24: exact values and relative errors")
    for l in 1:4
        exact = (first_zeros(x -> riccati(l, x)[1], 3), first_zeros(x -> riccati(l, x)[2], 3))
        computed = cavity_frequencies(p, l)
        for (name, k, k0) in zip(("TE", "TM"), computed, exact)
            errors = k[1:3] ./ k0 .- 1
            @printf("    l = %d %s  %8.5f %8.5f %8.5f   %8.1e %8.1e %8.1e\n", l, name, k0..., errors...)
            @test maximum(abs, errors[1:2]) < 1e-11 && abs(errors[3]) < 1e-7
        end
    end
end

@testset "conducting wall, space convergence" begin
    println("Two lowest TE and TM modes of degree 1 to 3 together: largest field on the wall over largest field")
    @printf("    %4s %12s %12s\n", "L", "E_tan", "B_r")
    errors = map((12, 18, 24, 30)) do L
        p = CavityPlan(L)
        u = ModesOnManifolds.new_state(p, 6)
        for l in 1:3, m in 0:l
            u[l+1, m+1, 1:2, 1:4] .= 1
        end
        U = to_grid(p, u)
        wall = maxmod((U[2][:, :, end], U[3][:, :, end])) / maxmod(U[1:3]), maxmod(U[4][:, :, end]) / maxmod(U[4:6])
        @printf("    %4d %12.1e %12.1e\n", L, wall...)
        @test wall[2] < 1e-13
        wall[1]
    end
    @test issorted(errors; rev = true) && errors[end] < 1e-10
end

# The TM mode l = 1, m = 0 in closed form: B = cos(kt) curl(T r), T = j_1(kr) cos θ.
function dipole_mode(p, k, t)
    θ, φ, r = nodes(p)
    host(f) = copyto!(similar(r), map(f, Array(r)))
    j = host(r -> riccati(1, k * r)[1] / (k * r))                 # j_1
    dj = host(r -> riccati(1, k * r)[2] / (k * r))                # j_1' + j_1/(kr)
    o = zero(θ .+ φ .+ r)
    return (sin(k * t) / k .* 2 .* j ./ r .* cos.(θ) .+ o, .-sin(k * t) .* dj .* sin.(θ) .+ o, o,
        o, copy(o), cos(k * t) .* j .* sin.(θ) .+ o)
end

@testset "Maxwell in a conducting ball $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    p = CavityPlan(16, ArrayType; oversample = 1)
    k = first_zeros(x -> riccati(1, x)[2], 1)[1]
    for t in (0.7, 100.0)
        U = final(maxwell_problem(p), dipole_mode(p, k, 0.0), t; dt = t)
        error = maxdiff(U, dipole_mode(p, k, t)) / maxmod(dipole_mode(p, k, 0.0))
        @printf("TM_110 mode against its closed form, one step of %.1f: error %.1e, %s\n", t, error, nameof(ArrayType))
        @test error < 1e-11
    end

    # All modes at once.
    rng = MersenneTwister(3)
    u = ModesOnManifolds.new_state(p, 6)
    λ = Array(laplacian_eigenvalues(p.magnetic))
    n = size(laplacian_eigenvalues(p.electric), 3)
    host = zeros(ComplexF64, size(u))
    for i in 1:5, I in CartesianIndices(λ)
        l, m, j = I[1] - 1, I[2] - 1, I[3]
        occupied = 1 <= l && m <= l && λ[l+1, l+1, j] != 0 && (i in (3, 4) || (j <= n && Array(p.electric_k)[l+1, m+1, j] != 0))
        occupied && (host[I, i] = complex(randn(rng), m == 0 ? 0.0 : randn(rng)))
    end
    copyto!(u, host)
    ε, μ = 2.0, 0.7
    U0 = to_grid(p, u)
    back = to_coefficients(p, U0)
    @printf("cavity transform, random state: round trip %.1e\n", maxdiff(back, u))
    @test maxdiff(back, u) < 1e-10
    prob = maxwell_problem(p; permittivity = ε, permeability = μ)
    energy(U) = maxwell_energy(p, U; permittivity = ε, permeability = μ)
    U = final(prob, U0, 20.0; dt = 5.0)
    @printf("random fields in the cavity, four steps of 5: relative energy change %.1e\n", energy(U) / energy(U0) - 1)
    @test abs(energy(U) / energy(U0) - 1) < 1e-11
    @test maxmod(U[4][:, :, end]) < 1e-10 * maxmod(U[4])          # B_r at the wall
end

@testset "Maxwell in a conducting ball, currents" begin
    p = CavityPlan(16; oversample = 3 // 2)
    θ, φ, r = nodes(p)
    k = first_zeros(x -> riccati(1, x)[2], 1)[1]
    # A current with the shape of a mode's electric field drives that mode alone.
    shape = dipole_mode(p, k, π / 2k)[1:3]
    Ω = 1.9
    drive!(J, ctx, q, t) = foreach((a, b) -> a .= cos(Ω * t) .* b, J, shape)
    prob = maxwell_problem(p; current! = drive!)
    amplitude(t) = (Ω * sin(Ω * t) - k * sin(k * t)) / (k^2 - Ω^2)
    rest = ntuple(_ -> zero(shape[1]), 6)
    dts = (0.4, 0.2, 0.1, 0.05)
    errors = [maxdiff(final(prob, rest, 3.0; dt)[1:3], map(s -> amplitude(3.0) .* s, shape)) for dt in dts]
    @test all(o -> abs(o - 4) < 0.4, convergence("cavity driven through one mode", dts, errors))

    # The same with the uniform current J = ẑ, which has a tangential part on the wall. The
    # amplitude of every discrete mode is known.
    p = CavityPlan(12)
    θ, φ, r = nodes(p)
    o = zero(θ .+ φ .+ r)
    uniform = (cos.(θ) .+ o, .-sin.(θ) .+ o, o)
    u = to_coefficients(p, (uniform..., o, o, o))
    amplitude(k, t) = k == 0 ? 0.0 : (Ω * sin(Ω * t) - k * sin(k * t)) / (k^2 - Ω^2)
    u[:, :, :, 1] .*= amplitude.(p.electric_k, 3.0)
    u[:, :, :, 4] .*= amplitude.(p.magnetic_k, 3.0)
    u[:, :, :, 5] .*= -sin(3Ω) / Ω
    exact = to_grid(p, u)[1:3]
    axial!(J, ctx, q, t) = foreach((a, b) -> a .= cos(Ω * t) .* b, J, uniform)
    dts = (0.1, 0.05, 0.025, 0.0125)
    errors = [maxdiff(final(maxwell_problem(p; current! = axial!), ntuple(_ -> o, 6), 3.0; dt)[1:3], exact) for dt in dts]
    @test all(o -> abs(o - 4) < 0.7, convergence("uniform current in the cavity", dts, errors))

    # Currents that depend on the field. An ohmic current has no tangential part on the wall;
    # a Hall current has, and the order drops until the step resolves the resonances.
    for L in (12, 24)
        p = CavityPlan(L; oversample = 3 // 2)
        θ, φ, r = nodes(p)
        σ = 1 .+ 0.5 .* cartesian_nodes(p)[1]
        electric(ctx) = to_grid(ctx.plan, ctx.a)[1:3]
        ohm!(J, ctx, q, t) = foreach((j, d) -> j .= σ .* d, J, electric(ctx))
        hall!(J, ctx, q, t) = (D = electric(ctx); J[1] .= .-sin.(θ) .* D[3]; J[2] .= .-cos.(θ) .* D[3]; J[3] .= cos.(θ) .* D[2] .+ sin.(θ) .* D[1])
        u = ModesOnManifolds.new_state(p, 6)
        u[2:4, 2, 1, [1, 4]] .= 1
        start = to_grid(p, u)
        ohmic, hall = map((ohm!, hall!)) do current!
            U = [final(maxwell_problem(p; current!), start, 3.0; dt = 3 / n) for n in (24, 48, 96, 192, 384)]
            orders([sqrt(maxwell_energy(p, map(-, U[i], U[i+1]))) for i in 1:4])
        end
        @printf("orders with halved steps from 1/8, L = %d: ohmic current %.2f %.2f %.2f, Hall current %.2f %.2f %.2f\n", L, ohmic..., hall...)
        @test all(o -> abs(o - 4) < 0.4, ohmic)
        @test L == 12 ? hall[end] > 3.7 : minimum(hall) < 2.5
    end

    # A pulsed, localised axial current: its work is the energy of the field.
    p = CavityPlan(28)
    θ, φ, r = nodes(p)
    x, y, z = cartesian_nodes(p)
    blob = exp.(-12 .* (x .^ 2 .+ y .^ 2 .+ (z .- 0.2) .^ 2))
    pulse(t) = sin(3t)^2
    antenna!(J, ctx, q, t) = (J[1] .= pulse(t) .* cos.(θ) .* blob; J[2] .= .-pulse(t) .* sin.(θ) .* blob)
    dt = 0.0125
    sol = solve(maxwell_problem(p; current! = antenna!), ntuple(_ -> zero(blob), 6), (0.0, 3.0); dt, saveat = dt)
    work = [-pulse(t) * integrate(p, blob .* (cos.(θ) .* U[1] .- sin.(θ) .* U[2])) for (t, U) in zip(sol.t, sol.u)]
    stored, supplied = maxwell_energy(p, sol.u[end]), simpson(work, dt)
    @printf("antenna in the cavity to t = 3, about three crossings of the radius: stored energy %.8f, work of the current %.8f\n", stored, supplied)
    @test abs(stored - supplied) < 1e-6 * stored

    # A steady gradient current J = ∇g, with g = 0 on the wall, leaves D = -t∇g and no B.
    ball = p.electric
    g = gradient(ball, analyze(ball, (1 .- r .^ 2) .* (1 .+ x .+ y .* z)))
    charge!(J, ctx, q, t) = foreach((a, b) -> a .= b, J, g)
    U = final(maxwell_problem(p; current! = charge!), ntuple(_ -> zero(blob), 6), 2.0; dt = 1.0)
    @test maxdiff(U[1:3], map(c -> -2 .* c, g)) < 1e-10
    @test maxmod(U[4:6]) < 1e-10
end

end
