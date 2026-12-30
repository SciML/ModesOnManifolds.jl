# Stability of SpectralETDRK4 (Cox–Matthews) and SpectralETDRK4K (Krogstad) for waves and
# advection. Run: julia --project=lib/ModesOnManifoldsCore/test -t 4 bench/order_reduction/stability.jl

using ModesOnManifoldsCore, LinearAlgebra, Printf, Random
const M = ModesOnManifoldsCore
const SCHEMES = ("Cox–Matthews" => SpectralETDRK4(), "Krogstad" => SpectralETDRK4K())
final(prob, U0, T, dt, alg) = solve(prob, U0, (0.0, T); dt, alg).u[end]
joined(xs, format) = join((Printf.format(Printf.Format(format), x) for x in xs), " ")

# ---- one step of u' = λu + μu, λ exact and μ explicit: u -> R(hλ, hμ) u ----
function amplification(::SpectralETDRK4, z, m)
    E, E2, Q, f1, g2, f3 = M.method_weights(SpectralETDRK4(), 1.0, M.phi_functions, complex(z))
    a = E2 + Q * m
    b = E2 + Q * m * a
    c = E2 * a + Q * m * (2b - 1)
    return E + m * (f1 + g2 * (a + b) + f3 * c)
end
function amplification(::SpectralETDRK4K, z, m)
    E, E2, Q, f1, g2, f3, Q2 = M.method_weights(SpectralETDRK4K(), 1.0, M.phi_functions, complex(z))
    a = E2 + Q * m
    b = a + Q2 * m * (a - 1)
    c = E + m * (f1 + 2g2 * b + f3 * (2b - 1))
    return E + m * (f1 + g2 * (a + b) + f3 * c)
end

function scalar_table()
    println("u' = λu + iσu with σ explicit. Largest hσ with |R| <= 1 + 1e-6 for all smaller ones, over both signs of σ")
    limit(alg, z) = minimum((-1, 1)) do sign
        s = findfirst(s -> abs(amplification(alg, z, im * sign * s)) > 1 + 1e-6, 0.001:0.001:8)
        s === nothing ? 8.0 : 0.001 * (s - 1)
    end
    for (label, points) in ("hλ = -y, diffusion" => -1 .* (0, 0.1, 1, 3, 10, 30, 100, 1000), "hλ = iy, waves" => im .* (0, 0.1, 1, 3, 10, 30, 100, 1000))
        println("  ", label, ", y = 0, 0.1, 1, 3, 10, 30, 100, 1000")
        for (name, alg) in SCHEMES
            @printf("    %-13s %s\n", name, joined((limit(alg, z) for z in points), "%6.3f"))
        end
    end
    println("  hλ = iy: largest growth |R| - 1 per step over 0 <= y <= 200 and both signs, for hσ = 0.1, 0.25, 0.5, 1, 2")
    for (name, alg) in SCHEMES
        growth = [maximum(abs(amplification(alg, im * y, im * s)) - 1 for y in 0:0.01:200, s in (-σ, σ)) for σ in (0.1, 0.25, 0.5, 1, 2)]
        @printf("    %-13s %s\n", name, joined(growth, "%9.1e"))
    end
    bands = ((0, 3), (3, 6), (6, 12), (12, 25), (25, 60))
    println("  the same by range of y = ", join(bands, " "))
    for σ in (0.1, 0.5), (name, alg) in SCHEMES
        growth = [maximum(abs(amplification(alg, im * y, im * s)) - 1 for y in lo:0.002:hi, s in (-σ, σ)) for (lo, hi) in bands]
        @printf("    hσ = %.1f %-13s %s\n", σ, name, joined(growth, "%9.1e"))
    end
end

# ---- waves over many periods ----
function linear_wave()
    p = plan(TorusDomain((2π, 2π), (32, 32)))
    λ = laplacian_eigenvalues(p)
    nothing!(dU, U, ctx, _, t) = nothing
    prob = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ, 0)), nonlinear! = nothing!)
    x, y = nodes(p)
    U0 = (exp.(cos.(x) .+ sin.(y)), zero(x .+ y))
    energy((u, v)) = integrate(p, (v .^ 2 .+ sum(g -> g .^ 2, gradient(p, analyze(p, u)))) ./ 2)
    println("Linear wave equation, 1000 periods of the longest wave, 10000 steps: relative energy drift")
    for (name, alg) in SCHEMES
        @printf("    %-13s %.1e\n", name, energy(final(prob, U0, 2000π, 2000π / 10000, alg)) / energy(U0) - 1)
    end
end

function cubic_wave(; T = 200π)
    p = plan(TorusDomain((2π, 2π), (48, 48); oversample = 2))
    x, y = nodes(p)
    U0 = (0.8 .* sin.(x) .* cos.(y) .+ 0.4 .* cos.(2x .+ y), zero(x .+ y))
    prob = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ .- 1, 0)), nonlinear! = (dU, U, c, _, t) -> dU[2] .= .-U[1] .^ 3)
    energy((u, v)) = integrate(p, (v .^ 2 .+ u .^ 2 .+ sum(g -> g .^ 2, gradient(p, analyze(p, u)))) ./ 2 .+ u .^ 4 ./ 4)
    dts = π ./ (4, 8, 16, 32, 64)
    println("Cubic Klein–Gordon u_tt = Δu - u - u³, 100 periods of 2π: relative energy drift for dt = ", joined(dts, "%.3f"))
    for (name, alg) in SCHEMES
        @printf("    %-13s %s\n", name, joined((energy(final(prob, U0, T, dt, alg)) / energy(U0) - 1 for dt in dts), "%9.1e"))
    end
end

# Many modes beyond h k = 2π: the range where the explicit part can resonate.
function stiff_waves()
    p = plan(TorusDomain((2π,), (512,); oversample = 2))
    x, = nodes(p)
    U0 = (0.8 .* sin.(x) .+ 0.4 .* cos.(2 .* x .+ 1), zero(x))
    prob = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ .- 1, 0)), nonlinear! = (dU, U, c, _, t) -> dU[2] .= .-U[1] .^ 3)
    energy((u, v)) = integrate(p, (v .^ 2 .+ u .^ 2 .+ gradient(p, analyze(p, u))[1] .^ 2) ./ 2 .+ u .^ 4 ./ 4)
    dts = 1 ./ (4, 8, 16, 32)
    println("Cubic Klein–Gordon, 1D, n = 512, t = 200π: relative energy drift for dt = ", joined(dts, "%.4f"))
    for (name, alg) in SCHEMES
        @printf("    %-13s %s\n", name, joined((energy(final(prob, U0, 200π, dt, alg)) / energy(U0) - 1 for dt in dts), "%9.1e"))
    end

    # KdV soliton of speed 4, u = 2 sech²(x - 4t), period 40; the images are below 1e-16.
    for n in (256, 512)
        p = plan(TorusDomain((40.0,), (n,); oversample = 3 // 2))
        x, = nodes(p)
        soliton(t) = 2 .* sech.(mod.(x .- 20 .- 4t .+ 20, 40) .- 20) .^ 2
        kdv!(dU, U, ctx, _, t) = (dU[1] .= -6 .* U[1] .* gradient(ctx.plan, ctx.a[1])[1])
        prob = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (.-ds.∂x .^ 3,), nonlinear! = kdv!)
        dts = 1 ./ (25, 50, 100, 200, 400, 800)
        println("KdV soliton, n = $n, ten crossings of the period (t = 100): max error for dt = ", joined(dts, "%.5f"))
        for (name, alg) in SCHEMES
            @printf("    %-13s %s\n", name, joined((maximum(abs, final(prob, (soliton(0.0),), 100.0, dt, alg)[1] .- soliton(100.0)) for dt in dts), "%9.1e"))
        end
    end
end

# As in test_vector.jl, "Maxwell, stability with variable permittivity".
function spectral_radius(prob, h, alg)
    p = prob.plan
    s = ETDStepper(prob, h; alg)
    u = M.new_state(p, 6)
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

function maxwell()
    zs = (0.25, 0.5, 1.0, 2.0, 3.0)
    z2 = (0.25, 0.5, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
    println("Maxwell, variable permittivity, 1D, n = 48: spectral radius of one step minus 1, z = h k_max c₀ max|ε₀/ε - 1| = ", joined(zs, "%.2f"))
    p = plan(TorusDomain((2π,), (48,); oversample = 3 // 2))
    for a in (0.1, 0.6), (name, alg) in SCHEMES
        prob = maxwell_problem(p; permittivity = 1 ./ (1 .+ a .* sin.(nodes(p)[1])))
        @printf("    contrast %.1f  %-13s %s\n", a, name, joined((spectral_radius(prob, z / (15a), alg) - 1 for z in zs), "%9.1e"))
    end
    println("  worst growth rate log(ρ)/h over 40 steps h in a range of z")
    for a in (0.1, 0.3, 0.6), (lo, hi) in ((0.02, 0.25), (0.25, 0.5), (0.5, 1.0)), (name, alg) in SCHEMES
        prob = maxwell_problem(p; permittivity = 1 ./ (1 .+ a .* sin.(nodes(p)[1])))
        rates = [log(spectral_radius(prob, z / (15a), alg)) / (z / (15a)) for z in range(lo, hi; length = 40)]
        @printf("    contrast %.1f  z %.2f to %.2f  %-13s largest %9.1e  median %9.1e\n", a, lo, hi, name, maximum(rates), sort(rates)[20])
    end
    p = plan(TorusDomain((2π, 2π), (48, 48); oversample = 3 // 2))
    x, y = nodes(p)
    ε = 1 ./ (1 .+ 0.6 .* sin.(x) .* cos.(y))
    rng = MersenneTwister(1)
    v = map(a -> exp.(laplacian_eigenvalues(p) ./ 9) .* a, analyze_vector(p, ntuple(_ -> randn(rng, gridsize(p)), 6)))
    U0 = synthesize_vector(p, (leray_projection(p, v[1:3])..., leray_projection(p, v[4:6])...))
    energy(U) = maxwell_energy(p, U; permittivity = ε)
    prob = maxwell_problem(p; permittivity = ε)
    println("Maxwell, 2D, contrast 0.6, 32 periods of the longest wave (t = 200): relative energy change for z = ", joined(z2, "%.2f"))
    for (name, alg) in SCHEMES
        @printf("    %-13s %s\n", name, joined((energy(final(prob, U0, 200.0, z / (0.6 * 15 * sqrt(2)), alg)) / energy(U0) - 1 for z in z2), "%9.1e"))
    end
end

# ---- largest stable step for an advective explicit term ----

# The largest step, to 1%, for which a run to T, and of at least 50 steps, keeps `ok(U)`.
function largest_step(prob, U0, T, alg, ok; low = 1e-3, high = 20.0)
    function stable(h)
        U = final(prob, U0, max(50, ceil(T / h)) * h, h, alg)
        return all(u -> all(isfinite, u), U) && ok(U)
    end
    stable(low) || return NaN
    stable(high) && return Inf
    while high / low > 1.01
        h = sqrt(low * high)
        stable(h) ? (low = h) : (high = h)
    end
    return low
end

function advection()
    println("Largest stable step, dt and dt k_max max|u(0)|: energy must not exceed its initial value")
    for (n, ν) in ((64, 1e-3), (64, 1e-2), (128, 1e-3), (128, 5e-2))
        p = plan(TorusDomain((2π, 2π), (n, n); oversample = 3 // 2))
        rng = MersenneTwister(2)
        v = leray_projection(p, map(a -> exp.(laplacian_eigenvalues(p) ./ 16) .* a, analyze_vector(p, ntuple(_ -> randn(rng, gridsize(p)), 2))))
        U0 = synthesize_vector(p, v)
        speed = sqrt(maximum(U0[1] .^ 2 .+ U0[2] .^ 2))
        U0 = map(u -> u ./ speed, U0)
        energy(U) = integrate(p, U[1] .^ 2 .+ U[2] .^ 2)
        prob = navier_stokes_problem(p; viscosity = ν)
        for (name, alg) in SCHEMES
            dt = largest_step(prob, U0, 10.0, alg, U -> energy(U) <= energy(U0))
            @printf("    2D Navier–Stokes n = %3d ν = %.0e  %-13s dt %.4f  CFL %.2f\n", n, ν, name, dt, dt * (n ÷ 3) * sqrt(2))
        end
    end
    for (n, ν) in ((256, 0.02), (256, 0.05), (512, 0.02))
        p = plan(TorusDomain((2π,), (n,); oversample = 3 // 2))
        U0 = (sin.(nodes(p)[1]),)
        burgers!(dU, U, ctx, _, t) = (dU[1] .= .-U[1] .* gradient(ctx.plan, ctx.a[1])[1])
        prob = SpectralProblem(p, 1; symbol = (λ, ds, _) -> (ν .* λ,), nonlinear! = burgers!)
        for (name, alg) in SCHEMES
            dt = largest_step(prob, U0, 3.0, alg, U -> maximum(abs, U[1]) <= 1)
            @printf("    Burgers n = %3d ν = %.2f  %-13s dt %.4f  CFL %.2f\n", n, ν, name, dt, dt * (n ÷ 3))
        end
    end
end

# Accuracy at the same step, for the flow, against a much finer step of the other scheme.
function flow_accuracy()
    p = plan(TorusDomain((2π, 2π), (64, 64); oversample = 3 // 2))
    x, y = nodes(p)
    U0 = (cos.(x) .* sin.(y) .+ 0.5 .* cos.(2 .* y .+ 1), .-sin.(x) .* cos.(y) .+ 0.5 .* sin.(3 .* x))
    prob = navier_stokes_problem(p; viscosity = 1e-2)
    dts = (0.1, 0.05, 0.025, 0.0125)
    println("2D Navier–Stokes to t = 2, max error for dt = ", joined(dts, "%.4f"))
    for (i, (name, alg)) in enumerate(SCHEMES)
        reference = final(prob, U0, 2.0, 1 / 1024, last(SCHEMES[3 - i]))
        errors = [maximum(maximum(abs, a .- b) for (a, b) in zip(final(prob, U0, 2.0, dt, alg), reference)) for dt in dts]
        @printf("    %-13s %s  orders %s\n", name, joined(errors, "%.1e"), joined(log2.(errors[1:3] ./ errors[2:4]), "%.2f"))
    end
end

run(`uptime`)
for study in (scalar_table, linear_wave, cubic_wave, stiff_waves, maxwell, advection, flow_accuracy)
    study()
    flush(stdout)
end
run(`uptime`)
