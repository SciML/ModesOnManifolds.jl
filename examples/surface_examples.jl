# PDEs on curved surfaces. Run from the repository root:
#   julia --project=test -t 8 examples/surface_examples.jl            # demos
#   julia --project=test -t 8 examples/surface_examples.jl study      # splitting study
#   julia --project=bench -t 8 examples/surface_examples.jl figures   # docs/figures/*.png

using ModesOnManifolds, LinearAlgebra, Printf
using FFTW  # CPU transforms; not a dependency of ModesOnManifolds
"figures" in ARGS && @eval using CairoMakie

radius(θ, φ) = begin
    x, y, z = sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ)
    1 + 0.25 * (x^3 - 3x * y^2) + 0.3 * y * z + 0.2 * z^3
end
blob(L) = (p = plan(SphereDomain(L; oversample = 2)); ParametricSurface(p, radial_embedding(p, radius)...))
final(prob, U0, T; dt) = solve(prob, U0, (0.0, T); dt).u[end]

gray_scott!(dU, (u, v), ctx, (; F, k), t) = begin
    dU[1] .= F .* (1 .- u) .- u .* v .^ 2
    dU[2] .= u .* v .^ 2 .- (F + k) .* v
end

const SEEDS = ((0.9, 0.0, 0.3), (-0.5, 0.7, 0.0), (-0.3, -0.8, -0.2), (0.0, 0.1, 1.1), (0.2, -0.1, -0.9))

function gray_scott(S; T, dt = 1.0, D = (4e-4, 2e-4), seeds = SEEDS)
    X, Y, Z = S.positions
    patch = sum(c -> exp.(-20 .* ((X .- c[1]) .^ 2 .+ (Y .- c[2]) .^ 2 .+ (Z .- c[3]) .^ 2)), seeds)
    prob = surface_problem(S, 2; diffusion = D, reaction! = gray_scott!, params = (F = 0.035, k = 0.06))
    return final(prob, (1 .- 0.5 .* min.(patch, 1), 0.5 .* min.(patch, 1)), T; dt)
end

function demos()
    S = blob(48)
    X, Y, Z = S.positions

    heat = surface_problem(S, 1; diffusion = (0.2,))
    u = final(heat, (sin.(3 .* X) .+ Y .* Z,), 1.0; dt = 0.01)[1]
    @printf "heat: area %.6f, surface mean %.6f, range [%.3f, %.3f]\n" surface_area(S) surface_mean(S, u) extrema(u)...

    allen_cahn!(dU, U, ctx, params, t) = (dU[1] .= U[1] .- U[1] .^ 3)
    allen = surface_problem(S, 1; diffusion = (0.01,), reaction! = allen_cahn!)
    u = final(allen, (0.3 .* sin.(4 .* X) .* cos.(3 .* Y) .+ 0.2 .* Z,), 10.0; dt = 0.1)[1]
    @printf "Allen-Cahn: range [%.3f, %.3f]\n" extrema(u)...

    u, v = gray_scott(S; T = 2000.0)
    @printf "Gray-Scott: u in [%.3f, %.3f], v in [%.3f, %.3f]\n" extrema(u)... extrema(v)...
end

# ---- study of the splitting c Δ_0 + (Δ_g - c Δ_0) ----

stretched(p; a = 0.2, b = 0.5) = begin
    θ, φ = nodes(p)
    θ′ = θ .+ a .* sin.(2 .* θ)
    φ′ = φ .+ b .* cos.(θ)
    (sin.(θ′) .* cos.(φ′), sin.(θ′) .* sin.(φ′), cos.(θ′) .* one.(φ′))
end

# The Möbius boost has max ρ / min ρ = contrast and is exactly conformal.
function mobius(L, contrast)
    p = plan(SphereDomain(L; oversample = 2))
    ParametricSurface(p, mobius_embedding(p; strength = log(contrast) / 4)...; conformal_tol = Inf)
end
function twisted_mobius(L, contrast)
    p = plan(SphereDomain(L; oversample = 2))
    ParametricSurface(p, mobius_points(stretched(p)...; strength = log(contrast) / 4)...)
end

# Real degrees of freedom of a sphere coefficient array.
function dofs(p)
    L = size(laplacian_eigenvalues(p), 1) - 1
    [(CartesianIndex(l + 1, m + 1), part) for m in 0:L for l in m:L for part in (m == 0 ? (1,) : (1, 2))]
end
pack(a, d) = [part == 1 ? real(a[I]) : imag(a[I]) for (I, part) in d]
function unpack(x, p, d)
    a = zeros(ComplexF64, coeffsize(p))
    for ((I, part), v) in zip(d, x)
        a[I] += part == 1 ? v : im * v
    end
    return a
end
matrix(f, p, d) = reduce(hcat, [pack(f(unpack(Float64.(eachindex(d) .== j), p, d)), d) for j in eachindex(d)])

# The one-step matrix of SpectralETDRK4 for u' = Λu + Bu, from the stepper's own weights.
function step_matrix(λc, B, h)
    weights = [ModesOnManifolds.method_weights(SpectralETDRK4(), h, ModesOnManifolds.phi_functions, complex(h * l)) for l in λc]
    E, E2, Q, f1, g2, f3 = ntuple(k -> Diagonal(real.(getindex.(weights, k))), 6)
    a = E2 + Q * B
    Na = B * a
    b = E2 + Q * Na
    Nb = B * b
    c = E2 * a + Q * (2Nb - B)
    return E + f1 * B + g2 * (Na + Nb) + f3 * (B * c)
end

const STEPS = [m * 10.0^e for e in -4:2 for m in (1.0, 2.0, 5.0)]

# Largest h such that every tested step up to h has spectral radius <= 1.
function largest_stable(onestep; tol = 1e-7)
    best = 0.0
    for h in STEPS
        maximum(abs, eigvals(onestep(h))) <= 1 + tol || return best
        best = h
    end
    return best
end
show_step(h) = h == last(STEPS) ? ">=500" : h == 0 ? "<1e-4" : @sprintf("%g", h)

choices(S) = begin
    lo, hi = S.bounds
    mean = S.conformal ? sum(1 ./ S.area_factor) / length(S.area_factor) :
        sum(S.inverse_metric[1] .+ S.inverse_metric[3]) / (2 * length(S.area_factor))
    (("mean", mean), ("max/4", hi / 4), ("max/2", hi / 2), ("(min+max)/2", (lo + hi) / 2), ("max", hi), ("2max", 2hi))
end

function heat_study(surface, L, contrast; T = 0.1)
    S = surface(L, contrast)
    p, d = S.plan, dofs(S.plan)
    λ = pack(laplacian_eigenvalues(p) .* complex(1.0, 1.0), d)
    A = matrix(a -> analyze(p, surface_laplacian(S, a)), p, d)
    explicit = 2.785 / maximum(abs, eigvals(A))
    X, Y, Z = S.positions
    U(t) = exp(-6t) .* (X .* Y .+ (3 .* Z .^ 2 .- 1) ./ 4) .+ exp(-12t) .* ((5 .* Z .^ 3 .- 3 .* Z) ./ 2 .+ X .* Z .* Y)
    u0, exact = pack(analyze(p, U(0)), d), pack(analyze(p, U(T)), d)
    @printf "contrast %-4g L=%-3d max 1/ρ or G^-1 = %.3g, min = %.3g; explicit RK4 limit h = %.2g\n" contrast L S.bounds[2] S.bounds[1] explicit
    for (name, c) in choices(S)
        B = A - Diagonal(c .* λ)
        stable = largest_stable(h -> step_matrix(c .* λ, B, h))
        errors = map((10, 100, 1000)) do n
            M, u = step_matrix(c .* λ, B, T / n), copy(u0)
            for _ in 1:n
                u = M * u
            end
            norm(u - exact) / norm(exact)
        end
        @printf "    c = %-12s %8.3g   stable to h = %-7s  rel. error at h = T/10, T/100, T/1000: %.1e %.1e %.1e\n" name c show_step(stable) errors...
    end
    return A, d, S
end

# The closed-form step matrix must be what `step!` does.
function check_step_matrix()
    A, d, S = heat_study(mobius, 8, 2.0)
    p, c, h = S.plan, S.bounds[2], 0.01
    λ = pack(laplacian_eigenvalues(p) .* complex(1.0, 1.0), d)
    stepper = ETDStepper(surface_problem(S, 1; diffusion = (1.0,)), h)
    direct = matrix(a -> (u = reshape(copy(a), coeffsize(p)..., 1); step!(stepper, u, 0.0); u[:, :, 1]), p, d)
    @printf "step! against closed-form step matrix: %.1e\n" maximum(abs, direct - step_matrix(c .* λ, A - Diagonal(c .* λ), h))
end

function wave_study(L, contrast)
    S = mobius(L, contrast)
    p, d = S.plan, dofs(S.plan)
    n = length(d)
    for (name, c) in choices(S)[[4, 5, 6]]
        prob = surface_problem(S, 2; diffusion = [0 0; 1 0], linear = [0 1; 0 0], c)
        function onestep(h)
            stepper = ETDStepper(prob, h)
            M = zeros(2n, 2n)
            for j in 1:2n
                x = Float64.((1:2n) .== j)
                u = cat(unpack(x[1:n], p, d), unpack(x[n+1:2n], p, d); dims = 3)
                step!(stepper, u, 0.0)
                M[:, j] = [pack(u[:, :, 1], d); pack(u[:, :, 2], d)]
            end
            return M
        end
        # The constant mode is a Jordan block, whose computed eigenvalues split by ~sqrt(eps).
        stable = largest_stable(onestep; tol = 1e-6)
        @printf "wave contrast %-4g L=%-3d c = %-12s stable to h = %-7s (1/ω_max = %.2g)\n" contrast L name show_step(stable) 1 / sqrt(S.bounds[2] * L * (L + 1))
    end
end

function iteration_study()
    println("SBDF2 implicit solve, largest CG iteration count (rtol 1e-12):")
    for surface in (mobius, twisted_mobius), contrast in (1.1, 2.0, 5.0, 20.0), L in (32, 64)
        S = surface(L, contrast)
        X, Y, Z = S.positions
        counts = [surface_imex(S, (sin.(3 .* X) .+ Y .* Z,), (0.0, 5h); dt = h, diffusion = (1.0,)).iterations
                  for h in (1e-3, 1e-2, 1e-1, 1.0)]
        @printf "    %-15s contrast %-4g L=%-3d  h=1e-3,1e-2,1e-1,1: %s\n" nameof(surface) contrast L join(counts, ", ")
    end
    println("Poisson CG iterations, general metric (rtol 1.5e-12):")
    for a in (0.05, 0.1, 0.2, 0.3, 0.4), L in (32, 64)
        p = plan(SphereDomain(L; oversample = 2))
        S = ParametricSurface(p, stretched(p; a, b = a)...)
        _, _, Z = S.positions
        lo, hi = S.bounds
        @printf "    stretch %-4g L=%-3d  G^-1 eigenvalue ratio %-6.3g iterations %d\n" a L hi / lo surface_poisson(S, Z).iterations
    end
    for contrast in (2.0, 5.0, 20.0), L in (32, 64)
        S = twisted_mobius(L, contrast)
        _, _, Z = S.positions
        lo, hi = S.bounds
        @printf "    twisted Möbius contrast %-4g L=%-3d  G^-1 ratio %-6.3g iterations %d\n" contrast L hi / lo surface_poisson(S, Z .- surface_mean(S, Z)).iterations
    end
end

# Stiff limit of Cox-Matthews for a frozen coefficient: with r = (1/ρ - c)/c the
# amplification is r²(2r² - 1).
function amplification_study()
    println("largest non-constant |eigenvalue| at h = 500 against max r²|2r² - 1|:")
    for contrast in (2.0, 5.0, 20.0), L in (16, 32)
        S = mobius(L, contrast)
        p, d = S.plan, dofs(S.plan)
        λ = pack(laplacian_eigenvalues(p) .* complex(1.0, 1.0), d)
        A = matrix(a -> analyze(p, surface_laplacian(S, a)), p, d)
        for (name, c) in choices(S)
            measured = sort!(abs.(eigvals(step_matrix(c .* λ, A - Diagonal(c .* λ), 500.0))); rev = true)
            r = (1 ./ S.area_factor .- c) ./ c
            predicted = maximum(x -> abs(x^2 * (2x^2 - 1)), r)
            # The constant mode always has eigenvalue 1.
            other = measured[1] > 1 + 1e-6 ? measured[1] : measured[2]
            @printf "    contrast %-4g L=%-3d c = %-12s measured %-9.4g predicted %.4g\n" contrast L name other predicted
        end
    end
end

function study()
    BLAS.set_num_threads(8)
    check_step_matrix()
    for contrast in (1.1, 2.0, 5.0, 20.0), L in (16, 32)
        heat_study(mobius, L, contrast)
    end
    println("non-conformal (twisted Möbius):")
    for contrast in (2.0, 20.0), L in (16, 32)
        heat_study(twisted_mobius, L, contrast)
    end
    for contrast in (1.1, 2.0, 5.0, 20.0), L in (8, 16)
        wave_study(L, contrast)
    end
    iteration_study()
    amplification_study()
end

# ---- figures ----

function pattern_figure()
    S = blob(96)
    u, v = gray_scott(S; T = 6000.0, D = (1.6e-4, 0.8e-4))
    θ = [θ for θ in range(0, π, 320), _ in 1:640]
    φ = [φ for _ in 1:320, φ in range(0, 2π, 640)]
    colour = evaluate(S.plan, analyze(S.plan, v), θ, φ)
    R = radius.(θ, φ)
    X, Y, Z = R .* sin.(θ) .* cos.(φ), R .* sin.(θ) .* sin.(φ), R .* cos.(θ)
    fig = Figure(size = (900, 470))
    # Near 1.25π a steep groove is seen edge-on and reads as a discontinuity.
    for (i, azimuth) in enumerate((0.25π, 1.35π))
        axis = Axis3(fig[1, i]; aspect = :data, azimuth, elevation = 0.2π, protrusions = 0)
        hidedecorations!(axis)
        hidespines!(axis)
        surface!(axis, X, Y, Z; color = colour, colormap = :viridis, shading = NoShading)
    end
    Label(fig[0, :], "Gray–Scott on a bumpy blob (v at t = 6000, L = 96), two views")
    Colorbar(fig[1, 3]; limits = extrema(colour), colormap = :viridis, label = "v")
    save("docs/figures/blob_pattern.png", fig; px_per_unit = 1)
end

function convergence_figure()
    Ls = 8:8:96
    fig = Figure(size = (900, 380))
    for (i, s) in enumerate((0.5, 1.5))
        errors = map(Ls) do L
            p = plan(SphereDomain(L; oversample = 2))
            S = ParametricSurface(p, mobius_embedding(p; strength = s, axis = (1, 2, 2))...; conformal_tol = Inf)
            X, Y, Z = S.positions
            u = X .* Y .+ (5 .* Z .^ 3 .- 3 .* Z) ./ 2
            f = 6 .* X .* Y .+ 6 .* (5 .* Z .^ 3 .- 3 .* Z)
            (maximum(abs, surface_area(S) - 4π) + eps(),
             maximum(abs, surface_laplacian(S, analyze(p, u)) .+ f),
             maximum(abs, surface_poisson(S, f .- surface_mean(S, f)).u .- u .+ surface_mean(S, u)))
        end
        axis = Axis(fig[1, i]; yscale = log10, xlabel = "L", ylabel = "max error",
            title = @sprintf("Möbius strength %g (area contrast %.0f)", s, exp(4s)))
        for (k, label) in enumerate(("area", "Δ_g u", "Poisson"))
            scatterlines!(axis, Ls, getindex.(errors, k); label)
        end
        ylims!(axis, 1e-16, 1e3)
        i == 2 && axislegend(axis)
        @printf "s=%g errors (area, laplacian, poisson):\n" s
        foreach((L, e) -> @printf("    L=%-3d %.1e %.1e %.1e\n", L, e...), Ls, errors)
    end
    save("docs/figures/mobius_convergence.png", fig; px_per_unit = 1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "study" in ARGS
        study()
    elseif "figures" in ARGS
        convergence_figure()
        pattern_figure()
    else
        demos()
    end
end
