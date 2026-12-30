# The problems of the sphere comparison, their reference values at common sample
# points, and nothing solver-specific.

# Fibonacci lattice: near-uniform points with equal weights, aligned with neither grid.
function fibonacci_sphere(n)
    golden = π * (3 - sqrt(5))
    return [(z = 1 - (2k - 1) / n; r = sqrt(1 - z^2); (r * cos(golden * k), r * sin(golden * k), z)) for k in 1:n]
end

const POINTS = fibonacci_sphere(20_000)

# Gaussian bump exp(-|x - x0|²/σ²) = exp(-κ(1 - x⋅x0)), κ = 2/σ², zonal about x0.
const X0 = (0.48, -0.6, 0.64)
const SIGMA = 0.1
const LMAX_BUMP = 250
bump(p) = exp(-2 / SIGMA^2 * (1 - (p[1] * X0[1] + p[2] * X0[2] + p[3] * X0[3])))

function legendre_coefficients()
    μ, w = HL.gausslegendre(2000)
    c = zeros(LMAX_BUMP + 1)
    for (m, wm) in zip(μ, w)
        f = exp(-2 / SIGMA^2 * (1 - m))
        previous, current = 0.0, 1.0
        for l in 0:LMAX_BUMP
            c[l + 1] += (2l + 1) / 2 * wm * f * current
            previous, current = current, ((2l + 1) * m * current - l * previous) / (l + 1)
        end
    end
    return c
end

"`Σ c_l g(l) P_l(x⋅x0)` at every point."
function zonal_series(c, g, points)
    a = [c[l + 1] * g(l) for l in 0:LMAX_BUMP]
    return map(points) do p
        m = p[1] * X0[1] + p[2] * X0[2] + p[3] * X0[3]
        previous, current, total = 0.0, 1.0, 0.0
        for l in 0:LMAX_BUMP
            total += a[l + 1] * current
            previous, current = current, ((2l + 1) * m * current - l * previous) / (l + 1)
        end
        total
    end
end

harmonic(p) = p[1] * p[2]

const AC_EPS = 0.1
allen_cahn_u0((x, y, z)) = 0.1 + 0.5 * sin(3x + 0.5) * cos(2y - 0.3) + 0.4 * z * sin(2x + 3y)

const GS = (Du = 2e-3, Dv = 1e-3, F = 0.06, k = 0.062)
spot(p) = exp(-8 * sum(abs2, p .- (0.48, -0.6, 0.64)))
gs_u0(p) = 1 - 0.5spot(p)
gs_v0(p) = 0.25spot(p)

# Manufactured solutions: an analytic u*(x, t) and the source S = ∂t u* - DΔu* - N(u*)
# that makes it exact. With μ = x⋅a, a zonal f(μ) has Δf = (1 - μ²) f″ - 2μ f′.

# Allen–Cahn: a front of width w in μ whose position oscillates.
const AC_W = 0.15
const AC_A = (0.48, -0.6, 0.64)
ac_mms(p, t) = tanh((sum(p .* AC_A) - 0.3sin(2t)) / AC_W)
function ac_source(p, t)
    μ = sum(p .* AC_A)
    u = ac_mms(p, t)
    s = 1 - u^2
    ut = -s * 0.6cos(2t) / AC_W
    Δu = (1 - μ^2) * (-2u * s / AC_W^2) - 2μ * s / AC_W
    return ut - AC_EPS^2 * Δu - (u - u^3)
end

# Gray–Scott: a spot exp(κ(μ - 1)) whose centre circles the sphere.
const GS_KAPPA = 16.0
const GS_OMEGA = 0.1
centre(t) = (0.8cos(GS_OMEGA * t), 0.8sin(GS_OMEGA * t), 0.6)
function gs_bump(p, t)
    μ = sum(p .* centre(t))
    g = exp(GS_KAPPA * (μ - 1))
    da = (-0.8GS_OMEGA * sin(GS_OMEGA * t), 0.8GS_OMEGA * cos(GS_OMEGA * t), 0.0)
    return g, GS_KAPPA * g * sum(p .* da), ((1 - μ^2) * GS_KAPPA^2 - 2μ * GS_KAPPA) * g
end
gs_mms_u(p, t) = 1 - 0.5gs_bump(p, t)[1]
gs_mms_v(p, t) = 0.25gs_bump(p, t)[1]
function gs_source_u(p, t)
    g, gt, Δg = gs_bump(p, t)
    u, v = 1 - 0.5g, 0.25g
    return -0.5gt + 0.5GS.Du * Δg - (-u * v^2 + GS.F * (1 - u))
end
function gs_source_v(p, t)
    g, gt, Δg = gs_bump(p, t)
    u, v = 1 - 0.5g, 0.25g
    return 0.25gt - 0.25GS.Dv * Δg - (u * v^2 - (GS.F + GS.k) * v)
end

"All cases of one problem. `exact === nothing` means a numerical reference is needed."
function cases(problem)
    if problem in ("poisson", "heat", "wave")
        c = legendre_coefficients()
        mismatch = maximum(abs, zonal_series(c, l -> 1.0, POINTS) - bump.(POINTS))
        println("bump series at t = 0: max error ", mismatch, ", last coefficient ", c[end])
        mismatch < 1e-12 || error("bump reference does not reproduce the bump")
        λ(l) = l * (l + 1)
    end
    if problem == "poisson"
        # -Δu = f; only the zero-mean part of f is solvable
        return [
            (case = "harmonic", kind = :poisson, T = 0.0, f = harmonic, exact = harmonic.(POINTS) ./ 6),
            (case = "bump", kind = :poisson, T = 0.0, f = bump,
                exact = zonal_series(c, l -> l == 0 ? 0.0 : 1 / λ(l), POINTS)),
        ]
    elseif problem == "heat"
        T = SIGMA^2 / 4
        return [
            (case = "harmonic", kind = :heat, T = 0.1, u0 = harmonic, exact = exp(-0.6) .* harmonic.(POINTS)),
            (case = "bump", kind = :heat, T = T, u0 = bump, exact = zonal_series(c, l -> exp(-λ(l) * T), POINTS)),
        ]
    elseif problem == "wave"
        return [
            (case = "harmonic", kind = :wave, T = 1.0, u0 = harmonic, exact = cos(sqrt(6)) .* harmonic.(POINTS)),
            (case = "bump", kind = :wave, T = 0.5, u0 = bump,
                exact = zonal_series(c, l -> cos(sqrt(λ(l)) * 0.5), POINTS)),
        ]
    elseif problem == "allen_cahn"
        return [(case = "smooth", kind = :reaction, T = 2.0, u0 = (allen_cahn_u0,), D = (AC_EPS^2,),
            react = u -> (u - u^3,), oversample = 2, exact = nothing)]
    elseif problem == "gray_scott"
        react(u, v) = (-u * v^2 + GS.F * (1 - u), u * v^2 - (GS.F + GS.k) * v)
        return [(case = "spot", kind = :reaction, T = 100.0, u0 = (gs_u0, gs_v0), D = (GS.Du, GS.Dv),
            react = react, oversample = 2, exact = nothing)]
    elseif problem == "allen_cahn_mms"
        return [(case = "manufactured", kind = :reaction, T = 2.0, u0 = (p -> ac_mms(p, 0.0),), D = (AC_EPS^2,),
            react = u -> (u - u^3,), source = (ac_source,), oversample = 2, exact = ac_mms.(POINTS, 2.0))]
    elseif problem == "gray_scott_mms"
        react_mms(u, v) = (-u * v^2 + GS.F * (1 - u), u * v^2 - (GS.F + GS.k) * v)
        return [(case = "manufactured", kind = :reaction, T = 20.0,
            u0 = (p -> gs_mms_u(p, 0.0), p -> gs_mms_v(p, 0.0)), D = (GS.Du, GS.Dv), react = react_mms,
            source = (gs_source_u, gs_source_v), oversample = 2, exact = gs_mms_v.(POINTS, 20.0))]
    end
    error("unknown problem $problem")
end

"Relative RMS over the equal-weight sample points."
relative_error(values, exact) = norm(values - exact) / norm(exact)
