# Manufactured, forced, periodic problems on [0, 2π]^d, shared by every method
# script. Plain generic functions, so they also build symbolic expressions.
# `u` is the exact solution and `f` the source that makes it exact.

# u_t + u u_x = ν u_xx + f
const BURGERS = (
    name = "burgers1d", dim = 1, T = 1.0, ν = 0.1,
    u = (t, x) -> exp(sin(x - t)),
    f = (t, x) -> begin
        s, c = sin(x - t), cos(x - t)
        u = exp(s)
        -c * u + c * u^2 - 0.1 * (c^2 - s) * u
    end,
)

# u_t = ε² Δu + u - u³ + f
const ALLEN_CAHN = (
    name = "allencahn2d", dim = 2, T = 1.0, ν = 0.05,
    u = (t, x, y) -> exp(sin(x - t) + cos(y + t / 2)) / 4,
    f = (t, x, y) -> begin
        s1, c1 = sin(x - t), cos(x - t)
        s2, c2 = sin(y + t / 2), cos(y + t / 2)
        u = exp(s1 + c2) / 4
        (-c1 - s2 / 2) * u - 0.05 * ((c1^2 - s1) + (s2^2 - c2)) * u - u + u^3
    end,
)

# The same reaction-diffusion equation in 3D.
const REACTION_3D = (
    name = "reaction3d", dim = 3, T = 1.0, ν = 0.05,
    u = (t, x, y, z) -> exp(sin(x - t) + cos(y + t / 2) + sin(z + t / 3)) / 6,
    f = (t, x, y, z) -> begin
        s1, c1 = sin(x - t), cos(x - t)
        s2, c2 = sin(y + t / 2), cos(y + t / 2)
        s3, c3 = sin(z + t / 3), cos(z + t / 3)
        u = exp(s1 + c2 + s3) / 6
        (-c1 - s2 / 2 + c3 / 3) * u - 0.05 * ((c1^2 - s1) + (s2^2 - c2) + (c3^2 - s3)) * u - u + u^3
    end,
)

# u_t + u_x = 0 with a square wave. T is no multiple of the period or of a grid
# spacing, and the jumps (at SHIFT and SHIFT + π, plus T) lie on no node.
const SHIFT = 0.1234
const ADVECTION = (
    name = "square_advection", dim = 1, T = 1.2345, ν = 0.0,
    u = (t, x) -> ifelse(mod(x - t - SHIFT, 2π) < π, 1.0, -1.0),
    f = (t, x) -> 0.0,
)

# Unforced viscous Burgers from u0 = c + sin x: a front of width about 2ν forms at t = 1
# and drifts with speed c. Cole-Hopf as an integral with positive weights,
# u = c + ⟨sin y⟩ at y near x - ct, which has no cancellation at small ν.
const DRIFT = 0.7
function colehopf(t, x, ν)
    iszero(t) && return DRIFT + sin(x)
    ξ = x - DRIFT * t
    R = sqrt(4t * (1 + 40ν))
    step = min(sqrt(2ν * t), sqrt(2ν)) / 20
    ys = range(ξ - R, ξ + R; step)
    exponent(y) = -((ξ - y)^2 / 2t + 1 - cos(y)) / 2ν
    top = maximum(exponent, ys)
    num = den = 0.0
    for y in ys
        w = exp(exponent(y) - top)
        num += w * sin(y)
        den += w
    end
    return DRIFT + num / den
end
front(ν, name) = (; name, dim = 1, T = 2.0, ν, u = (t, x) -> colehopf(t, x, ν), f = (t, x) -> 0.0)
const BURGERS_FRONT = front(0.01, "burgers_front")

# u_t + a(x) u_x = 0 with a = 1/(1 + ε cos x), so that θ(x) = x + ε sin x grows at unit
# speed along characteristics; the initial data is a square wave.
const EPS_A = 0.5
θ(x) = x + EPS_A * sin(x)
coefficient(x) = 1 / (1 + EPS_A * cos(x))
const VARADV = (
    name = "varadvection", dim = 1, T = 2.0, ν = 0.0,
    u = (t, x) -> ifelse(mod(θ(x) - t - θ(SHIFT), 2π) < θ(SHIFT + π) - θ(SHIFT), 1.0, -1.0),
    f = (t, x) -> 0.0,
)

"Points farther than `width` from both jumps of `VARADV` at its final time."
function away_from_jumps(x; width = 0.2)
    jumps = map((SHIFT, SHIFT + π)) do s
        y = s
        for _ in 1:50
            y -= (θ(y) - θ(s) - VARADV.T) / (1 + EPS_A * cos(y))
        end
        y
    end
    return [all(j -> abs(rem(a - j, 2π, RoundNearest)) > width, jumps) for a in x]
end

# Exact values on nodes, cached: the Cole-Hopf quadrature must not count as setup time.
const EXACT_CACHE = Dict{Any, Any}()
exact_values(p, t, X...) = get!(() -> p.u.(t, X...), EXACT_CACHE, (p.name, p.ν, t, X...))

"Largest finite-difference residual of `u` in its equation at random points."
function residual(p; h = 1e-4, n = 100)
    worst = 0.0
    for i in 1:n
        t = 0.1 + 0.8 * mod(i * 0.618, 1)
        x = ntuple(d -> 2π * mod(i * (0.357 + 0.21d), 1), p.dim)
        u0 = p.u(t, x...)
        ut = (p.u(t + h, x...) - p.u(t - h, x...)) / 2h
        shift(d, s) = ntuple(e -> x[e] + (e == d) * s, p.dim)
        lap = sum(d -> (p.u(t, shift(d, h)...) - 2u0 + p.u(t, shift(d, -h)...)) / h^2, 1:p.dim)
        r = ut - p.ν * lap - p.f(t, x...)
        startswith(p.name, "burgers") && (r += u0 * (p.u(t, x[1] + h) - p.u(t, x[1] - h)) / 2h)
        p.name in ("allencahn2d", "reaction3d") && (r -= u0 - u0^3)
        worst = max(worst, abs(r))
    end
    return worst
end

for p in (BURGERS, ALLEN_CAHN, REACTION_3D)
    residual(p) < 1e-5 || error("$(p.name): the source does not match the solution, residual $(residual(p))")
end
# the front is narrow: smaller difference step
residual(BURGERS_FRONT; h = 1e-5) < 1e-3 || error("Cole-Hopf residual $(residual(BURGERS_FRONT; h = 1e-5))")

# VARADV against characteristics integrated numerically
let x = 0.9, h = VARADV.T / 2000
    y = x
    for _ in 1:2000
        k1 = coefficient(y)
        k2 = coefficient(y + h / 2 * k1)
        k3 = coefficient(y + h / 2 * k2)
        k4 = coefficient(y + h * k3)
        y += h / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    abs(θ(y) - θ(x) - VARADV.T) < 1e-10 || error("θ is not the travel time")
end
