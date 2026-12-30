# Reference finite differences, written out here because the MethodOfLines setups
# tried do not get these under-resolved jumps and fronts right at these sizes:
# WENO5 (Jiang-Shu) fluxes, conservative with Lax-Friedrichs splitting for Burgers, 4th-order centred
# diffusion, and three-stage SSP Runge-Kutta. First-order upwind for comparison.
#   julia -t 4 --project=bench/wpd/ferrite bench/wpd/fd/run.jl [front|varadv]...
include(joinpath(@__DIR__, "..", "common.jl"))

# value at i+1/2 from the five values biased to the left of the interface
function weno5(a, b, c, d, e)
    β1 = 13 / 12 * (a - 2b + c)^2 + (a - 4b + 3c)^2 / 4
    β2 = 13 / 12 * (b - 2c + d)^2 + (b - d)^2 / 4
    β3 = 13 / 12 * (c - 2d + e)^2 + (3c - 4d + e)^2 / 4
    w1, w2, w3 = 0.1 / (1e-6 + β1)^2, 0.6 / (1e-6 + β2)^2, 0.3 / (1e-6 + β3)^2
    return (w1 * (2a - 7b + 11c) + w2 * (-b + 5c + 2d) + w3 * (2c + 5d - e)) / 6(w1 + w2 + w3)
end

function burgers!(du, u, F, h, ν, ::Val{order}) where {order}
    n = length(u)
    α = maximum(abs, u)
    plus(i) = (v = u[mod1(i, n)]; (v^2 / 2 + α * v) / 2)
    minus(i) = (v = u[mod1(i, n)]; (v^2 / 2 - α * v) / 2)
    @inbounds for i in 1:n
        F[i] = order == 1 ? plus(i) + minus(i + 1) :
            weno5(plus(i - 2), plus(i - 1), plus(i), plus(i + 1), plus(i + 2)) +
            weno5(minus(i + 3), minus(i + 2), minus(i + 1), minus(i), minus(i - 1))
    end
    at(i) = @inbounds u[mod1(i, n)]
    @inbounds for i in 1:n
        lap = order == 1 ? (at(i - 1) - 2u[i] + at(i + 1)) / h^2 :
            (-at(i - 2) + 16at(i - 1) - 30u[i] + 16at(i + 1) - at(i + 2)) / 12h^2
        du[i] = -(F[i] - F[mod1(i - 1, n)]) / h + ν * lap
    end
end

# u_t = -a u_x with a > 0: upwind from the left
function advect!(du, u, F, h, a, ::Val{order}) where {order}
    n = length(u)
    at(i) = @inbounds u[mod1(i, n)]
    @inbounds for i in 1:n
        F[i] = order == 1 ? u[i] : weno5(at(i - 2), at(i - 1), u[i], at(i + 1), at(i + 2))
    end
    @inbounds for i in 1:n
        du[i] = -a[i] * (F[i] - F[mod1(i - 1, n)]) / h
    end
end

function fd(p, n, nsteps, order)
    return function ()
        h = 2π / n
        x = collect(range(0; step = h, length = n))
        u0 = exact_values(p, 0.0, x)
        exact = exact_values(p, p.T, x)
        F = similar(u0)
        rhs! = if p === VARADV
            a = coefficient.(x)
            (du, u) -> advect!(du, u, F, h, a, order)
        else
            (du, u) -> burgers!(du, u, F, h, p.ν, order)
        end
        dt = p.T / nsteps
        run = () -> begin
            u, v, k = copy(u0), similar(u0), similar(u0)
            for _ in 1:nsteps
                rhs!(k, u); @. v = u + dt * k
                rhs!(k, v); @. v = 3 / 4 * u + (v + dt * k) / 4
                rhs!(k, v); @. u = u / 3 + 2 / 3 * (v + dt * k)
                isfinite(u[1]) || return fill(Inf, n)
            end
            u
        end
        p === VARADV && return run, exact, away_from_jumps(x)
        return run, exact
    end
end

const SIZES = [32, 64, 128, 256, 512, 1024, 2048, 4096]
for name in (isempty(ARGS) ? ["front", "varadv"] : ARGS)
    p = Dict("front" => BURGERS_FRONT, "varadv" => VARADV)[name]
    empty!(RECORDS)
    empty!(SKIPPED)
    for (method, order) in (("fd-weno5-ref", Val(5)), ("fd-upwind1-ref", Val(1)))
        for n in SIZES
            base = (; method, problem = p.name, n, unknowns = n, solver = "SSPRK3 fixed step")
            r = sweep_time(s -> fd(p, n, s, order), [2^k for k in 4:15]; key = :nsteps, base)
            save("$(p.name)_fd", (; reference = "plain Julia in bench/wpd/fd/run.jl"))
            (r !== nothing && r.solve_min > BUDGET / 2) && break
        end
    end
end
