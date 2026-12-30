# Both solvers behind one shape: `prepare()` does the one-off setup and returns
# `run()`, which goes from nodal initial data to nodal solution. Error is measured
# on `sample(solution)`, the last field at POINTS.

## Spectral

function spectral(case, L; nsteps = 1, threaded)
    oversample = get(case, :oversample, 1)
    x = [p[1] for p in POINTS]
    y = [p[2] for p in POINTS]
    z = [p[3] for p in POINTS]
    p0 = HL.plan(HL.SphereDomain(L; oversample); threaded = false)
    grid = HL.cartesian_nodes(p0)
    on_grid(f) = broadcast((a, b, c) -> f((a, b, c)), grid...)
    last_field = Ref{Any}()
    prepare = if case.kind === :poisson
        f = on_grid(case.f)
        rhs = -(f .- HL.integrate(p0, f) / 4π)
        () -> begin
            p = HL.plan(HL.SphereDomain(L; oversample); threaded)
            last_field[] = p
            () -> (HL.solve_poisson(p, rhs),)
        end
    else
        U0, symbol, nonlinear! = if case.kind === :heat
            (on_grid(case.u0),), (λ, ds, q) -> (λ,), nothing
        elseif case.kind === :wave
            (on_grid(case.u0), zero(grid[1])), (λ, ds, q) -> ((0, 1), (λ, 0)), nothing
        else
            D, react, source = case.D, case.react, get(case, :source, nothing)
            points = tuple.(grid...)
            function nl!(dU, U, ctx, q, t)
                if length(U) == 1
                    dU[1] .= first.(react.(U[1]))
                else
                    dU[1] .= first.(react.(U[1], U[2]))
                    dU[2] .= last.(react.(U[1], U[2]))
                end
                source === nothing || foreach((d, s) -> d .+= s.(points, t), dU, source)
            end
            map(on_grid, case.u0), (λ, ds, q) -> map(d -> d .* λ, D), nl!
        end
        h = case.T / nsteps
        () -> begin
            p = HL.plan(HL.SphereDomain(L; oversample); threaded)
            last_field[] = p
            prob = HL.SpectralProblem(p, length(U0); symbol, nonlinear!)
            stepper = HL.ETDStepper(prob, h)
            () -> begin
                u = HL.to_coefficients(p, U0)
                for k in 0:(nsteps - 1)
                    HL.step!(stepper, u, k * h)
                end
                HL.to_grid(p, u)
            end
        end
    end
    # the wave solution is the first field, Gray–Scott is judged on v
    pick = case.kind === :wave ? first : last
    sample(U) = HL.evaluate(last_field[], HL.analyze(last_field[], pick(U)), x, y, z)
    return (; prepare, sample, unknowns = (L + 1)^2, base_setup = (0.0, 0.0))
end

## Ferrite

# u⁺ = R(hA)u with R the (2,2) Padé approximant of exp (two-stage Gauss, order 4):
# R(z) = 1 + 2 Re[a / (z - r)] on real data, r = 3 + i√3, so one complex
# factorisation and one complex solve per step.
const PADE_R = 3 + im * sqrt(3)
const PADE_A = 12 * PADE_R / (PADE_R - conj(PADE_R))

function fem_heat(fem, scheme, h, n)
    (; M, K) = fem
    if scheme === :cn
        F = cholesky(Symmetric(M + (h / 2) * K))
        B = M - (h / 2) * K
        return u0 -> (u = u0; for _ in 1:n
                u = F \ (B * u)
            end; u)
    end
    F = lu(-(h * K + PADE_R * M))
    return u0 -> (u = copy(u0); for _ in 1:n
            w = F \ complex(M * u)
            u .+= 2 .* real.(PADE_A .* w)
        end; u)
end

function fem_wave(fem, scheme, h, n)
    (; M, K) = fem
    if scheme === :newmark
        FM = cholesky(Symmetric(M))
        F = cholesky(Symmetric(M + (h^2 / 4) * K))
        return u0 -> begin
            u, v = copy(u0), zero(u0)
            a = FM \ (-(K * u))
            for _ in 1:n
                u .+= h .* v .+ (h^2 / 4) .* a
                new = F \ (-(K * u))
                u .+= (h^2 / 4) .* new
                v .+= (h / 2) .* (a .+ new)
                a = new
            end
            u
        end
    end
    F = lu(h^2 * K + PADE_R^2 * M)
    return u0 -> begin
        u, v = copy(u0), zero(u0)
        for _ in 1:n
            w1 = F \ complex(-(M * (h .* v .+ PADE_R .* u)))
            w2 = (u .+ PADE_R .* w1) ./ h
            u .+= 2 .* real.(PADE_A .* w1)
            v .+= 2 .* real.(PADE_A .* w2)
        end
        u
    end
end

function rates!(R, U, react)
    for i in axes(U, 1)
        r = size(U, 2) == 1 ? react(U[i, 1]) : react(U[i, 1], U[i, 2])
        for j in axes(U, 2)
            R[i, j] = r[j]
        end
    end
    return R
end

solve_columns(F, B) = stack([F[j] \ B[:, j] for j in eachindex(F)])

# A manufactured source is known in advance, so it is taken implicitly, at the new time.
add_source!(W, ::Nothing, t) = W
add_source!(W, source, t) = (W .+= source(t))

# SBDF2 (IMEX Euler first step); returns the states after every `every` steps.
function sbdf2(M, F1, F2, react, source, U, h, n; every = n)
    saved = typeof(U)[]
    Uold, R = copy(U), similar(U)
    Rold = rates!(similar(U), U, react)
    U = solve_columns(F1, M * add_source!(Uold ./ h .+ Rold, source, h))
    every == 1 && push!(saved, U)
    for k in 2:n
        rates!(R, U, react)
        B = M * add_source!((4 .* U .- Uold) ./ 2h .+ 2 .* R .- Rold, source, k * h)
        Uold, Rold, R = U, R, Rold
        U = solve_columns(F2, B)
        k % every == 0 && push!(saved, U)
    end
    return saved
end

const STARTUP = 8 # substeps per step of the Richardson-extrapolated SBDF4 start

function fem_reaction(fem, scheme, D, react, source, h, n)
    (; M, K) = fem
    factor(α) = [cholesky(Symmetric(α * M + d * K)) for d in D]
    if scheme === :sbdf2
        F1, F2 = factor(1 / h), factor(3 / 2h)
        return U0 -> only(sbdf2(M, F1, F2, react, source, U0, h, n))
    end
    start = map((STARTUP ÷ 2, STARTUP)) do m
        (m, factor(m / h), factor(3m / 2h))
    end
    F4 = factor(25 / 12h)
    return U0 -> begin
        coarse, fine = map(start) do (m, F1, F2)
            sbdf2(M, F1, F2, react, source, U0, h / m, 3m; every = m)
        end
        U = [[U0]; [(4 .* f .- c) ./ 3 for (c, f) in zip(coarse, fine)]]
        N = [rates!(similar(u), u, react) for u in U]
        for k in 4:n
            B = M * add_source!((4 .* U[4] .- 3 .* U[3] .+ (4 / 3) .* U[2] .- U[1] ./ 4) ./ h .+
                                4 .* N[4] .- 6 .* N[3] .+ 4 .* N[2] .- N[1], source, k * h)
            new, buffer = solve_columns(F4, B), N[1]
            U = [U[2], U[3], U[4], new]
            N = [N[2], N[3], N[4], rates!(buffer, new, react)]
        end
        U[end]
    end
end

function ferrite(case, fem, S; scheme, nsteps = 1, tol = 0.0)
    h = case.T / nsteps
    at(f) = FR.nodal(fem, f)
    prepare = if case.kind === :poisson
        f = at(case.f)
        () -> begin
            F = cholesky(Symmetric(fem.K[2:end, 2:end]))
            m = fem.M * ones(length(f))
            () -> begin
                b = fem.M * f
                b .-= m .* (sum(b) / sum(m))
                u = [0.0; F \ b[2:end]]
                u .-= dot(m, u) / sum(m)
            end
        end
    elseif scheme === :fbdf
        u0 = at(case.u0)
        # factorisations happen inside the integrator and are part of the solve time
        () -> () -> FR._heat_ode(fem, u0, 1.0, case.T, FR.FBDF(linsolve = FR.UMFPACKFactorization()), tol, tol / 100).u[end]
    elseif case.kind === :reaction
        U0 = stack(map(at, case.u0))
        source = get(case, :source, nothing)
        forcing = source === nothing ? nothing : t -> stack([s.(fem.coords, t) for s in source])
        () -> begin
            run = fem_reaction(fem, scheme, case.D, case.react, forcing, h, nsteps)
            () -> run(U0)
        end
    else
        u0 = at(case.u0)
        advance = case.kind === :heat ? fem_heat : fem_wave
        () -> begin
            run = advance(fem, scheme, h, nsteps)
            () -> run(u0)
        end
    end
    sample(U) = S * U[:, end]
    return (; prepare, sample, unknowns = FR.ndofs_fem(fem), base_setup = fem.assembly_time)
end
