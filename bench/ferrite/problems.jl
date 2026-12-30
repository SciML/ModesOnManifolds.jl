# Time-dependent and elliptic solves on a `SurfaceFEM`. Initial data and sources
# are functions of a point (x, y, z) or nodal vectors.
#
# Every solver runs a short warm-up first, so the reported times exclude
# compilation. `time = factor_time + step_time`; assembly is `fem.assembly_time`.
#
# A module, because Ferrite and SciML export names (`gradient`, `divergence`, ...)
# that collide with ModesOnManifoldsCore. Use as
#     include("bench/ferrite/problems.jl"); using .FerriteRef
# and set `BLAS.set_num_threads(1)` in the calling script.

module FerriteRef

export SurfaceFEM, assemble_surface, ndofs_fem, nodal, vertex_values, l2_error, sampler,
    solve_poisson, solve_heat, solve_allen_cahn, solve_gray_scott, solve_wave

using OrdinaryDiffEq, LinearSolve
include("fem.jl")

_result(fem, factor_time, step_time; kw...) =
    (; kw..., ndofs = ndofs_fem(fem), time = factor_time + step_time, factor_time, step_time)

_steps(T, dt) = (n = max(1, ceil(Int, T / dt - 1e-9)); (n, T / n))

"Solve `Δ_s u = f` with `∫u = 0` (sparse Cholesky, one unknown pinned)."
function solve_poisson(fem::SurfaceFEM, f)
    fh = nodal(fem, f)
    function run()
        b = -(fem.M * fh)      # K stands for -Δ_s
        m = fem.M * ones(length(b))
        # K is singular: the discrete load has to be orthogonal to constants
        b .-= m .* (sum(b) / sum(m))
        tf = @elapsed F = cholesky(Symmetric(fem.K[2:end, 2:end]))
        ts = @elapsed begin
            u = [0.0; F \ b[2:end]]
            u .-= dot(m, u) / sum(m)
        end
        return u, tf, ts
    end
    run()
    u, tf, ts = run()
    return _result(fem, tf, ts; u)
end

function _heat_cn(fem, u, κ, h, n)
    tf = @elapsed begin
        F = cholesky(Symmetric(fem.M + (h * κ / 2) * fem.K))
        B = fem.M - (h * κ / 2) * fem.K
    end
    ts = @elapsed for _ in 1:n
        u = F \ (B * u)
    end
    return u, tf, ts
end

function _heat_ode(fem, u, κ, T, alg, reltol, abstol)
    A = -κ * fem.K
    f = ODEFunction((du, u, p, t) -> mul!(du, A, u);
        mass_matrix = fem.M, jac_prototype = copy(A), jac = (J, u, p, t) -> copyto!(J, A))
    return solve(ODEProblem(f, u, (0.0, T)), alg; reltol, abstol, save_everystep = false)
end

"""
    solve_heat(fem, u0; κ = 1, T, dt, method = :cn, alg, reltol = 1e-6, abstol = 1e-9)

`u_t = κ Δ_s u`. `:cn` is Crank–Nicolson with step `dt` and one Cholesky
factorisation; `:ode` is an adaptive OrdinaryDiffEq mass-matrix solve (FBDF with
UMFPACK and the constant analytic Jacobian), where `dt` is ignored.
"""
function solve_heat(fem::SurfaceFEM, u0; κ = 1.0, T, dt = T / 100, method = :cn,
        alg = FBDF(linsolve = UMFPACKFactorization()), reltol = 1e-6, abstol = 1e-9)
    u = nodal(fem, u0)
    if method === :cn
        n, h = _steps(T, dt)
        _heat_cn(fem, u, κ, h, 2)
        uT, tf, ts = _heat_cn(fem, u, κ, h, n)
        return _result(fem, tf, ts; u = uT, nsteps = n)
    elseif method === :ode
        _heat_ode(fem, u, κ, T * 1e-3, alg, reltol, abstol)
        t = @elapsed sol = _heat_ode(fem, u, κ, T, alg, reltol, abstol)
        string(sol.retcode) == "Success" || error("ODE solve failed: $(sol.retcode)")
        # factorisations happen inside the integrator, so only the total is known
        return _result(fem, 0.0, t; u = sol.u[end], nsteps = sol.stats.naccept)
    end
    throw(ArgumentError("method must be :cn or :ode"))
end

# SBDF2 (semi-implicit BDF2), diffusion implicit and reaction explicit, started
# with one IMEX Euler step. Fields are the columns of `U`; `react` maps the field
# values at one node to a tuple of reaction rates (nodal interpolation of the
# nonlinearity, so each step costs one mass product and one solve per field).
function _sbdf2(fem, U, D, react, h, n)
    (; M, K) = fem
    nf = size(U, 2)
    rates!(R, U) = for i in axes(U, 1)
        r = react(ntuple(j -> U[i, j], Val(length(D)))...)
        for j in 1:nf
            R[i, j] = r[j]
        end
    end
    tf = @elapsed begin
        F1 = [cholesky(Symmetric(M / h + d * K)) for d in D]
        F = [cholesky(Symmetric((3 / 2h) * M + d * K)) for d in D]
    end
    ts = @elapsed begin
        Uold, R, Rold = copy(U), similar(U), similar(U)
        rates!(Rold, Uold)
        B = M * (Uold ./ h .+ Rold)
        U = similar(U)
        for j in 1:nf
            U[:, j] = F1[j] \ B[:, j]
        end
        W = similar(U)
        for _ in 2:n
            rates!(R, U)
            W .= (4 .* U .- Uold) ./ 2h .+ 2 .* R .- Rold
            mul!(B, M, W)
            Uold .= U
            Rold, R = R, Rold
            for j in 1:nf
                U[:, j] = F[j] \ B[:, j]
            end
        end
    end
    return U, tf, ts
end

function _semilinear(fem, U0, D, react, T, dt)
    n, h = _steps(T, dt)
    _sbdf2(fem, U0, D, react, h, 3)
    U, tf, ts = _sbdf2(fem, U0, D, react, h, n)
    all(isfinite, U) || error("solution blew up; reduce dt")
    return U, tf, ts, n
end

"`u_t = ε² Δ_s u + u - u³`, SBDF2 with step `dt`."
function solve_allen_cahn(fem::SurfaceFEM, u0; ε, T, dt)
    react(u) = (u - u^3,)
    U, tf, ts, n = _semilinear(fem, reshape(nodal(fem, u0), :, 1), (ε^2,), react, T, dt)
    return _result(fem, tf, ts; u = U[:, 1], nsteps = n)
end

"Gray–Scott with SBDF2. `ndofs` counts one field; there are two."
function solve_gray_scott(fem::SurfaceFEM, u0, v0; Du, Dv, F, k, T, dt)
    react(u, v) = (-u * v^2 + F * (1 - u), u * v^2 - (F + k) * v)
    U, tf, ts, n = _semilinear(fem, hcat(nodal(fem, u0), nodal(fem, v0)), (Du, Dv), react, T, dt)
    return _result(fem, tf, ts; u = U[:, 1], v = U[:, 2], nsteps = n)
end

function _newmark(fem, u, v, c, h, n)
    (; M, K) = fem
    tf = @elapsed begin
        FM = cholesky(Symmetric(M))
        F = cholesky(Symmetric(M + (h^2 * c^2 / 4) * K))
    end
    ts = @elapsed begin
        u, v = copy(u), copy(v)
        a = FM \ (-c^2 .* (K * u))
        for _ in 1:n
            u .+= h .* v .+ (h^2 / 4) .* a
            anew = F \ (-c^2 .* (K * u))
            u .+= (h^2 / 4) .* anew
            v .+= (h / 2) .* (a .+ anew)
            a = anew
        end
    end
    return u, v, tf, ts
end

function _leapfrog(fem, u, v, c, h, n)
    K = fem.K
    tf = @elapsed begin
        Ml = vec(sum(fem.M; dims = 2))
        # power iteration for the CFL limit h c sqrt(λmax) < 2
        x = Float64.(isodd.(eachindex(Ml)))
        λ = 0.0
        for _ in 1:50
            y = (K * x) ./ Ml
            λ = norm(y) / norm(x)
            x = y ./ norm(y)
        end
        h * c * sqrt(λ) < 2 || error("leapfrog is unstable: dt must be below $(2 / (c * sqrt(λ)))")
    end
    ts = @elapsed begin
        u, v = copy(u), copy(v)
        a = -c^2 .* (K * u) ./ Ml
        for _ in 1:n
            v .+= (h / 2) .* a
            u .+= h .* v
            mul!(a, K, u)
            a .*= -c^2 ./ Ml
            v .+= (h / 2) .* a
        end
    end
    return u, v, tf, ts
end

"""
    solve_wave(fem, u0, v0; c = 1, T, dt, scheme = :newmark)

`u_tt = c² Δ_s u`. `:newmark` is average acceleration (β = 1/4, γ = 1/2) with the
consistent mass matrix, unconditionally stable and energy conserving.
`:leapfrog` is explicit velocity Verlet with row-sum lumped mass, P1 only
(row-sum lumping gives zero vertex masses on quadratic triangles).
"""
function solve_wave(fem::SurfaceFEM, u0, v0 = zeros(ndofs_fem(fem)); c = 1.0, T, dt, scheme = :newmark)
    scheme in (:newmark, :leapfrog) || throw(ArgumentError("scheme must be :newmark or :leapfrog"))
    scheme === :leapfrog && fem.order != 1 && throw(ArgumentError(":leapfrog needs order = 1"))
    step = scheme === :newmark ? _newmark : _leapfrog
    n, h = _steps(T, dt)
    u, v = nodal(fem, u0), nodal(fem, v0)
    step(fem, u, v, c, h, 2)
    uT, vT, tf, ts = step(fem, u, v, c, h, n)
    all(isfinite, uT) || error("solution blew up; reduce dt")
    return _result(fem, tf, ts; u = uT, v = vT, nsteps = n)
end

end # module
