# Surface operators on a closed surface given as a smooth embedding X of the
# model domain (unit sphere or 2D torus) in R^3, sampled on the plan's grid.
# Written against interface.jl. G_ij = ∂_i X · ∂_j X in the plan's orthonormal
# frame, ρ = sqrt(det G), and
#
#     Δ_g u = (1/ρ) div_0(ρ G^-1 ∇_0 u),      = (1/ρ) Δ_0 u  if G = ρ I.
#
# Pointwise operators return grid values. The linear solves use the symmetric
# weak form instead: stiffness K = -div_0(ρ G^-1 ∇_0 ·) and mass
# M = analyze ∘ ρ ∘ synthesize, both acting on coefficients.

using LinearAlgebra: LinearAlgebra

export ParametricSurface, area_factor, surface_area, surface_integrate, surface_mean
export surface_laplacian, surface_gradient, surface_divergence, conformality_defect
export surface_poisson, surface_problem, surface_imex, surface_second_order, reference_coefficient
export radial_embedding, mobius_points, mobius_embedding

struct ParametricSurface{P<:AbstractSpectralPlan,A,T}
    plan::P
    positions::NTuple{3,A}
    tangents::NTuple{2,NTuple{3,A}}
    normal::NTuple{3,A}            # E1 × E2 / ρ
    area_factor::A
    inverse_metric::NTuple{3,A}    # G^-1: (11, 12, 22)
    conformal::Bool
    defect::T
    bounds::Tuple{T,T}             # smallest and largest eigenvalue of G^-1 over the grid
end

_dot3(a, b) = a[1] .* b[1] .+ a[2] .* b[2] .+ a[3] .* b[3]
_cross(a, b) = (a[2] .* b[3] .- a[3] .* b[2], a[3] .* b[1] .- a[1] .* b[3], a[1] .* b[2] .- a[2] .* b[1])

"""
    ParametricSurface(plan, X, Y, Z; conformal_tol = sqrt(eps))

The surface with points `(X, Y, Z)` at the nodes of `plan`. The embedding is
differentiated spectrally, so it must be smooth and resolved by the plan, and is
converted to the plan's backend and element type. The
conformal formula `Δ_g = Δ_0 / ρ` is used when `conformality_defect <=
conformal_tol`; `Inf` forces it (for an approximately conformal map) and `-1`
forces the general one.
"""
function ParametricSurface(p::AbstractSpectralPlan, X, Y, Z; conformal_tol = nothing)
    positions = map(u -> copyto!(similar(laplacian_eigenvalues(p), gridsize(p)), u), (X, Y, Z))
    derivatives = map(u -> gradient(p, analyze(p, u)), positions)
    length(derivatives[1]) == 2 || throw(ArgumentError("a surface needs a two-dimensional model domain"))
    E1, E2 = map(d -> d[1], derivatives), map(d -> d[2], derivatives)
    cross = _cross(E1, E2)
    ρ = sqrt.(_dot3(cross, cross))
    minimum(ρ) > 0 || throw(ArgumentError("the embedding is degenerate at some grid point"))
    T = eltype(ρ)
    G11, G12, G22 = _dot3(E1, E1), _dot3(E1, E2), _dot3(E2, E2)
    defect = maximum(max.(abs.(G11 .- ρ), abs.(G22 .- ρ), abs.(G12)) ./ ρ)
    inverse = (G22 ./ ρ .^ 2, .-G12 ./ ρ .^ 2, G11 ./ ρ .^ 2)
    mid = (inverse[1] .+ inverse[3]) ./ 2
    radius = sqrt.(((inverse[1] .- inverse[3]) ./ 2) .^ 2 .+ inverse[2] .^ 2)
    conformal = defect <= something(conformal_tol, sqrt(eps(T)))
    bounds = conformal ? (1 / maximum(ρ), 1 / minimum(ρ)) : (minimum(mid .- radius), maximum(mid .+ radius))
    return ParametricSurface(p, positions, (E1, E2), map(c -> c ./ ρ, cross), ρ, inverse,
        conformal, T(defect), T.(bounds))
end

"`area_factor(S)`: grid array `ρ`, the area of the surface per unit area of the model domain."
area_factor(S::ParametricSurface) = S.area_factor
"`conformality_defect(S)`: largest entry of `|G - ρI| / ρ` over the grid, zero for a conformal embedding."
conformality_defect(S::ParametricSurface) = S.defect
"`surface_integrate(S, u)`: ∫ u ρ dA_0 of the grid field `u`."
surface_integrate(S::ParametricSurface, u) = integrate(S.plan, u .* S.area_factor)
"`surface_area(S)`: area of the surface."
surface_area(S::ParametricSurface) = integrate(S.plan, S.area_factor)
"`surface_mean(S, u)`: mean of the grid field `u` over the surface."
surface_mean(S::ParametricSurface, u) = surface_integrate(S, u) / surface_area(S)

# ρ G^-1 applied to a model-frame vector (g1, g2).
function _flux(S, g1, g2)
    ρ, (i11, i12, i22) = S.area_factor, S.inverse_metric
    return ρ .* (i11 .* g1 .+ i12 .* g2), ρ .* (i12 .* g1 .+ i22 .* g2)
end

# Coefficients of div_0(ρ G^-1 ∇_0 u).
function _flux_divergence(S, a)
    S.conformal && return laplacian(S.plan, a)
    return divergence(S.plan, _flux(S, gradient(S.plan, a)...))
end

_stiffness(S, a) = .-_flux_divergence(S, a)
_mass(S, a) = analyze(S.plan, S.area_factor .* synthesize(S.plan, a))

"`surface_laplacian(S, a)`: grid values of Δ_g u for the field with coefficients `a`."
surface_laplacian(S::ParametricSurface, a) =
    synthesize(S.plan, _flux_divergence(S, a)) ./ S.area_factor

"`surface_gradient(S, a)`: the tangent vector ∇_g u as three grid arrays of R^3 components."
function surface_gradient(S::ParametricSurface, a)
    g1, g2 = gradient(S.plan, a)
    i11, i12, i22 = S.inverse_metric
    w1, w2 = i11 .* g1 .+ i12 .* g2, i12 .* g1 .+ i22 .* g2
    E1, E2 = S.tangents
    return map((e1, e2) -> e1 .* w1 .+ e2 .* w2, E1, E2)
end

"`surface_divergence(S, V)`: grid values of div_g of the tangential part of `V`, three grid arrays."
function surface_divergence(S::ParametricSurface, V::NTuple{3,AbstractArray})
    E1, E2 = S.tangents
    flux = _flux(S, _dot3(E1, V), _dot3(E2, V))
    return synthesize(S.plan, divergence(S.plan, flux)) ./ S.area_factor
end

# Inner product of real fields from their half-spectra: modes that stand for a
# conjugate pair count twice.
function _mode_weights(p::SpherePlan)
    λ = laplacian_eigenvalues(p)
    m = copyto!(similar(λ, Int, (1, size(λ, 2))), collect(permutedims(1:size(λ, 2))))
    return ifelse.(m .== 1, one(eltype(λ)), 2 * one(eltype(λ))) .* one.(λ)
end

function _mode_weights(p::TorusPlan)
    λ = laplacian_eigenvalues(p)
    n1, m1 = gridsize(p)[1], size(λ, 1)
    k = copyto!(similar(λ, Int, (m1,)), collect(1:m1))
    single = (k .== 1) .| (iseven(n1) .& (k .== m1))
    return ifelse.(single, one(eltype(λ)), 2 * one(eltype(λ))) .* one.(λ)
end

_inner(w, x, y) = sum(w .* real.(conj.(x) .* y))

# Modes on which the stiffness operator is not identically zero.
_resolved(p::SpherePlan) = laplacian_eigenvalues(p) .!= 0
_resolved(p::TorusPlan) = reduce((x, y) -> x .| y, map(s -> s .!= 0, values(derivative_symbols(p))))

_solve_tolerance(S) = sqrt(eps(typeof(S.defect)))^(3 // 2)

# Preconditioned conjugate gradients for a self-adjoint positive operator, with
# the preconditioner r -> r ./ d (zero where d == 0). Overwrites x.
function _pcg!(x, apply, b, d, w; rtol, maxiter)
    precondition(r) = ifelse.(d .== 0, zero(eltype(r)), r ./ d)
    r = b .- apply(x)
    z = precondition(r)
    s = copy(z)
    rz = _inner(w, r, z)
    target = rtol * sqrt(_inner(w, b, b))
    for k in 0:maxiter
        sqrt(_inner(w, r, r)) <= target && return k
        k == maxiter && break
        q = apply(s)
        α = rz / _inner(w, s, q)
        x .+= α .* s
        r .-= α .* q
        z = precondition(r)
        rz, previous = _inner(w, r, z), rz
        s .= z .+ (rz / previous) .* s
    end
    @warn "conjugate gradients did not converge" maxiter residual = sqrt(_inner(w, r, r)) target
    return maxiter
end

# Coefficient of Δ_0 that best represents ρ G^-1, for preconditioning.
function _flux_scale(S)
    S.conformal && return one(S.defect)
    ρ, (i11, _, i22) = S.area_factor, S.inverse_metric
    return sum(ρ .* (i11 .+ i22)) / (2 * length(ρ))
end

# Solves K a = b over the resolved modes, from the starting value in `a`.
function _solve_stiffness!(a, S, b; rtol, maxiter)
    p = S.plan
    resolved = _resolved(p)
    restrict(x) = ifelse.(resolved, x, zero(eltype(x)))
    d = .-_flux_scale(S) .* laplacian_eigenvalues(p)
    return _pcg!(a, x -> restrict(_stiffness(S, x)), restrict(b), d, _mode_weights(p); rtol, maxiter)
end

"""
    surface_poisson(S, f; rtol, maxiter = 500) -> (; u, iterations)

Solve `Δ_g u = f` with zero surface mean. The surface mean of `f` has no
solution and is dropped, with a warning if it is not negligible. Direct when the
surface is conformal (`iterations = 0`), otherwise conjugate gradients
preconditioned by the model Laplacian.
"""
function surface_poisson(S::ParametricSurface, f; rtol = _solve_tolerance(S), maxiter = 500)
    p = S.plan
    mean = surface_mean(S, f)
    _warn_mean("surface_poisson: right-hand side", mean, f)
    λ = laplacian_eigenvalues(p)
    b = analyze(p, S.area_factor .* (mean .- f))      # of the positive operator -Δ_g
    a = ifelse.(_resolved(p) .& (λ .!= 0), b ./ (.-_flux_scale(S) .* λ), zero(eltype(b)))
    iterations = S.conformal ? 0 : _solve_stiffness!(a, S, b; rtol, maxiter)
    u = synthesize(p, a)
    u .-= surface_mean(S, u)
    return (; u, iterations)
end

"""
    reference_coefficient(S)

Default coefficient `c` of the model Laplacian `c Δ_0` that `surface_problem`
treats exactly: midway between the smallest and largest eigenvalue of `G^-1`
(`1/ρ` if conformal), but at least 0.65 times the largest. A step multiplies the
stiffest modes by `4ρ⁴ - 2ρ³ - ρ²` with `SpectralETDRK4K` and by `2ρ⁴ - ρ²` with
`SpectralETDRK4`, where `ρ = 1 - b/c` for an eigenvalue `b` of `G^-1`. For parabolic
problems at large steps the first is unstable for `c` below 0.5964 times the
largest eigenvalue (the root of `4ρ⁴ - 2ρ³ - ρ² = 1`), the second below half of it.
Reaction and advection terms raise these limits; `c` far above them loses accuracy.

Until 2026-12-30 the default was midway throughout: `c = sum(S.bounds) / 2` in
`surface_problem` or `surface_vorticity_problem`, with `alg = SpectralETDRK4()` in
`solve`, reproduces those results.
"""
reference_coefficient(S::ParametricSurface) = max((S.bounds[1] + S.bounds[2]) / 2, 13 * S.bounds[2] / 20)

_is_matrix(x) = x isa AbstractMatrix || (x isa Tuple && all(row -> row isa Tuple, x))

# Coefficient matrix as a tuple of rows, from `nothing`, a diagonal, or a matrix.
function _rows(x, NF)
    x === nothing && return ntuple(_ -> ntuple(_ -> 0, NF), NF)
    if _is_matrix(x)
        M = x isa AbstractMatrix ? x : [x[i][j] for i in eachindex(x), j in eachindex(x)]
        size(M) == (NF, NF) || throw(DimensionMismatch("expected an $NF x $NF coefficient matrix"))
        return ntuple(i -> ntuple(j -> M[i, j], NF), NF)
    end
    length(x) == NF || throw(DimensionMismatch("expected $NF diagonal coefficients"))
    return ntuple(i -> ntuple(j -> i == j ? x[i] : zero(x[i]), NF), NF)
end

_isdiagonal(M) = all(i == j || iszero(M[i][j]) for i in eachindex(M), j in eachindex(M))

"""
    surface_problem(S, nfields; diffusion, linear = nothing, reaction! = nothing,
                    params = nothing, c = reference_coefficient(S)) -> SpectralProblem

The system `∂t U = A Δ_g U + B U + reaction(U)` on the surface `S`, with `A`
(`diffusion`) and `B` (`linear`) constant: each a length-`nfields` diagonal or an
`nfields x nfields` matrix. The exact linear part is `c A Δ_0 + B`; the
remainder `A (Δ_g - c Δ_0) U` is explicit, together with `reaction!(dU, U, ctx,
params, t)`, which is as for `SpectralProblem` with `ctx.surface = S` added.

The wave equation `u_tt = v² Δ_g u` is `diffusion = [0 0; v^2 0]`,
`linear = [0 1; 0 0]`. Do not solve it this way with large steps: unlike
diffusion, the split is stable only for `dt` below about `1/ω_max`, smaller than
explicit RK4 allows. Use `surface_second_order`.
"""
function surface_problem(S::ParametricSurface, nfields::Integer; diffusion, linear = nothing,
        reaction! = nothing, params = nothing, c = reference_coefficient(S))
    NF = Int(nfields)
    A, B = _rows(diffusion, NF), _rows(linear, NF)
    cref = eltype(S.area_factor)(c)
    function symbol(λ, ds, _)
        entry(i, j) = cref * A[i][j] .* λ .+ B[i][j]
        _isdiagonal(A) && _isdiagonal(B) && return ntuple(i -> entry(i, i), NF)
        return ntuple(i -> ntuple(j -> entry(i, j), NF), NF)
    end
    function nonlinear!(dU, U, ctx, params, t)
        reaction! === nothing || reaction!(dU, U, merge(ctx, (; surface = S)), params, t)
        p = S.plan
        for j in 1:NF
            all(i -> iszero(A[i][j]), 1:NF) && continue
            model = synthesize(p, laplacian(p, ctx.a[j]))
            remainder = S.conformal ? model .* (1 ./ S.area_factor .- cref) :
                surface_laplacian(S, ctx.a[j]) .- cref .* model
            for i in 1:NF
                iszero(A[i][j]) || (dU[i] .+= A[i][j] .* remainder)
            end
        end
        return nothing
    end
    return SpectralProblem(S.plan, NF; symbol, nonlinear!, params)
end

"""
    surface_imex(S, U0::Tuple, tspan; dt, diffusion, reaction! = nothing, params = nothing,
                 rtol, maxiter = 500) -> (; u, iterations)

Second-order SBDF2 with the whole of `diffusion[i] Δ_g` implicit and the
reaction explicit, for uncoupled diffusion. Stable for any step and any metric,
and conserves the surface integral of a source-free field to the solver
tolerance. Returns the final grid fields and the largest number of conjugate
gradient iterations taken by one solve.
"""
function surface_imex(S::ParametricSurface, U0::Tuple, tspan; dt, diffusion, reaction! = nothing,
        params = nothing, rtol = _solve_tolerance(S), maxiter = 500)
    p = S.plan
    NF = length(U0)
    length(diffusion) == NF || throw(DimensionMismatch("expected $NF diffusion coefficients"))
    t0, tf = float.(tspan)
    n = _step_count(t0, tf, dt)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    h = T((tf - t0) / n)
    w = _mode_weights(p)
    scale = _flux_scale(S)
    mass = surface_area(S) / integrate(p, fill!(similar(S.area_factor), 1))

    a = [analyze(p, u) for u in U0]
    previous = map(copy, a)
    U = [synthesize(p, x) for x in a]
    Uprevious = map(copy, U)
    N = [zero(u) for u in U]
    Nprevious = map(zero, N)
    most = 0
    for k in 0:n-1
        if reaction! !== nothing
            foreach(x -> fill!(x, 0), N)
            reaction!(N, U, (; plan = p, a, surface = S), params, t0 + k * h)
        end
        # Backward Euler starts the two-step formula.
        β = k == 0 ? T(1) : T(3 / 2)
        for i in 1:NF
            history = k == 0 ? U[i] .+ h .* N[i] :
                2 .* U[i] .- Uprevious[i] ./ 2 .+ h .* (2 .* N[i] .- Nprevious[i])
            b = analyze(p, S.area_factor .* history)
            κ = T(diffusion[i])
            x = k == 0 ? copy(a[i]) : 2 .* a[i] .- previous[i]
            apply(y) = β .* _mass(S, y) .+ h .* κ .* _stiffness(S, y)
            d = β * mass .- h * κ * scale .* λ
            most = max(most, _pcg!(x, apply, b, d, w; rtol, maxiter))
            previous[i] .= a[i]
            a[i] .= x
            Uprevious[i] .= U[i]
            synthesize!(U[i], p, a[i])
            Nprevious[i] .= N[i]
        end
    end
    return (; u = Tuple(U), iterations = most)
end

"""
    surface_second_order(S, u0, v0, tspan; dt, diffusion, reaction! = nothing,
                         params = nothing, rtol, maxiter = 500) -> (; u, v, iterations)

`u_tt = diffusion * Δ_g u + reaction(u)` for one field: implicit midpoint in the
Laplacian, reaction extrapolated to the midpoint. Stable for any step and any
metric, and without reaction it conserves `∫ (v² + diffusion |∇_g u|²) / 2` to
the solver tolerance. `reaction!` has the `surface_problem` signature.
"""
function surface_second_order(S::ParametricSurface, u0, v0, tspan; dt, diffusion, reaction! = nothing,
        params = nothing, rtol = _solve_tolerance(S), maxiter = 500)
    p = S.plan
    t0, tf = float.(tspan)
    n = _step_count(t0, tf, dt)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    h, κ = T((tf - t0) / n), T(diffusion)
    q = h^2 * κ / 4
    w = _mode_weights(p)
    d = surface_area(S) / integrate(p, fill!(similar(S.area_factor), 1)) .- q * _flux_scale(S) .* λ
    apply(x) = _mass(S, x) .+ q .* _stiffness(S, x)

    a, b = analyze(p, u0), analyze(p, v0)
    U = synthesize(p, a)
    N, Nprevious = zero(U), zero(U)
    most = 0
    for k in 0:n-1
        rhs = _mass(S, b) .- q .* _stiffness(S, b) .- h * κ .* _stiffness(S, a)
        if reaction! !== nothing
            fill!(N, 0)
            reaction!((N,), (U,), (; plan = p, a = (a,), surface = S), params, t0 + k * h)
            k == 0 && (Nprevious .= N)
            rhs .+= h .* analyze(p, S.area_factor .* (3 .* N .- Nprevious) ./ 2)
            Nprevious .= N
        end
        next = copy(b)
        most = max(most, _pcg!(next, apply, rhs, d, w; rtol, maxiter))
        a .+= h / 2 .* (b .+ next)
        b .= next
        synthesize!(U, p, a)
    end
    return (; u = U, v = synthesize(p, b), iterations = most)
end

"""
    radial_embedding(p::SpherePlan, r) -> (X, Y, Z)

The star-shaped surface at distance `r(θ, φ)` along each direction. `r` must be
smooth on the sphere, e.g. a polynomial in the Cartesian direction.
"""
function radial_embedding(p::SpherePlan, r)
    θ, φ = nodes(p)
    R = r.(θ, φ)
    return map(x -> R .* x, cartesian_nodes(p))
end

"""
    mobius_points(x, y, z; strength, axis = (0, 0, 1)) -> (x', y', z')

Conformal automorphism of the unit sphere that moves points towards `axis`. The
length scale at `q` is `1 / (cosh s + sinh s (q·axis))` for `s = strength`, so
the area factor ranges over a ratio of `exp(4s)`.
"""
function mobius_points(x, y, z; strength, axis = (0, 0, 1))
    n = axis ./ hypot(axis...)
    β = tanh(strength)
    along = n[1] .* x .+ n[2] .* y .+ n[3] .* z
    denominator = 1 .+ β .* along
    shrink = sqrt(1 - β^2)
    image(q, e) = (shrink .* (q .- along .* e) .+ (along .+ β) .* e) ./ denominator
    return image(x, n[1]), image(y, n[2]), image(z, n[3])
end

"`mobius_embedding(p; strength, axis)`: the round unit sphere, parameterised through `mobius_points`."
mobius_embedding(p::SpherePlan; kw...) = mobius_points(cartesian_nodes(p)...; kw...)
