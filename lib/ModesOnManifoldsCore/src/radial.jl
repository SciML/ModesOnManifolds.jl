# The radial basis of the unit ball in R^d, for all d >= 2: the disc of cylinder.jl, the ball
# of ball.jl and the balls of hyperball.jl. For harmonics of degree l it is spanned by h = r^l
# and φ_n = (1-r²) Q_n, where Q_n = r^l P_n^{(1, β)}(2r²-1), β = l + d/2 - 1, is orthonormal for
# the weight (1-r²) r^(d-1) dr. From Δ(r^(l+2j) Y) = 2j (2l+2j+d-2) r^(l+2j-2) Y,
#
#     -Δ(φ_n Y) = 4(n+1)(n+l+d/2) Q_n Y,    Δ(h Y) = 0,
#
# so the stiffness matrix K = ∫∇u·∇v + α∮uv is diagonal with entry l + α for h, and the mass
# matrix is tridiagonal, since <r^l, φ_n> = 0 for n > 0.

using LinearAlgebra: SymTridiagonal, eigen, eigvals

export harmonic_extension

# Number of functions φ_n of degree l, and the coefficients of
# r² Q_n = b[n] Q_{n-1} + a[n] Q_n + b[n+1] Q_{n+1} (1-based, b[1] = 0).
_nwall(l, degree) = (degree - l) ÷ 2

function _radial_recurrence(d, l, n)
    β = l + d / 2 - 1
    s(j) = 2j + 1 + β
    a = Float64[(1 + (β^2 - 1) / (s(j) * (s(j) + 2))) / 2 for j in 0:(n - 1)]
    # The formula is 0/0 at j = 0 for d = 2, l = 0.
    b = Float64[j == 0 ? 0.0 : sqrt(j * (j + 1) * (j + β) * (j + 1 + β) / ((s(j) - 1) * (s(j) + 1))) / s(j) for j in 0:n]
    return a, b
end

# Values and r-derivatives at `r` of (h, φ_0, φ_1, ...), one column each.
function _radial_polynomials(d, l, degree, r)
    n = _nwall(l, degree)
    a, b = _radial_recurrence(d, l, n)
    P, dP = zeros(length(r), n + 1), zeros(length(r), n + 1)
    P[:, 1] .= r .^ l
    dP[:, 1] .= l == 0 ? 0.0 : l .* r .^ (l - 1)
    c = sqrt((2l + d) * (2l + d + 2) / 2)
    q, dq = c .* P[:, 1], c .* dP[:, 1]
    previous, dprevious = zero(q), zero(q)
    for j in 1:n
        @. P[:, j + 1] = (1 - r^2) * q
        @. dP[:, j + 1] = (1 - r^2) * dq - 2r * q
        next = @. ((r^2 - a[j]) * q - b[j] * previous) / b[j + 1]
        dnext = @. ((r^2 - a[j]) * dq + 2r * q - b[j] * dprevious) / b[j + 1]
        previous, dprevious, q, dq = q, dq, next, dnext
    end
    return P, dP
end

# Solves K x = -λ M x, as M x = μ K x so that the low modes keep full relative accuracy.
# Returns λ descending from 0 and the coefficients X, X'MX = I.
function _radial_modes(d, l, degree, α)
    n = _nwall(l, degree)
    a, b = _radial_recurrence(d, l, n)
    k = [4.0 * (j + 1) * (j + l + d / 2) for j in 0:(n - 1)]
    mass, coupling = 1 .- a, -b[2:n]
    mhh, mh0 = 1 / (2l + d), sqrt(2 / ((2l + d) * (2l + d + 2)))
    constant_mode = l + α == 0
    if constant_mode && n > 0
        mass[1] -= mh0^2 / mhh       # M-orthogonal complement of h = 1
    elseif isfinite(α) && !constant_mode
        k, mass, coupling = [l + α; k], [mhh; mass], n > 0 ? [mh0; coupling] : coupling
    end
    scale = 1 ./ sqrt.(k)
    λ, X = Float64[], zeros(length(k), 0)
    if !isempty(k)
        F = eigen(SymTridiagonal(mass .* scale .^ 2, coupling .* scale[1:(end - 1)] .* scale[2:end]))
        μ = reverse(F.values)
        λ = -1 ./ μ
        X = scale .* F.vectors[:, end:-1:1] ./ sqrt.(μ)'
    end
    isinf(α) && return λ, [zeros(1, length(λ)); X]
    constant_mode || return λ, X
    first_row = n > 0 ? -mh0 / mhh .* X[1:1, :] : zeros(1, 0)
    return [0.0; λ], [[1 / sqrt(mhh); zeros(n)] [first_row; X]]
end

# The lift ℓ of walls.jl for data of degree l: its coefficients in the basis of `_radial_polynomials`,
# and the load -∫∇ℓ·∇R_n of the Dirichlet modes `X`. Among the φ_n only φ_0 is not orthogonal to
# r^l, which is harmonic: ℓ = r^l - Σ o_n R_n and the load is -λ_n o_n, with o_n = <r^l, R_n>.
function _radial_lift(d, l, λ, X)
    overlap = size(X, 1) > 1 ? sqrt(2 / ((2l + d) * (2l + d + 2))) .* X[2, :] : zeros(length(λ))
    ℓ = -X * overlap
    ℓ[1] += 1
    return ℓ, .-λ .* overlap
end

# Gauss–Radau rule for r^(d-1) dr on [0, 1] with a node at 1.
function _radial_rule(d, nr)
    a, b = _radial_recurrence(d, 0, nr - 1)
    r = [sqrt.(eigvals(SymTridiagonal(a, b[2:(nr - 1)]))); 1.0]
    P, _ = _radial_polynomials(d, 0, 2 * (nr - 1), r)
    w = (1 .- r .^ 2) ./ vec(sum(abs2, P[:, 2:end]; dims = 2))
    w[end] = 1 / (nr * (2nr + d - 2))
    return r, w
end

_radial_nodes(degree, oversample) = cld(ceil(Int, 2 * oversample * degree), 4) + 1

# Plans of ball.jl and hyperball.jl. Wall data `g` are on the grid of `_sphere(p)`.
abstract type AbstractBallPlan <: AbstractSpectralPlan end
abstract type AbstractBallDomain <: AbstractSpectralDomain end

# Radial tables of the wall r = 1 for data of degree l: the load (L+1, 1, N), and the lift ℓ_l at the
# radii with its derivative (L+1, nr, 1), empty for finite α.
_ball_wall_tables(L, nr, N, α) = (; load = zeros(L + 1, 1, N), lift = zeros(L + 1, nr, isinf(α)), dlift = zeros(L + 1, nr, isinf(α)))
function _set_wall_tables!(tables, d, l, α, λ, X, P, dP)
    n = eachindex(λ)
    if isfinite(α)
        tables.load[l + 1, 1, n] = X[1, :]
    else
        ℓ, tables.load[l + 1, 1, n] = _radial_lift(d, l, λ, X)
        tables.lift[l + 1, :, 1], tables.dlift[l + 1, :, 1] = P * ℓ, dP * ℓ
    end
    return tables
end

wall_faces(d::AbstractBallDomain) = (; wall = d.α)
_with_walls(d::AbstractBallDomain, h) = _replace(d; α = h.wall)
_wall_position(d::AbstractBallDomain, _) = (length(coordinates(d)), 1)
quadrature_weights(p::AbstractBallPlan, face::Symbol) = (_check_face(p, face); quadrature_weights(_sphere(p)))

# Coefficients of the data on the sphere, with a last dimension 1 for the radial index.
function _wall_coefficients!(p, g)
    b = p.wall_coefficients
    analyze!(selectdim(b, ndims(b), 1), _sphere(p), _face_data!(p.wall_grid, p, :wall, g))
    return b
end
_add_wall_load!(b, p::AbstractBallPlan, _, g) = (b .+= p.wall_load .* _wall_coefficients!(p, g))

# Coefficients (basis functions of `_radial_polynomials`, columns) of the radial functions of degree l
# of the modes, or of the lift.
_mode_columns(d, l, degree, α) = _radial_modes(d, l, degree, α)[2]
_lift_columns(d, l, degree, α) = reshape(_radial_lift(d, l, _radial_modes(d, l, degree, α)...)[1], :, 1)

"""
    evaluate(p, a, x_1, ..., x_d)

For a plan of a ball, a cylinder, a solid torus or an annulus: values of the modes with coefficients
`a` at points of the closed domain in Cartesian coordinates, on the host. Fixed walls (`h = Inf`)
need `wall_lift` in addition, which the method for named points adds.
"""
function evaluate(p::AbstractBallPlan, a, points::AbstractArray...)
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    return _evaluate_ball(p, _mode_columns, a, points)
end
_evaluate_lift(p::AbstractBallPlan, walls, points) = _evaluate_ball(p, _lift_columns, _wall_coefficients!(p, walls.wall), points)

"""
    harmonic_extension(p, g)

For a plan of a `BallDomain` or a `HyperballDomain`: grid values of the `w` with `Δw = 0` in
the ball that meets the plan's boundary condition with data `g` on the grid of the unit sphere
(size `(nlat, nlon)` for `BallDomain`): `w = g`, `∂w/∂r = g` or `∂w/∂r + αw = g` at the wall.
Substituting `u = v + w` turns constant-in-time data into a homogeneous problem for `v`. A
Neumann `g` must have zero mean, see `wall_load`.
"""
function harmonic_extension(p::AbstractBallPlan, g)
    sphere, α = _sphere(p), eltype(p.eigenvalues)(p.domain.α)
    b = analyze(sphere, g)
    if isfinite(α)
        α == 0 && _warn_mean("harmonic_extension: Neumann data", integrate(sphere, g) / _wall_area(p), g)
        b .= ifelse.(p.degrees .+ α .== 0, zero(eltype(b)), b ./ (p.degrees .+ α))
    end
    return _solid_harmonics(p, b)
end

# <g, v>_wall for every basis function v.
_wall_load(p, g) = p.wall .* analyze(_sphere(p), g)

function solve_poisson(p::AbstractBallPlan, f, walls::NamedTuple = (;); shift = 0)
    _check_faces(p, walls)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    boundary = get(walls, :wall, nothing)
    boundary === nothing || (boundary = copy(_face_data!(p.wall_grid, p, :wall, boundary)))
    dirichlet = isinf(p.domain.α)
    # The harmonic extension gives the same solution as the lift and has no wall layer.
    w = dirichlet && boundary !== nothing ? harmonic_extension(p, boundary) : nothing
    a = analyze(p, w === nothing || shift == 0 ? f : f .+ T(shift) .* w)
    dirichlet || boundary === nothing || (a .-= _wall_load(p, boundary))
    if p.domain.α == 0 && shift == 0
        g = something(boundary, zero(T))
        _warn_mean("solve_poisson: right-hand side", (integrate(p, f) - integrate(_sphere(p), g)) / _ball_volume(p), f, g)
    end
    _divide_shifted!(a, λ, shift)
    u = synthesize(p, a)
    w === nothing || (u .+= w)
    return u
end
