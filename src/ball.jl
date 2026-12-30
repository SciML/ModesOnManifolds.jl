# Unit ball in R^3: spherical harmonics times radial polynomials,
#
#     u = Σ a[l+1, m+1, n] R_ln(r) Y_l^m(θ, φ),     R_ln(r) = r^l × (polynomial in r²),
#
# with l + 2n bounded so that every field is a polynomial in (x, y, z) of total
# degree <= `degree`. That is the regularity condition at the origin, and it holds
# for each basis function. Galerkin method on this space, mapped solids included:
# Atkinson, Chien & Hansen (arXiv:0809.0021 for Dirichlet, 0907.1270 for Neumann).
# The r^l P_n^{(a, l+1/2)}(2r²-1) radial functions are those of Vasil, Lecoanet,
# Burns, Oishi & Brown (arXiv:1804.10320); boundary conditions here are Galerkin.
#
# For each l the space is spanned by h = r^l and φ_n = (1-r²) Q_n, where Q_n =
# r^l P_n^{(1, l+1/2)}(2r²-1) is orthonormal for the weight (1-r²) r² dr. Then
#
#     -Δ(φ_n Y) = 4(n+1)(n+l+3/2) Q_n Y,    Δ(h Y) = 0,
#
# so the stiffness matrix K = ∫∇u·∇v + α∮uv is diagonal, with entry l + α for h,
# and the mass matrix M is tridiagonal. Dirichlet walls drop h (an essential
# condition). Neumann and Robin walls, ∂u/∂r + αu = 0, keep the whole space and are
# natural conditions of the weak form, met to spectral accuracy.
#
# K and M are symmetric, so each l block of the Laplacian is diagonalised once, by
# an L²-orthogonal change of basis, and the eigenvectors are absorbed in the radial
# tables. R_ln are the discrete radial eigenfunctions: orthonormal in L², with
# Laplacian eigenvalues λ_ln <= 0. The span is still the polynomial space above, so
# smooth fields converge spectrally whether or not they satisfy the compatibility
# conditions that a series of exact Bessel eigenfunctions would need.

using LinearAlgebra: SymTridiagonal, eigen, eigvals

export BallDomain, harmonic_extension, wall_source
export MappedBall, solid_laplacian, solid_gradient, solid_integrate, solid_poisson, solid_problem, solid_imex, solid_second_order

struct BallDomain <: AbstractSpectralDomain
    sphere::SphereDomain
    degree::Int
    nr::Int
    α::Float64      # ∂u/∂r + αu = 0; Inf for Dirichlet
end

"""
    BallDomain(L; boundary = :dirichlet, degree = L, oversample = 1)

Unit ball with harmonics up to degree `L` and polynomials of total degree `degree
>= L`. `boundary` is `:dirichlet`, `:neumann` or a number `α >= 0` for the Robin
condition `∂u/∂r + αu = 0`. The grid integrates degree `2 oversample degree`
exactly; `oversample = (p+1)/2` dealiases a degree-`p` polynomial nonlinearity.

Grid arrays are `(nlat, nlon, nr)`, with Gauss–Radau radii ascending to the wall:
`u[:, :, end]` holds the values at `r = 1`, and no node is at `r = 0`.
"""
function BallDomain(L::Integer; boundary = :dirichlet, degree::Integer = L, oversample::Real = 1)
    degree >= max(L, 2) || throw(ArgumentError("degree must be at least max(L, 2)"))
    α = boundary === :dirichlet ? Inf : boundary === :neumann ? 0.0 :
        boundary isa Real ? Float64(boundary) : throw(ArgumentError("unknown boundary condition $boundary"))
    α >= 0 || throw(ArgumentError("the Robin coefficient must be non-negative"))
    nr = cld(ceil(Int, 2 * oversample * degree), 4) + 1
    return BallDomain(SphereDomain(L; oversample), degree, nr, α)
end

# Number of functions φ_n of degree l, and the coefficients of
# r² Q_n = b[n] Q_{n-1} + a[n] Q_n + b[n+1] Q_{n+1} (1-based, b[1] unused).
_nwall(l, degree) = (degree - l) ÷ 2

function _recurrence(l, n)
    β = l + 1 / 2
    s(j) = 2j + 1 + β
    a = Float64[(1 + (β^2 - 1) / (s(j) * (s(j) + 2))) / 2 for j in 0:(n - 1)]
    b = Float64[sqrt(j * (j + 1) * (j + β) * (j + 1 + β) / ((s(j) - 1) * (s(j) + 1))) / s(j) for j in 0:n]
    return a, b
end

# Values and r-derivatives at `r` of (h, φ_0, φ_1, ...), one column each.
function _radial_polynomials(l, degree, r)
    n = _nwall(l, degree)
    a, b = _recurrence(l, n)
    P, dP = zeros(length(r), n + 1), zeros(length(r), n + 1)
    c = sqrt((2l + 3) * (2l + 5) / 2)
    P[:, 1] .= r .^ l
    dP[:, 1] .= l == 0 ? 0.0 : l .* r .^ (l - 1)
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

# Solves K x = -λ M x, as M x = μ K x so that the low modes keep full relative
# accuracy. Returns λ descending from 0 and the coefficients X, X'MX = I.
function _radial_modes(l, degree, α)
    n = _nwall(l, degree)
    a, b = _recurrence(l, n)
    k = [4.0 * (j + 1) * (j + l + 3 / 2) for j in 0:(n - 1)]
    mass, coupling = 1 .- a, -b[2:n]
    mhh, mh0 = 1 / (2l + 3), sqrt(2 / ((2l + 3) * (2l + 5)))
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

# Gauss–Radau rule for r² dr on [0, 1] with a node at 1.
function _radial_rule(nr)
    a, b = _recurrence(0, nr - 1)
    r = [sqrt.(eigvals(SymTridiagonal(a, b[2:(nr - 1)]))); 1.0]
    P, _ = _radial_polynomials(0, 2 * (nr - 1), r)
    w = (1 .- r .^ 2) ./ vec(sum(abs2, P[:, 2:end]; dims = 2))
    w[end] = 1 / (nr * (2nr + 1))
    return r, w
end

struct BallPlan{Fast, T, S, A, C, G, V} <: AbstractSpectralPlan
    domain::BallDomain
    spheres::Vector{S}        # one per task: same tables, private scratch
    values::A                 # (L+1, nr, N): R_ln(r_k)
    derivatives::A            # R_ln'(r_k)
    values_adjoint::A         # (L+1, N, nr): R_ln(r_k) w_k
    derivatives_adjoint::A
    wall::A                   # (L+1, 1, N): R_ln(1)
    shells::C                 # (L+1, L+1, nr) coefficient scratch
    modes::C                  # (L+1, L+1, N) coefficient scratch
    eigenvalues::A
    dφ::C
    degrees::G                # (L+1, 1): l
    θ::A
    φ::A
    r::A
    quadrature::A
    radii::V                  # host copy of r
end

gridsize(p::BallPlan) = (gridsize(p.spheres[1])..., p.domain.nr)
coeffsize(p::BallPlan) = size(p.eigenvalues)
laplacian_eigenvalues(p::BallPlan) = p.eigenvalues
derivative_symbols(p::BallPlan) = (; ∂φ = p.dφ)
"`nodes(p::BallPlan)`: `(θ, φ, r)`."
nodes(p::BallPlan) = (p.θ, p.φ, p.r)
quadrature_weights(p::BallPlan) = p.quadrature

function cartesian_nodes(p::BallPlan)
    θ, φ, r = nodes(p)
    return r .* sin.(θ) .* cos.(φ), r .* sin.(θ) .* sin.(φ), r .* cos.(θ) .* one.(φ)
end

function _twin(p)
    scratch = (:even, :odd, :fourier, :grid, :scratch, :gather, :extended, :extended2)
    copied(name) = name in scratch ? deepcopy(getfield(p, name)) : getfield(p, name)
    return typeof(p)(map(copied, fieldnames(typeof(p)))...)
end

"""
    plan(d::BallDomain, ArrayType = Array, T = Float64; threaded, kernels = :auto)

Options as for `SphereDomain`; `threaded` splits the work over radii and orders.
Coefficients have size `(L+1, L+1, N)`, where the last index counts the radial modes
of degree `l` in order of increasing `|λ|`.
"""
function plan(
        d::BallDomain, ::Type{ArrayType} = Array, ::Type{T} = Float64;
        threaded::Bool = Threads.nthreads() > 1, kernels::Symbol = :auto, fft = FFTL,
    ) where {ArrayType <: AbstractArray, T <: AbstractFloat}
    (; degree, nr, α) = d
    L = d.sphere.L
    fast = ArrayType <: Array && kernels === :auto
    sphere = plan(d.sphere, ArrayType, T; threaded = false, kernels, fft)
    spheres = [sphere; [_twin(sphere) for _ in 2:(fast && threaded ? Threads.nthreads() : 1)]]

    r, w = _radial_rule(nr)
    N = _nwall(0, degree) + isfinite(α)
    V, dV = zeros(L + 1, nr, N), zeros(L + 1, nr, N)
    λ = zeros(L + 1, L + 1, N)
    dφ = zeros(ComplexF64, L + 1, L + 1, N)
    Threads.@threads for l in 0:L
        eigenvalues, X = _radial_modes(l, degree, α)
        P, dP = _radial_polynomials(l, degree, r)
        n = eachindex(eigenvalues)
        V[l + 1, :, n] = P * X
        dV[l + 1, :, n] = dP * X
        λ[l + 1, 1:(l + 1), n] .= eigenvalues'
        dφ[l + 1, 1:(l + 1), n] .= im .* (0:l)
    end
    flush = sqrt(floatmin(T))         # keeps denormals out of the kernels
    backend(x) = ArrayType(T.(ifelse.(abs.(x) .< flush, 0.0, x)))
    adjoint_table(x) = backend(permutedims(x .* w', (1, 3, 2)))

    θ, φ = nodes(sphere)
    θ, φ = reshape(θ, :, 1, 1), reshape(φ, 1, :, 1)
    radius = backend(reshape(r, 1, 1, nr))
    quadrature = reshape(quadrature_weights(sphere), :, 1, 1) .* backend(reshape(w, 1, 1, nr))
    zeroed(dims...) = ArrayType(zeros(Complex{T}, dims...))
    fields = (
        d, spheres, backend(V), backend(dV), adjoint_table(V), adjoint_table(dV), backend(V[:, nr:nr, :]),
        zeroed(L + 1, L + 1, nr), zeroed(L + 1, L + 1, N), backend(λ), ArrayType(Complex{T}.(dφ)),
        ArrayType(reshape(T.(0:L), :, 1)), θ, φ, radius, quadrature, T.(r),
    )
    types = (typeof(sphere), typeof(fields[3]), typeof(fields[8]), typeof(fields[12]), typeof(fields[17]))
    return BallPlan{fast, T, types...}(fields...)
end

# out[l, m, i] = Σ_j table[l, i, j] a[l, m, j]
function _radial!(out, p::BallPlan{true}, table, a)
    _foreach(length(p.spheres), size(out, 2); interleave = true) do _, m
        _radial_kernel!(out, table, a, m)
    end
    return out
end

function _radial_kernel!(out, table, a, m)
    nl, ni, nj = size(table)
    @inbounds for i in 1:ni
        for l in 1:nl
            out[l, m, i] = 0
        end
        j = 1
        while j + 3 <= nj
            @simd ivdep for l in m:nl
                out[l, m, i] += (table[l, i, j] * a[l, m, j] + table[l, i, j + 1] * a[l, m, j + 1]) +
                    (table[l, i, j + 2] * a[l, m, j + 2] + table[l, i, j + 3] * a[l, m, j + 3])
            end
            j += 4
        end
        while j <= nj
            @simd ivdep for l in m:nl
                out[l, m, i] += table[l, i, j] * a[l, m, j]
            end
            j += 1
        end
    end
end

function _radial!(out, ::BallPlan{false}, table, a)
    nl, ni, nj = size(table)
    fill!(out, 0)
    for j in 1:nj
        out .+= reshape(view(table, :, :, j), nl, 1, ni) .* view(a, :, :, j:j)
    end
    return out
end

_shell(x, k) = view(x, :, :, k)

# f(sphere plan, k) for every radius.
function _foreach_shell(f::F, p::BallPlan) where {F}
    _foreach(length(p.spheres), p.domain.nr; interleave = false) do task, k
        f(p.spheres[task], k)
    end
end

function analyze!(a, p::BallPlan, u)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    _foreach_shell((s, k) -> analyze!(_shell(p.shells, k), s, _shell(u, k)), p)
    return _radial!(a, p, p.values_adjoint, p.shells)
end

function _synthesize_radial!(u, p, table, a)
    _radial!(p.shells, p, table, a)
    _foreach_shell((s, k) -> synthesize!(_shell(u, k), s, _shell(p.shells, k)), p)
    return u
end

function synthesize!(u, p::BallPlan, a)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    return _synthesize_radial!(u, p, p.values, a)
end

"`analyze(p::BallPlan, u)`: L² projection of `u` onto the basis, which for Dirichlet walls vanishes at `r = 1`."
analyze(p::BallPlan{Fast, T}, u) where {Fast, T} =
    analyze!(similar(u, Complex{T}, coeffsize(p)), p, u)
synthesize(p::BallPlan{Fast, T}, a) where {Fast, T} =
    synthesize!(similar(a, T, gridsize(p)), p, a)

"`gradient(p::BallPlan, a)`: grid components in the orthonormal frame `(e_r, e_θ, e_φ)`."
function gradient(p::BallPlan{Fast, T}, a) where {Fast, T}
    grid() = similar(a, T, gridsize(p))
    vr, vθ, vφ = grid(), grid(), grid()
    _synthesize_radial!(vr, p, p.derivatives, a)
    _radial!(p.shells, p, p.values, a)
    _foreach_shell(p) do s, k
        gθ, gφ = gradient(s, _shell(p.shells, k))
        _shell(vθ, k) .= gθ ./ p.radii[k]
        _shell(vφ, k) .= gφ ./ p.radii[k]
    end
    return vr, vθ, vφ
end

"""
    divergence(p::BallPlan, v; noflux = false)

Coefficients of the projection of `div v`, for `v = (v_r, v_θ, v_φ)` on the grid.
Computed weakly, `<div v, Y> = -<v, ∇Y> + ∮ v_r Y`. `noflux = true` drops the wall
term: that imposes `v_r = 0` at the wall, so a flux in conservation form then
changes the integral of the field by nothing. Dirichlet bases vanish at the wall
and have no such term.
"""
function divergence(p::BallPlan, v::NTuple{3, AbstractArray}; noflux::Bool = false)
    _foreach_shell((s, k) -> analyze!(_shell(p.shells, k), s, _shell(v[1], k)), p)
    out = .-_radial!(p.modes, p, p.derivatives_adjoint, p.shells)
    noflux || (out .+= p.wall .* view(p.shells, :, :, p.domain.nr:p.domain.nr))
    _foreach_shell(p) do s, k
        _shell(p.shells, k) .= divergence(s, (_shell(v[2], k), _shell(v[3], k))) ./ p.radii[k]
    end
    out .+= _radial!(p.modes, p, p.values_adjoint, p.shells)
    return out
end

"""
    harmonic_extension(p::BallPlan, g)

Grid values of the `w` with `Δw = 0` in the ball that meets the plan's boundary
condition with data `g` (size `(nlat, nlon)`): `w = g`, `∂w/∂r = g` or `∂w/∂r + αw
= g` at the wall. Substituting `u = v + w` turns constant-in-time data into a
homogeneous problem for `v`. A Neumann `g` must have zero mean, see `wall_source`.
"""
function harmonic_extension(p::BallPlan{Fast, T}, g) where {Fast, T}
    sphere, α = p.spheres[1], T(p.domain.α)
    b = analyze(sphere, g)
    if isfinite(α)
        α == 0 && _warn_mean("harmonic_extension: Neumann data", integrate(sphere, g) / T(4π), g)
        b .= ifelse.(p.degrees .+ α .== 0, zero(eltype(b)), b ./ (p.degrees .+ α))
    end
    return _solid_harmonics(p, b)
end

# Grid values of Σ b[l+1, m+1] r^l Y_l^m.
function _solid_harmonics(p::BallPlan{Fast, T}, b) where {Fast, T}
    w = similar(b, T, gridsize(p))
    p.shells .= b .* p.r .^ p.degrees
    _foreach_shell((s, k) -> synthesize!(_shell(w, k), s, _shell(p.shells, k)), p)
    return w
end

function _warn_mean(what, mean, data...)
    abs(mean) > sqrt(eps(typeof(mean))) * maximum(x -> maximum(abs, x), data) &&
        @warn "$what has a non-zero mean, which is ignored" mean
    return nothing
end

# <g, v>_wall for every basis function v.
_wall_load(p, g) = p.wall .* analyze(p.spheres[1], g)

"""
    wall_source(p::BallPlan, g)

Grid field `s` such that `∂t u = κ Δu + κ s` has the boundary condition `∂u/∂r +
αu = g` (Neumann or Robin plans, `g` of size `(nlat, nlon)`). It is the discrete
form of the wall flux in the weak form, and is concentrated near `r = 1`.
"""
function wall_source(p::BallPlan, g)
    isfinite(p.domain.α) || throw(ArgumentError("Dirichlet data enter through harmonic_extension"))
    return synthesize(p, _wall_load(p, g))
end

"""
    solve_poisson(p::BallPlan, f; boundary = nothing, shift = 0)

Solution of `Δu - shift u = f` with the plan's boundary condition and wall data
`boundary` (default zero). With Neumann walls and no shift the solution has zero
mean and exists only if `∫f = ∮ boundary`; a mismatch is dropped with a warning.
"""
function solve_poisson(p::BallPlan, f; boundary = nothing, shift = 0)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    dirichlet = isinf(p.domain.α)
    w = dirichlet && boundary !== nothing ? harmonic_extension(p, boundary) : nothing
    a = analyze(p, w === nothing || shift == 0 ? f : f .+ T(shift) .* w)
    dirichlet || boundary === nothing || (a .-= _wall_load(p, boundary))
    if p.domain.α == 0 && shift == 0
        g = something(boundary, zero(T))
        _warn_mean("solve_poisson: right-hand side", (integrate(p, f) - integrate(p.spheres[1], g)) / T(4π / 3), f, g)
    end
    a .= ifelse.(λ .== T(shift), zero(eltype(a)), a ./ (λ .- T(shift)))
    u = synthesize(p, a)
    w === nothing || (u .+= w)
    return u
end

"""
    evaluate(p::BallPlan, a, x, y, z)

Values of the expansion `a` at points of the closed ball, on the host.
"""
function evaluate(p::BallPlan{Fast, T}, a, x::AbstractArray, y::AbstractArray, z::AbstractArray) where {Fast, T}
    (; degree, α) = p.domain
    a = Array(a)
    points = [Float64.((x[i], y[i], z[i])) for i in eachindex(x, y, z)]
    r = vec([hypot(q...) for q in points])
    shells = zeros(ComplexF64, size(a, 1), size(a, 2), length(r))
    for l in 0:(size(a, 1) - 1)
        eigenvalues, X = _radial_modes(l, degree, α)
        shells[l + 1, :, :] = transpose(_radial_polynomials(l, degree, r)[1] * X * transpose(a[l + 1, :, eachindex(eigenvalues)]))
    end
    sphere = p.spheres[1]
    value(k, q) = T(only(evaluate(sphere, _shell(shells, k), [q[1]], [q[2]], [q[3]])))
    return reshape([value(k, q) for (k, q) in enumerate(points)], size(x))
end

# Smooth solids: a solid Ω is given as the image of the ball under a smooth map Φ
# with smooth inverse. With E_i = ∂_iΦ in the ball's orthonormal frame, G_ij =
# E_i·E_j, J = det[E_r E_θ E_φ] and C_i the cofactor vectors (C_r = E_θ × E_φ, ...),
#
#     Δ_g u = (1/J) div_0(A ∇_0 u),    A = J G^-1 = [C_i·C_j / J],
#
# or weakly, for every test function v,
#
#     ∫_Ω ∇u·∇v = ∫_ball A∇_0u·∇_0v,    ∮_∂Ω (∂u/∂n) v = ∮_{r=1} (A∇_0u)_r v.
#
# Origin: ∂Φ/∂ξ is smooth in Cartesian components, so A∇_0u is a smooth vector field
# merely written in the spherical frame. It is only ever paired with ∇_0v, never
# differentiated by component, so nothing singular appears at r = 0. This needs Φ
# itself to be smooth there: Φ = R(ξ/|ξ|) ξ is not, Φ = (1 + h(ξ)) ξ is.
#
# Walls: Dirichlet carries over. The physical normal derivative is the conormal one,
# |C_r| ∂u/∂n = (A∇_0u)_r, which mixes in tangential derivatives, so a basis built to
# satisfy ∂u/∂r = 0 on the ball would be wrong. The Neumann basis here is the whole
# polynomial space, and dropping the wall term of the weak form imposes ∂u/∂n = 0.

struct MappedBall{P, F, A, W, T}
    plan::P                  # carries the boundary condition
    free::F                  # whole polynomial space on the same grid
    positions::NTuple{3, A}
    cofactors::NTuple{3, NTuple{3, A}}
    jacobian::A
    flux_tensor::NTuple{6, A}   # A: rr, θθ, φφ, rθ, rφ, θφ
    wall_area::W             # |C_r| at r = 1: area element of ∂Ω per solid angle
    bounds::Tuple{T, T}      # smallest and largest eigenvalue of G^-1 over the grid
end

_dot(a, b) = a[1] .* b[1] .+ a[2] .* b[2] .+ a[3] .* b[3]
_cross(a, b) = (a[2] .* b[3] .- a[3] .* b[2], a[3] .* b[1] .- a[1] .* b[3], a[1] .* b[2] .- a[2] .* b[1])

"""
    MappedBall(p::BallPlan, X, Y, Z)

The solid whose points are `(X, Y, Z)` at the nodes of `p`, a smooth orientation-
preserving image of the ball. Arrays of size `(nlat, nlon)` are read as the boundary
surface instead, which is extended inwards by solid harmonics; that is smooth, and
throws if it folds over.
"""
function MappedBall(p::BallPlan, X, Y, Z)
    d = p.domain
    T, ArrayType = eltype(p.eigenvalues), typeof(p.eigenvalues).name.wrapper
    free = d.α == 0 ? p : plan(BallDomain(d.sphere, d.degree, d.nr, 0.0), ArrayType, T)
    positions = map(q -> ndims(q) == 2 ? _solid_harmonics(p, analyze(p.spheres[1], q)) : copy(q), (X, Y, Z))
    derivatives = map(q -> gradient(free, analyze(free, q)), positions)
    Er, Eθ, Eφ = ntuple(i -> map(g -> g[i], derivatives), 3)
    C = (_cross(Eθ, Eφ), _cross(Eφ, Er), _cross(Er, Eθ))
    J = _dot(Er, C[1])
    minimum(J) > 0 || throw(ArgumentError("the map is not an orientation-preserving diffeomorphism on the grid"))
    pairs = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
    tensor = map(((i, j),) -> _dot(C[i], C[j]) ./ J, pairs)
    wall = map(c -> c[:, :, end], C[1])
    return MappedBall(p, free, positions, C, J, tensor, sqrt.(_dot(wall, wall)), _eigenvalue_bounds(map(t -> t ./ J, tensor)))
end

# Extreme eigenvalues over the grid of a symmetric 3x3 tensor field (trigonometric form).
function _eigenvalue_bounds((a11, a22, a33, a12, a13, a23))
    q = (a11 .+ a22 .+ a33) ./ 3
    b1, b2, b3 = a11 .- q, a22 .- q, a33 .- q
    s = sqrt.((b1 .^ 2 .+ b2 .^ 2 .+ b3 .^ 2 .+ 2 .* (a12 .^ 2 .+ a13 .^ 2 .+ a23 .^ 2)) ./ 6)
    det = b1 .* (b2 .* b3 .- a23 .^ 2) .- a12 .* (a12 .* b3 .- a23 .* a13) .+ a13 .* (a12 .* a23 .- b2 .* a13)
    angle = acos.(clamp.(ifelse.(s .== 0, zero(q), det ./ (2 .* s .^ 3)), -1, 1)) ./ 3
    return minimum(q .+ 2 .* s .* cos.(angle .+ eltype(q)(2π / 3))), maximum(q .+ 2 .* s .* cos.(angle))
end

"`solid_integrate(S, u)`: ∫_Ω of the grid field `u`."
solid_integrate(S::MappedBall, u) = integrate(S.plan, u .* S.jacobian)

"`solid_gradient(S, a)`: Cartesian components of ∇u on the grid, for coefficients `a` of the plan."
function solid_gradient(S::MappedBall, a)
    g, C = gradient(S.plan, a), S.cofactors
    return ntuple(k -> (g[1] .* C[1][k] .+ g[2] .* C[2][k] .+ g[3] .* C[3][k]) ./ S.jacobian, 3)
end

# <div(A∇_0u), v> for v in the basis of `test` and u with coefficients `a` in that of
# `trial`, with the flux through the wall given by the boundary condition.
function _flux_divergence(S, test, trial, a)
    g1, g2, g3 = gradient(trial, a)
    A11, A22, A33, A12, A13, A23 = S.flux_tensor
    flux = (A11 .* g1 .+ A12 .* g2 .+ A13 .* g3, A12 .* g1 .+ A22 .* g2 .+ A23 .* g3,
        A13 .* g1 .+ A23 .* g2 .+ A33 .* g3)
    α = S.plan.domain.α
    out = divergence(test, flux; noflux = isfinite(α))
    if isfinite(α) && α > 0
        out .-= eltype(S.jacobian)(α) .* _wall_load(test, S.wall_area .* synthesize(trial, a)[:, :, end])
    end
    return out
end

"""
    solid_laplacian(S, a)

Grid values of the Laplacian in Ω of the field with coefficients `a`. With Neumann or
Robin plans the homogeneous wall condition is built in weakly.
"""
solid_laplacian(S::MappedBall, a) = synthesize(S.free, _flux_divergence(S, S.free, S.plan, a)) ./ S.jacobian

# Orders m > 0 stand for a conjugate pair, see `_pcg!`.
_mode_weights(p::BallPlan) = real(eltype(p.dφ)).(1 .+ (imag.(p.dφ) .> 0))

"""
    solid_poisson(S, f; boundary = nothing, shift = 0, guess = nothing, rtol, maxiter = 500) -> (; u, iterations)

Solve `Δu - shift u = f` in Ω. `boundary` holds the values of `u` (Dirichlet) or of
`∂u/∂n + αu` with the unit normal of ∂Ω (Neumann, Robin) at the wall nodes. Conjugate
gradients on the symmetric weak form, preconditioned by the exact solve in the ball;
the iteration count is bounded by the distortion of the map, whatever the resolution.
Neumann solutions without shift have zero mean; an incompatible mean of `f` is dropped
with a warning. `guess` is a grid field to start from.
"""
function solid_poisson(S::MappedBall, f; boundary = nothing, shift = 0, guess = nothing, rtol = eps(eltype(S.jacobian))^(7 // 8), maxiter = 500)
    p, J, T = S.plan, S.jacobian, eltype(S.jacobian)
    σ = T(shift)
    pure_neumann = p.domain.α == 0 && σ == 0
    load, w = analyze(p, .-J .* f), nothing
    if boundary !== nothing && isinf(p.domain.α)
        w = harmonic_extension(p, boundary)
        load .+= _flux_divergence(S, p, S.free, analyze(S.free, w)) .- σ .* _mass_load(S, w)
    elseif boundary !== nothing
        load .+= _wall_load(p, S.wall_area .* boundary)
    end
    if pure_neumann
        g = something(boundary, zero(T))
        excess = solid_integrate(S, f) - integrate(p.spheres[1], S.wall_area .* g)
        _warn_mean("solid_poisson: right-hand side", excess / integrate(p, J), f, g)
    end
    start = guess === nothing ? nothing : analyze(p, w === nothing ? guess : guess .- w)
    a, iterations = _solid_solve(S, load, 1, σ; start, rtol, maxiter)
    u = synthesize(p, a)
    w === nothing || (u .+= w)
    pure_neumann && (u .-= solid_integrate(S, u) / integrate(p, J))
    return (; u, iterations)
end

_mass_load(S::MappedBall, u) = analyze(S.plan, S.jacobian .* u)

# Solves (k K + σ M) a = load for the stiffness and mass matrices of the solid. The
# constant is left out where it is in the null space (Neumann, σ = 0).
function _solid_solve(S, load, k, σ; start = nothing, rtol, maxiter)
    p, T = S.plan, eltype(S.jacobian)
    k, σ, λ = T(k), T(σ), laplacian_eigenvalues(p)
    ball_volume = T(4π / 3)
    stiffness = sum(integrate.((p,), S.flux_tensor[1:3])) / (3 * ball_volume)
    mass = integrate(p, S.jacobian) / ball_volume
    d = ifelse.(λ .== 0, zero(T), σ * mass .- k * stiffness .* λ)
    p.domain.α == 0 && fill!(view(d, 1:1, 1:1, 1:1), σ * mass)
    restrict(a) = ifelse.(d .== 0, zero(eltype(a)), a)
    function apply(a)
        out = k == 0 ? zero(a) : .-k .* _flux_divergence(S, p, p, a)
        σ == 0 || (out .+= σ .* _mass_load(S, synthesize(p, a)))
        return restrict(out)
    end
    b = restrict(load)
    a = restrict(start === nothing ? b ./ d : start)
    iterations = _pcg!(a, apply, b, d, _mode_weights(p); rtol = T(rtol), maxiter)
    return a, iterations
end

_coefficient_matrix(x::Tuple, NF) = [i == j ? x[i] : zero(x[i]) for i in 1:NF, j in 1:NF]
_coefficient_matrix(x::AbstractMatrix, NF) = x
_coefficient_matrix(::Nothing, NF) = falses(NF, NF)

"""
    solid_problem(S, nfields; diffusion, linear = nothing, reaction! = nothing,
                  params = nothing, c = S.bounds[2]) -> SpectralProblem

`∂t U = A Δ U + B U + reaction(U)` in Ω with homogeneous wall data. `A` (`diffusion`)
and `B` (`linear`) are constant: a tuple of `nfields` diagonal entries or a matrix.
The part `c A Δ_ball + B` is integrated exactly and `A (Δ - c Δ_ball) U` is explicit,
with `reaction!` as for `SpectralProblem` and `ctx.solid = S` added. The default `c`,
the largest eigenvalue of `G^-1`, makes the explicit remainder no larger than the
exact part; below half of it large steps are unstable. The remainder is as stiff as the
exact part, so expect order 1.5 to 2 in time rather than 4, with errors that grow with
the distortion. Steps are cheap, which pays on nearly round solids at low accuracy;
otherwise use `solid_imex`, which has no split. For waves the split is unstable unless
the step resolves the fastest mode: use `solid_second_order`.
"""
function solid_problem(S::MappedBall, nfields::Integer; diffusion, linear = nothing,
        reaction! = nothing, params = nothing, c = S.bounds[2])
    NF, cref = Int(nfields), eltype(S.jacobian)(c)
    A, B = _coefficient_matrix(diffusion, NF), _coefficient_matrix(linear, NF)
    function symbol(λ, ds, _)
        entry(i, j) = cref * A[i, j] .* λ .+ B[i, j]
        all(i == j || A[i, j] == B[i, j] == 0 for i in 1:NF, j in 1:NF) && return ntuple(i -> entry(i, i), NF)
        return ntuple(i -> ntuple(j -> entry(i, j), NF), NF)
    end
    function nonlinear!(dU, U, ctx, params, t)
        reaction! === nothing || reaction!(dU, U, merge(ctx, (; solid = S)), params, t)
        for j in 1:NF
            all(iszero, view(A, :, j)) && continue
            a = ctx.a[j]
            remainder = solid_laplacian(S, a) .- cref .* synthesize(S.plan, laplacian(S.plan, a))
            for i in 1:NF
                iszero(A[i, j]) || (dU[i] .+= A[i, j] .* remainder)
            end
        end
        return nothing
    end
    return SpectralProblem(S.plan, NF; symbol, nonlinear!, params)
end

# Implicit weights of u_{n+1}, u_n, ... and extrapolation weights of N_n, N_{n-1}, ...
const _SBDF = (
    ((1, -1), (1,)),
    ((3 / 2, -2, 1 / 2), (2, -1)),
    ((11 / 6, -3, 3 / 2, -1 / 3), (3, -3, 1)),
    ((25 / 12, -4, 3, -4 / 3, 1 / 4), (4, -6, 4, -1)),
)

"""
    solid_imex(S, U0::Tuple, tspan; dt, diffusion, reaction! = nothing, params = nothing,
               boundary = nothing, order = 4, rtol, maxiter = 500) -> (; u, iterations)

`∂t U = κ Δ U + reaction(U, t)` in Ω for uncoupled diffusion `κ = diffusion[i] >= 0`:
semi-implicit BDF of the given `order` (1 to 4), with the whole of `κ Δ` implicit, one
conjugate gradient solve per field and step, and the reaction extrapolated. The step is
limited by the reaction only, not by the map or the resolution.

`boundary` is a tuple with, per field, wall data as in `solid_poisson`: `nothing`, an
array, or a function of time that returns one. `reaction!(dU, U, ctx, params, t)` is as
for `SpectralProblem`, with `ctx.solid = S`; `ctx.a` are coefficients of the plan
`ctx.plan`, whose basis does not assume the wall condition. The first `order - 1` steps
extrapolate semi-implicit Euler to the same order. `iterations` is the largest count of
one solve.
"""
function solid_imex(S::MappedBall, U0::Tuple, tspan; dt, diffusion, reaction! = nothing, params = nothing,
        boundary = nothing, order::Integer = 4, rtol = eps(eltype(S.jacobian))^(3 // 4), maxiter = 500)
    NF, T = length(U0), eltype(S.jacobian)
    1 <= order <= 4 || throw(ArgumentError("order must be 1, 2, 3 or 4"))
    length(diffusion) == NF && all(>=(0), diffusion) ||
        throw(ArgumentError("expected $NF non-negative diffusion coefficients"))
    t0, tf = float.(tspan)
    n = max(1, ceil(Int, (tf - t0) / dt - 1e-8))
    h = (tf - t0) / n
    most = 0

    wall(i, t) = boundary === nothing ? nothing : boundary[i] isa Function ? boundary[i](t) : boundary[i]
    function explicit(U, t)
        N = map(zero, U)
        reaction! === nothing || reaction!(N, U, (; plan = S.free, a = map(u -> analyze(S.free, u), U), solid = S), params, t)
        return N
    end
    # Solves β u - τ κ_i Δu = rhs with wall data at time t.
    function implicit(i, β, τ, rhs, t, guess)
        τκ = T(τ * diffusion[i])
        τκ == 0 && return rhs ./ T(β)
        u, iterations = solid_poisson(S, .-rhs ./ τκ; boundary = wall(i, t), shift = T(β) / τκ, guess, rtol, maxiter)
        most = max(most, iterations)
        return u
    end
    combine(weights, fields) = sum(T(w) .* x for (w, x) in zip(weights, fields))
    function euler(U, t, τ, steps)
        for k in 1:steps
            N = explicit(U, t + (k - 1) * τ)
            U = ntuple(i -> implicit(i, 1, τ, U[i] .+ T(τ) .* N[i], t + k * τ, U[i]), NF)
        end
        return U
    end
    function extrapolated_euler(U, t)
        weights = [(-1)^(order - j) * j^order / (factorial(j) * factorial(order - j)) for j in 1:order]
        runs = [euler(U, t, h / j, j) for j in 1:order]
        return ntuple(i -> combine(weights, [run[i] for run in runs]), NF)
    end

    α, γ = _SBDF[order]
    history, reactions = [map(copy, U0)], [explicit(U0, t0)]      # newest first
    for k in 1:n
        t = t0 + k * h
        if k < order
            U = extrapolated_euler(history[1], t - h)
        else
            U = ntuple(NF) do i
                rhs = T(h) .* combine(γ, [N[i] for N in reactions]) .- combine(α[2:end], [u[i] for u in history])
                implicit(i, α[1], h, rhs, t, combine(γ, [u[i] for u in history]))
            end
        end
        pushfirst!(history, U)
        pushfirst!(reactions, explicit(U, t))
        length(history) > order && (pop!(history); pop!(reactions))
    end
    return (; u = history[1], iterations = most)
end

"""
    solid_second_order(S, u0, v0, tspan; dt, diffusion, reaction! = nothing, params = nothing,
                       rtol, maxiter = 500) -> (; u, v, iterations)

`∂tt u = κ Δu + reaction(u, t)` in Ω for one field with homogeneous wall data, from `u =
u0`, `∂t u = v0`. Fourth order: five implicit midpoint steps per `dt` in Suzuki's
symmetric composition, with the reaction as half kicks around each. Stable for any step
and any map; without reaction it conserves `∫ (v² + κ|∇u|²)/2` to the solver tolerance.
`reaction!` is as for `solid_imex`.
"""
function solid_second_order(S::MappedBall, u0, v0, tspan; dt, diffusion, reaction! = nothing, params = nothing,
        rtol = eps(eltype(S.jacobian))^(3 // 4), maxiter = 500)
    p, κ = S.plan, eltype(S.jacobian)(diffusion)
    t0, tf = float.(tspan)
    n = max(1, ceil(Int, (tf - t0) / dt - 1e-8))
    h = (tf - t0) / n
    outer = 1 / (4 - cbrt(4))
    substeps = h .* (outer, outer, 1 - 4outer, outer, outer)
    a, momentum = analyze(p, u0), _mass_load(S, v0)       # momentum = M v, so M is never inverted
    most = 0
    function kick!(τ, t)
        reaction! === nothing && return
        U = (synthesize(p, a),)
        N = map(zero, U)
        reaction!(N, U, (; plan = S.free, a = map(u -> analyze(S.free, u), U), solid = S), params, t)
        momentum .+= eltype(κ)(τ) .* _mass_load(S, N[1])
    end
    for k in 1:n
        t = t0 + (k - 1) * h
        for τ in substeps
            kick!(τ / 2, t)
            half = eltype(κ)(τ / 2)
            load = _mass_load(S, synthesize(p, a)) .+ half .* momentum
            middle, iterations = _solid_solve(S, load, half^2 * κ, 1; start = a, rtol, maxiter)
            most = max(most, iterations)
            momentum .-= (load .- _mass_load(S, synthesize(p, middle))) .* (2 / half)
            a .= 2 .* middle .- a
            t += τ
            kick!(τ / 2, t)
        end
    end
    v, _ = _solid_solve(S, momentum, 0, 1; rtol, maxiter)
    return (; u = synthesize(p, a), v = synthesize(p, v), iterations = most)
end
