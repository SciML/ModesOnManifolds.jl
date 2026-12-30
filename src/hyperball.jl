# Unit ball B^d in R^d, any d >= 3, on the harmonics of hypersphere.jl: the construction
# of ball.jl with the dimension free. For each degree l the radial space is spanned by
# h = r^l and φ_n = (1-r²) Q_n, where Q_n = r^l P_n^{(1, β)}(2r²-1), β = l + d/2 - 1, is
# orthonormal for the weight (1-r²) r^(d-1) dr. From Δ(r^(l+2j) Y) = 2j (2l+2j+d-2) r^(l+2j-2) Y,
#
#     -Δ(φ_n Y) = 4(n+1)(n+l+d/2) Q_n Y,    Δ(h Y) = 0,
#
# so the stiffness matrix K = ∫∇u·∇v + α∮uv is diagonal with entry l + α for h, and the
# mass matrix is tridiagonal, since <r^l, φ_n> = 0 for n > 0. Boundary conditions, the
# diagonalisation per l and the meaning of the radial modes are as in ball.jl.

using KernelAbstractions: @kernel, @index, @Const, get_backend
using LinearAlgebra: SymTridiagonal, eigen, eigvals

export HyperballDomain

struct HyperballDomain{d, n} <: AbstractSpectralDomain
    sphere::HypersphereDomain{n}
    degree::Int
    nr::Int
    α::Float64      # ∂u/∂r + αu = 0; Inf for Dirichlet
end

"""
    HyperballDomain(d, L; boundary = :dirichlet, degree = L, oversample = 1)

Unit ball in `R^d`, `d >= 3`, with harmonics up to degree `L` and polynomials of total
degree `degree >= L`. `boundary` is `:dirichlet`, `:neumann` or a number `α >= 0` for the
Robin condition `∂u/∂r + αu = 0`. The grid integrates degree `2 oversample degree` exactly
along the radius and `2 oversample L` along the angles.

Grid arrays are `(nθ, ..., nθ, nφ, nr)`: those of `HypersphereDomain(d - 1, L)` with
Gauss–Radau radii last, ascending to the wall at `r = 1`; no node is at `r = 0`.
"""
function HyperballDomain(d::Integer, L::Integer; boundary = :dirichlet, degree::Integer = L, oversample::Real = 1)
    d >= 3 || throw(ArgumentError("the ball dimension must be at least 3"))
    degree >= max(L, 2) || throw(ArgumentError("degree must be at least max(L, 2)"))
    α = boundary === :dirichlet ? Inf : boundary === :neumann ? 0.0 :
        boundary isa Real ? Float64(boundary) : throw(ArgumentError("unknown boundary condition $boundary"))
    α >= 0 || throw(ArgumentError("the Robin coefficient must be non-negative"))
    nr = cld(ceil(Int, 2 * oversample * degree), 4) + 1
    return HyperballDomain{Int(d), Int(d) - 1}(HypersphereDomain(d - 1, L; oversample), degree, nr, α)
end

# r² Q_n = b[n] Q_{n-1} + a[n] Q_n + b[n+1] Q_{n+1} (1-based, b[1] unused).
function _hyperball_recurrence(d, l, n)
    β = l + d / 2 - 1
    s(j) = 2j + 1 + β
    a = Float64[(1 + (β^2 - 1) / (s(j) * (s(j) + 2))) / 2 for j in 0:(n - 1)]
    b = Float64[sqrt(j * (j + 1) * (j + β) * (j + 1 + β) / ((s(j) - 1) * (s(j) + 1))) / s(j) for j in 0:n]
    return a, b
end

# Values and r-derivatives at `r` of (h, φ_0, φ_1, ...), one column each.
function _hyperball_polynomials(d, l, degree, r)
    n = (degree - l) ÷ 2
    a, b = _hyperball_recurrence(d, l, n)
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
function _hyperball_modes(d, l, degree, α)
    n = (degree - l) ÷ 2
    a, b = _hyperball_recurrence(d, l, n)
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

# Gauss–Radau rule for r^(d-1) dr on [0, 1] with a node at 1.
function _hyperball_rule(d, nr)
    a, b = _hyperball_recurrence(d, 0, nr - 1)
    r = [sqrt.(eigvals(SymTridiagonal(a, b[2:(nr - 1)]))); 1.0]
    P, _ = _hyperball_polynomials(d, 0, 2 * (nr - 1), r)
    w = (1 .- r .^ 2) ./ vec(sum(abs2, P[:, 2:end]; dims = 2))
    w[end] = 1 / (nr * (2nr + d - 2))
    return r, w
end

struct HyperballPlan{Mode, T, d, D, S, F, A, C, R, W} <: AbstractSpectralPlan
    domain::D
    shells::S                 # transforms all radii at once
    surface::F                # the same sphere, one field: wall data
    values::R                 # (L+1, nr, N): R_ln(r_k)
    derivatives::R            # R_ln'(r_k)
    values_adjoint::R         # (L+1, N, nr): R_ln(r_k) w_k
    derivatives_adjoint::R
    chains::Vector{Tuple{Int, Int}}     # (flat index, l2) of the valid (l2, ..., m), :blas only
    wall::A                   # (L+1, 1, ..., N): R_ln(1)
    eigenvalues::A
    dφ::C
    degrees::W                # (L+1, 1, ...): l
    coordinates::NTuple{d, A}
    quadrature::A
end

gridsize(p::HyperballPlan) = (gridsize(p.surface)..., p.domain.nr)
coeffsize(p::HyperballPlan) = size(p.eigenvalues)
laplacian_eigenvalues(p::HyperballPlan) = p.eigenvalues
derivative_symbols(p::HyperballPlan) = (; ∂φ = p.dφ)
"`nodes(p::HyperballPlan)`: `(θ1, ..., θ_{d-2}, φ, r)`."
nodes(p::HyperballPlan) = p.coordinates
quadrature_weights(p::HyperballPlan) = p.quadrature
"`cartesian_nodes(p::HyperballPlan)`: the `d` coordinates of the grid points."
cartesian_nodes(p::HyperballPlan) = _hyper_cartesian(Base.front(nodes(p)), nodes(p)[end])

"""
    plan(d::HyperballDomain, ArrayType = Array, T = Float64; threaded, kernels = :auto, fft = FFTL)

Options as for `HypersphereDomain`. Coefficients have size `(L+1, ..., L+1, N)`: the
degrees of the harmonic, then the radial modes in order of increasing `|λ|`.
"""
function plan(
        d::HyperballDomain{D}, ::Type{ArrayType} = Array, ::Type{T} = Float64;
        threaded::Bool = Threads.nthreads() > 1, kernels::Symbol = :auto, fft = FFTL,
    ) where {D, ArrayType <: AbstractArray, T <: AbstractFloat}
    (; degree, nr, α) = d
    L = d.sphere.L
    surface = _hyper_plan(d.sphere, ArrayType, T; threaded, kernels, fft, batch = 1)
    shells = _hyper_batch(surface, fft, nr)

    r, w = _hyperball_rule(D, nr)
    N = degree ÷ 2 + isfinite(α)
    V, dV = zeros(L + 1, nr, N), zeros(L + 1, nr, N)
    radial_eigenvalues = zeros(L + 1, N)
    for l in 0:L
        eigenvalues, X = _hyperball_modes(D, l, degree, α)
        P, dP = _hyperball_polynomials(D, l, degree, r)
        n = eachindex(eigenvalues)
        V[l + 1, :, n] = P * X
        dV[l + 1, :, n] = dP * X
        radial_eigenvalues[l + 1, n] = eigenvalues
    end
    used = [n <= (degree - l) ÷ 2 + isfinite(α) for l in 0:L, n in 1:N]
    chain = [issorted(Tuple(I); rev = true) for I in CartesianIndices(coeffsize(surface))]
    leading(x) = reshape(x, L + 1, ntuple(_ -> 1, D - 2)..., :)
    trailing(x) = reshape(x, ntuple(_ -> 1, D - 1)..., :)
    λ = chain .* leading(radial_eigenvalues)
    dφ = Array(derivative_symbols(surface).∂φ) .* leading(used)

    flush = sqrt(floatmin(T))         # keeps denormals out of the kernels
    backend(x) = ArrayType(T.(ifelse.(abs.(x) .< flush, 0.0, x)))
    adjoint_table(x) = backend(permutedims(x .* w', (1, 3, 2)))
    lower = CartesianIndices(Base.tail(coeffsize(surface)))
    chains = [(i, I[1]) for (i, I) in enumerate(lower) if issorted(Tuple(I); rev = true)]
    extended(x) = reshape(x, size(x)..., 1)

    fields = (
        d, shells, surface, backend(V), backend(dV), adjoint_table(V), adjoint_table(dV), chains,
        backend(leading(V[:, nr, :])), backend(λ), ArrayType(Complex{T}.(dφ)), ArrayType(reshape(T.(0:L), L + 1, ntuple(_ -> 1, D - 2)...)),
        (map(extended, nodes(surface))..., backend(trailing(r))),
        extended(quadrature_weights(surface)) .* backend(trailing(w)),
    )
    types = map(i -> typeof(fields[i]), (1, 2, 3, 10, 11, 4, 12))
    mode = typeof(surface).parameters[1]
    return HyperballPlan{mode, T, D, types...}(fields...)
end

# shells.coefficients[l, i, re/im, k] = Σ_n table[l, k, n] a[l, i, n], i = flat (l2, ..., m)
function _hyperball_expand!(p::HyperballPlan{:blas}, table, a)
    out, flat = p.shells.coefficients, reshape(a, size(table, 1), :, size(table, 3))
    _foreach(p.shells.ntasks, length(p.chains); interleave = true) do _, c
        i, low = p.chains[c]
        @inbounds for k in axes(table, 2)
            for l in low:size(table, 1)
                out[l, i, 1, k] = out[l, i, 2, k] = 0
            end
            for n in axes(table, 3)
                @simd ivdep for l in low:size(table, 1)
                    out[l, i, 1, k] += table[l, k, n] * real(flat[l, i, n])
                    out[l, i, 2, k] += table[l, k, n] * imag(flat[l, i, n])
                end
            end
        end
    end
    return p.shells
end

# The adjoint, with the weights in the table.
function _hyperball_project!(a, p::HyperballPlan{:blas}, table)
    data, flat = p.shells.coefficients, reshape(a, size(table, 1), :, size(table, 2))
    fill!(flat, 0)
    _foreach(p.shells.ntasks, length(p.chains); interleave = true) do _, c
        i, low = p.chains[c]
        @inbounds for n in axes(table, 2), k in axes(table, 3)
            @simd ivdep for l in low:size(table, 1)
                flat[l, i, n] += table[l, n, k] * complex(data[l, i, 1, k], data[l, i, 2, k])
            end
        end
    end
    return a
end

@kernel function _hyperball_expand_step!(out, @Const(table), @Const(a))
    l, i, k = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(a))
        for n in 1:size(table, 3)
            total += table[l, k, n] * a[l, i, n]
        end
        out[l, i, 1, k] = real(total)
        out[l, i, 2, k] = imag(total)
    end
end

@kernel function _hyperball_project_step!(a, @Const(table), @Const(data))
    l, i, n = @index(Global, NTuple)
    @inbounds begin
        re = im_ = zero(eltype(table))
        for k in 1:size(table, 3)
            re = muladd(table[l, n, k], data[l, i, 1, k], re)
            im_ = muladd(table[l, n, k], data[l, i, 2, k], im_)
        end
        a[l, i, n] = complex(re, im_)
    end
end

function _hyperball_expand!(p::HyperballPlan{:kernel}, table, a)
    out, flat = p.shells.coefficients, reshape(a, size(table, 1), :, size(table, 3))
    _hyperball_expand_step!(get_backend(table))(out, table, flat; ndrange = (size(out, 1), size(out, 2), size(out, 4)))
    return p.shells
end

function _hyperball_project!(a, p::HyperballPlan{:kernel}, table)
    flat = reshape(a, size(table, 1), :, size(table, 2))
    _hyperball_project_step!(get_backend(table))(flat, table, p.shells.coefficients; ndrange = size(flat))
    return a
end

function analyze!(a, p::HyperballPlan, u)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    _hyper_analyze!(p.shells, u)
    return _hyperball_project!(a, p, p.values_adjoint)
end

function synthesize!(u, p::HyperballPlan, a)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    return _hyper_synthesize!(u, _hyperball_expand!(p, p.values, a))
end

"`analyze(p::HyperballPlan, u)`: L² projection of `u` onto the basis, which for Dirichlet walls vanishes at `r = 1`."
analyze(p::HyperballPlan{Mode, T}, u) where {Mode, T} = analyze!(similar(u, Complex{T}, coeffsize(p)), p, u)
synthesize(p::HyperballPlan{Mode, T}, a) where {Mode, T} = synthesize!(similar(a, T, gridsize(p)), p, a)

"`gradient(p::HyperballPlan, a)`: grid components in the orthonormal frame `(e_r, e_θ1, ..., e_φ)`."
function gradient(p::HyperballPlan{Mode, T, d}, a) where {Mode, T, d}
    radial = _hyper_synthesize!(similar(a, T, gridsize(p)), _hyperball_expand!(p, p.derivatives, a))
    r = nodes(p)[d]
    angular = ntuple(Val(d - 1)) do j
        _hyperball_expand!(p, p.values, j == d - 1 ? p.dφ .* a : a)
        v = _hyper_synthesize!(similar(a, T, gridsize(p)), p.shells, j == d - 1 ? 0 : j)
        v ./= p.surface.sines[j] .* r
        return v
    end
    return (radial, angular...)
end

"""
    divergence(p::HyperballPlan, v; noflux = false)

Coefficients of the projection of `div v`, for `v` on the grid in the frame of `gradient`.
Computed weakly, with `noflux` as for `BallPlan`: `true` drops the wall term, which imposes
`v_r = 0` there.
"""
function divergence(p::HyperballPlan{Mode, T, d}, v::NTuple{d, AbstractArray}; noflux::Bool = false) where {Mode, T, d}
    component = similar(p.dφ)
    _hyper_analyze!(p.shells, v[1])
    out = .-_hyperball_project!(component, p, p.derivatives_adjoint)
    noflux || (out .+= _hyperball_wall_load(p, selectdim(v[1], d, p.domain.nr)))
    r = nodes(p)[d]
    for j in 1:(d - 1)
        _hyper_analyze!(p.shells, v[j + 1] ./ (p.surface.sines[j] .* r), j == d - 1 ? 0 : j)
        _hyperball_project!(component, p, p.values_adjoint)
        j == d - 1 ? (out .+= p.dφ .* component) : (out .-= component)
    end
    return out
end

# <g, v>_wall for every basis function v.
_hyperball_wall_load(p, g) = p.wall .* analyze(p.surface, g)

"""
    harmonic_extension(p::HyperballPlan, g)

Grid values of the `w` with `Δw = 0` in the ball that meets the plan's boundary condition
with data `g` on the grid of the unit sphere. See the method for `BallPlan`.
"""
function harmonic_extension(p::HyperballPlan{Mode, T, d}, g) where {Mode, T, d}
    α = T(p.domain.α)
    b = analyze(p.surface, g)
    if isfinite(α)
        α == 0 && _warn_mean("harmonic_extension: Neumann data", integrate(p.surface, g) / _hyperball_volume(p, d), g)
        b .= ifelse.(p.degrees .+ α .== 0, zero(eltype(b)), b ./ (p.degrees .+ α))
    end
    shells = b .* nodes(p)[d] .^ p.degrees
    flat = reshape(shells, size(p.shells.coefficients, 1), :, p.domain.nr)
    view(p.shells.coefficients, :, :, 1, :) .= real.(flat)
    view(p.shells.coefficients, :, :, 2, :) .= imag.(flat)
    return _hyper_synthesize!(similar(b, T, gridsize(p)), p.shells)
end

# Measure of B^d times `factor`: 1 for the ball, d for its surface.
_hyperball_volume(p, factor = 1) = factor * integrate(p, fill!(similar(p.quadrature, gridsize(p)), 1))

"`wall_source(p::HyperballPlan, g)`: as for `BallPlan`, with `g` on the grid of the unit sphere."
function wall_source(p::HyperballPlan, g)
    isfinite(p.domain.α) || throw(ArgumentError("Dirichlet data enter through harmonic_extension"))
    return synthesize(p, _hyperball_wall_load(p, g))
end

"""
    solve_poisson(p::HyperballPlan, f; boundary = nothing, shift = 0)

Solution of `Δu - shift u = f` with the plan's boundary condition and wall data `boundary`
on the grid of the unit sphere. Neumann walls as for `BallPlan`.
"""
function solve_poisson(p::HyperballPlan, f; boundary = nothing, shift = 0)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    dirichlet = isinf(p.domain.α)
    w = dirichlet && boundary !== nothing ? harmonic_extension(p, boundary) : nothing
    a = analyze(p, w === nothing || shift == 0 ? f : f .+ T(shift) .* w)
    dirichlet || boundary === nothing || (a .-= _hyperball_wall_load(p, boundary))
    if p.domain.α == 0 && shift == 0
        g = something(boundary, zero(T))
        _warn_mean("solve_poisson: right-hand side", (integrate(p, f) - integrate(p.surface, g .* one.(selectdim(f, ndims(f), 1)))) / _hyperball_volume(p), f, g)
    end
    a .= ifelse.(λ .== T(shift), zero(eltype(a)), a ./ (λ .- T(shift)))
    u = synthesize(p, a)
    w === nothing || (u .+= w)
    return u
end

"""
    evaluate(p::HyperballPlan, a, x_1, ..., x_d)

Values of the expansion `a` at points of the closed ball, on the host at `O(points * (L+1)^(d-1) N)`.
"""
function evaluate(p::HyperballPlan{Mode, T, d}, a, points::Vararg{AbstractArray, d}) where {Mode, T, d}
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    allequal(map(size, points)) || throw(DimensionMismatch("point arrays must have equal size"))
    (; degree, α) = p.domain
    host = map(x -> vec(Float64.(Array(x))), points)
    r = [hypot(ntuple(j -> host[j][i], d)...) for i in eachindex(host[1])]
    nl, N = size(a, 1), size(a, d)
    flat = reshape(ComplexF64.(Array(a)), nl, :, N)
    R = zeros(nl, N, length(r))
    for l in 0:(nl - 1)
        eigenvalues, X = _hyperball_modes(d, l, degree, α)
        R[l + 1, eachindex(eigenvalues), :] = transpose(_hyperball_polynomials(d, l, degree, r)[1] * X)
    end
    coefficients(i) = vec(sum(view(R, :, n:n, i) .* view(flat, :, :, n) for n in 1:N))
    values = _hyper_evaluate(p.domain.sphere, coefficients, _hyper_angles(host))
    return copyto!(similar(points[1], T, size(points[1])), T.(values))
end
