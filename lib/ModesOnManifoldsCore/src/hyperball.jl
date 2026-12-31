# Unit ball B^d in R^d, any d >= 3, on the harmonics of hypersphere.jl and the radial basis of
# radial.jl: the construction of ball.jl with the dimension free.

using KernelAbstractions: @kernel, @index, @Const, get_backend

export HyperballDomain

struct HyperballDomain{d, n} <: AbstractBallDomain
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
    nr = _radial_nodes(degree, oversample)
    return HyperballDomain{Int(d), Int(d) - 1}(HypersphereDomain(d - 1, L; oversample), degree, nr, _robin_coefficient(boundary))
end

struct HyperballPlan{Mode, T, d, D, S, F, A, C, R, W, G} <: AbstractBallPlan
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
    wall_load::A              # as `wall`, see walls.jl
    lift::R                   # (L+1, nr, 1): radial part of the lift, no entries for finite α
    lift_derivatives::R
    wall_grid::G              # (nθ, ..., nφ) scratch
    wall_coefficients::C      # (L+1, ..., L+1, 1) scratch
    wall_dφ::C                # im m, of that size
end

coordinates(::HyperballDomain{d}) where {d} = NamedTuple{(_hyper_names(d - 1)..., :r)}(ntuple(j -> j == d ? :radial : j == d - 1 ? :periodic : :polar, d))
_wall_position(::HyperballDomain{d}, _) where {d} = (d, 1)
frame(::HyperballDomain{d}) where {d} = NamedTuple{(_hyper_names(d - 1)..., :r)}(
    ntuple(j -> j == d ? (1, _unit_scale) : (j + 1, (q...) -> q[d] * _hyper_scale(j)(q...)), d))
_to_cartesian(::HyperballDomain{d}, q::Vararg{Any, d}) where {d} = _hyper_cartesian(Base.front(q), q[d])

gridsize(p::HyperballPlan) = (gridsize(p.surface)..., p.domain.nr)
coeffsize(p::HyperballPlan) = size(p.eigenvalues)
laplacian_eigenvalues(p::HyperballPlan) = p.eigenvalues
derivative_symbols(p::HyperballPlan) = (; ∂φ = p.dφ)
"`nodes(p::HyperballPlan)`: `(θ1, ..., θ_{d-2}, φ, r)`."
nodes(p::HyperballPlan) = p.coordinates
quadrature_weights(p::HyperballPlan) = p.quadrature
"`cartesian_nodes(p::HyperballPlan)`: the `d` coordinates of the grid points."
cartesian_nodes(p::HyperballPlan) = _to_cartesian(p.domain, nodes(p)...)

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

    r, w = _radial_rule(D, nr)
    N = degree ÷ 2 + isfinite(α)
    V, dV = zeros(L + 1, nr, N), zeros(L + 1, nr, N)
    radial_eigenvalues = zeros(L + 1, N)
    walls = _ball_wall_tables(L, nr, N, α)
    for l in 0:L
        eigenvalues, X = _radial_modes(D, l, degree, α)
        P, dP = _radial_polynomials(D, l, degree, r)
        n = eachindex(eigenvalues)
        V[l + 1, :, n] = P * X
        dV[l + 1, :, n] = dP * X
        radial_eigenvalues[l + 1, n] = eigenvalues
        _set_wall_tables!(walls, D, l, α, eigenvalues, X, P, dP)
    end
    used = [n <= _nwall(l, degree) + isfinite(α) for l in 0:L, n in 1:N]
    chain = [issorted(Tuple(I); rev = true) for I in CartesianIndices(coeffsize(surface))]
    leading(x) = reshape(x, L + 1, ntuple(_ -> 1, D - 2)..., :)
    trailing(x) = reshape(x, ntuple(_ -> 1, D - 1)..., :)
    λ = chain .* leading(radial_eigenvalues)
    dφ = Array(derivative_symbols(surface).∂φ) .* leading(used)

    backend(x) = _table(ArrayType, T, x)
    adjoint_table(x) = backend(permutedims(x .* w', (1, 3, 2)))
    lower = CartesianIndices(Base.tail(coeffsize(surface)))
    chains = [(i, I[1]) for (i, I) in enumerate(lower) if issorted(Tuple(I); rev = true)]
    extended(x) = reshape(x, size(x)..., 1)

    fields = (
        d, shells, surface, backend(V), backend(dV), adjoint_table(V), adjoint_table(dV), chains,
        backend(leading(V[:, nr, :])), backend(λ), ArrayType(Complex{T}.(dφ)), ArrayType(reshape(T.(0:L), L + 1, ntuple(_ -> 1, D - 2)...)),
        (map(extended, nodes(surface))..., backend(trailing(r))),
        extended(quadrature_weights(surface)) .* backend(trailing(w)),
        backend(leading(walls.load)), backend(walls.lift), backend(walls.dlift), ArrayType(zeros(T, gridsize(surface))),
        ArrayType(zeros(Complex{T}, coeffsize(surface)..., 1)), extended(derivative_symbols(surface).∂φ),
    )
    types = map(i -> typeof(fields[i]), (1, 2, 3, 10, 11, 4, 12, 18))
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
    _check_sizes(p, u, a)
    _hyper_analyze!(p.shells, u)
    return _hyperball_project!(a, p, p.values_adjoint)
end

function synthesize!(u, p::HyperballPlan, a)
    _check_sizes(p, u, a)
    return _hyper_synthesize!(u, _hyperball_expand!(p, p.values, a))
end

"`analyze(p::HyperballPlan, u)`: L² projection of `u` onto the basis, which for Dirichlet walls vanishes at `r = 1`."
analyze(p::HyperballPlan, u)

"`gradient(p::HyperballPlan, a)`: grid components in the orthonormal frame `(e_r, e_θ1, ..., e_φ)`."
function gradient(p::HyperballPlan{Mode, T, d}, a) where {Mode, T, d}
    return _ball_gradient!(ntuple(_ -> similar(a, T, gridsize(p)), Val(d)), p, p.values, p.derivatives, a, a -> p.dφ .* a)
end

# The gradient for any table of radial functions, that of the modes or of the lift. `∂φ(a)` is used last.
function _ball_gradient!(v, p::HyperballPlan{Mode, T, d}, table, derivatives, a, ∂φ::F) where {Mode, T, d, F}
    _hyper_synthesize!(v[1], _hyperball_expand!(p, derivatives, a))
    r = nodes(p)[d]
    ntuple(Val(d - 1)) do j
        _hyperball_expand!(p, table, j == d - 1 ? ∂φ(a) : a)
        _hyper_synthesize!(v[j + 1], p.shells, j == d - 1 ? 0 : j)
        v[j + 1] ./= p.surface.sines[j] .* r
        return nothing
    end
    return v
end

_wall_lift!(w, p::HyperballPlan, walls) = _hyper_synthesize!(w, _hyperball_expand!(p, p.lift, _wall_coefficients!(p, walls.wall)))
_wall_lift_gradient!(v, p::HyperballPlan, walls) =
    _ball_gradient!(v, p, p.lift, p.lift_derivatives, _wall_coefficients!(p, walls.wall), a -> (a .= p.wall_dφ .* a))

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
    noflux || (out .+= _wall_load(p, selectdim(v[1], d, p.domain.nr)))
    r = nodes(p)[d]
    for j in 1:(d - 1)
        _hyper_analyze!(p.shells, v[j + 1] ./ (p.surface.sines[j] .* r), j == d - 1 ? 0 : j)
        _hyperball_project!(component, p, p.values_adjoint)
        j == d - 1 ? (out .+= p.dφ .* component) : (out .-= component)
    end
    return out
end

_sphere(p::HyperballPlan) = p.surface
_ball_volume(p::HyperballPlan) = integrate(p, fill!(similar(p.quadrature, gridsize(p)), 1))
_wall_area(p::HyperballPlan{Mode, T, d}) where {Mode, T, d} = d * _ball_volume(p)

function _solid_harmonics(p::HyperballPlan{Mode, T, d}, b) where {Mode, T, d}
    shells = b .* nodes(p)[d] .^ p.degrees
    flat = reshape(shells, size(p.shells.coefficients, 1), :, p.domain.nr)
    view(p.shells.coefficients, :, :, 1, :) .= real.(flat)
    view(p.shells.coefficients, :, :, 2, :) .= imag.(flat)
    return _hyper_synthesize!(similar(b, T, gridsize(p)), p.shells)
end

# Values of the expansion `a` in the radial functions `columns` at points of the closed ball, on the
# host at `O(points * (L+1)^(d-1) N)`.
function _evaluate_ball(p::HyperballPlan{Mode, T, d}, columns, a, points::NTuple{d, AbstractArray}) where {Mode, T, d}
    allequal(map(size, points)) || throw(DimensionMismatch("point arrays must have equal size"))
    (; degree, α) = p.domain
    host = map(x -> vec(Float64.(Array(x))), points)
    r = [hypot(ntuple(j -> host[j][i], d)...) for i in eachindex(host[1])]
    nl, N = size(a, 1), size(a, d)
    flat = reshape(ComplexF64.(Array(a)), nl, :, N)
    R = zeros(nl, N, length(r))
    for l in 0:(nl - 1)
        X = columns(d, l, degree, α)
        R[l + 1, axes(X, 2), :] = transpose(_radial_polynomials(d, l, degree, r)[1] * X)
    end
    coefficients(i) = vec(sum(view(R, :, n:n, i) .* view(flat, :, :, n) for n in 1:N))
    values = _hyper_evaluate(p.domain.sphere, coefficients, _hyper_angles(host))
    return copyto!(similar(points[1], T, size(points[1])), T.(values))
end
