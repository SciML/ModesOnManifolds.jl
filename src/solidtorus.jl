# Solid torus in R^3: a disc of radius a swept round a circle of radius R0 > a,
#
#     X = R cos φ,  Y = R sin φ,  Z = r sin θ,     R = R0 + r cos θ = R0 h,
#
# with conduction k_r in the section and k_φ along the ring, and k ∂T/∂n + h_side (T - g) =
# q on the wall. With ε = a/R0, ρ = r/a and h = 1 + ε ρ cos θ the weak form over the unit disc
# is, for the toroidal wavenumber k,
#
#     ∫ h ∇u·∇v + (k_φ/k_r)(kε)² ∫ u v / h + Bi ∮ h u v = λ ∫ h u v,      Bi = h_side a / k_r.
#
# h does not depend on φ, so wavenumbers do not couple, and it is even in θ, so neither do
# cos(mθ) and sin(mθ). What is left are two dense symmetric eigenproblems per wavenumber on
# polynomials of degree <= N in the section, each solved once:
#
#     T = Σ a[i, k+1] S_ki(r, θ) e^{ikφ}/√(2π),
#
# with S_ki orthonormal for the volume weight. As in cylinder.jl the Laplacian is then
# diagonal. The basis within a section is that of the flat disc (`_cylinder_modes`), in
# which the blocks are nearly diagonal for a thin ring. Fixed wall temperatures are also
# treated as there: T = modes + Σ ℓ_m g_m, ℓ_m orthogonal to the modes.
#
# A transform is an FFT in φ, then for all k at once a product in θ and one in r per order m,
# then the eigenvectors of each k. These take most of the time and are read from memory once
# per transform, so on `Array` a loop handles real and imaginary part in one pass; BLAS
# would copy each matrix first for two columns.

using LinearAlgebra: Symmetric, diag, eigen, I, mul!

export SolidTorusDomain, solid_torus_problem

struct SolidTorusDomain <: AbstractSpectralDomain
    N::Int
    K::Int
    nr::Int
    nθ::Int
    nφ::Int
    major_radius::Float64
    radius::Float64
    k_r::Float64
    k_φ::Float64
    heat_capacity::Float64
    h_side::Float64
end

"""
    SolidTorusDomain(N, K; major_radius = 2, radius = 1, k_r = 1, k_φ = k_r, heat_capacity = 1,
                     h_side = 0, oversample = 1)

Solid ring in space: a disc of `radius` whose centre runs round a circle of `major_radius >
radius` in the plane `Z = 0`. Polynomials of degree `N` in the section, wavenumbers up to `K`
in the toroidal angle `φ`. The wall condition is `k ∂T/∂n + h_side (T - g) = q`, so 0 is a
Neumann wall, `Inf` a Dirichlet wall and all else Robin. `heat_capacity` is per volume.
`oversample = (p+1)/2` dealiases a degree-`p` polynomial nonlinearity.

Grid arrays are `(nr, nθ, nφ)` in the minor radius, the poloidal angle from the outward
direction and `φ`. The wall is `u[end, :, :]`; no node is on the centre circle.

A plan holds dense eigenvectors, about `(K+1) (N+2)^4` bytes in `Float64`: 45 MB for `N = K =
32` and 1.2 GB for `N = K = 64`. All tables together take 52 MB and about 1.3 GB. Every
transform reads them once, so from `N = 32` on its speed is that of the memory. Conjugate
gradients preconditioned by the flat torus would need no such tables, but are not
implemented. The degree `N` needed grows as `major_radius / radius` approaches 1.

For the disc times a circle, without curvature, see `CylinderDomain` with `periodic = true`.
"""
function SolidTorusDomain(
        N::Integer, K::Integer; major_radius::Real = 2, radius::Real = 1, k_r::Real = 1, k_φ::Real = k_r,
        heat_capacity::Real = 1, h_side::Real = 0, oversample::Real = 1,
    )
    N >= 2 && K >= 0 || throw(ArgumentError("need N >= 2 and K >= 0"))
    min(radius, k_r, k_φ, heat_capacity) > 0 ||
        throw(ArgumentError("sizes, conductivities and heat capacity must be positive"))
    major_radius > radius || throw(ArgumentError("major_radius must be larger than radius"))
    h_side >= 0 || throw(ArgumentError("the heat transfer coefficient must be non-negative"))
    oversample >= 1 || throw(ArgumentError("oversample must be >= 1"))
    # Exact for the degree 2N oversample + 1: a product of modes times h.
    degree = ceil(Int, 2 * oversample * N) + 1
    nr, nθ = cld(degree + 4, 4), 2 * cld(degree + 1, 2)
    nφ = 2 * nextprod((2, 3, 5), cld(ceil(Int, 2 * oversample * K) + 1, 2))
    return SolidTorusDomain(N, K, nr, nθ, nφ, major_radius, radius, k_r, k_φ, heat_capacity, h_side)
end

_ring_biot(d) = d.h_side * d.radius / d.k_r
_ring_orders(N, parity) = (parity - 1):N        # 1: cos(mθ), m = 0:N;  2: sin(mθ), m = 1:N
_ring_wave(parity, m, θ) = parity == 1 ? cos.(m .* θ) : sin.(m .* θ)
_ring_turn(parity, m, θ) = parity == 1 ? -m .* sin.(m .* θ) : m .* cos.(m .* θ)
_ring_norm(m) = m == 0 ? 1 / sqrt(2π) : 1 / sqrt(π)

function _ring_disc(d)
    ρ, w = _cylinder_disc_rule(cld(d.N, 2) + 1)
    Bi = _ring_biot(d)
    return map(0:d.N) do m
        _cylinder_modes(_cylinder_disc_functions(m, d.N, ρ)[1], w, _cylinder_disc_stiffness(m, d.N), [Bi]; conserved = m == 0 && Bi == 0)
    end
end

# Flat-disc modes of one parity at points of the unit disc, with ∂ρ and ∂θ/ρ, one column per
# mode, and the same for the harmonic functions ρ^m cos(mθ) or ρ^m sin(mθ).
function _ring_section(disc, N, parity, ρ, θ)
    tables = map(_ring_orders(N, parity)) do m
        P, dP = _cylinder_disc_functions(m, N, ρ)
        X, c = disc[m + 1].X, _ring_norm(m)
        wave = _ring_wave(parity, m, θ)
        turn = _ring_turn(parity, m, θ) ./ ρ
        modes = (c .* wave .* (P * X), c .* wave .* (dP * X), c .* turn .* (P * X))
        walls = (wave .* P[:, 1], wave .* dP[:, 1], turn .* P[:, 1])
        (modes, walls)
    end
    join_(i, j) = reduce(hcat, [t[i][j] for t in tables])
    return ntuple(j -> join_(1, j), 3), ntuple(j -> join_(2, j), 3)
end

# Matrices of the weak form in that basis: `A + κ² B` and `M`, κ² = (k_φ/k_r)(kε)², and the
# same products of the modes with the harmonic functions.
function _ring_forms(d, disc, parity)
    ε, Bi = d.radius / d.major_radius, _ring_biot(d)
    # 1/h is the only factor that is not a polynomial: its expansion falls by e^-acosh(1/ε)
    # per degree.
    degree = 2 * d.N + 1 + ceil(Int, 36 / acosh(1 / ε))
    nr, nθ = cld(degree + 4, 4), degree + 1
    x, w = _cylinder_disc_rule(nr)
    ρ, θ = repeat(x, nθ), repeat(2π .* (0:(nθ - 1)) ./ nθ; inner = nr)
    W, h = repeat(w, nθ) .* (2π / nθ), 1 .+ ε .* ρ .* cos.(θ)
    (V, Vρ, Vθ), (U, Uρ, Uθ) = _ring_section(disc, d.N, parity, ρ, θ)
    stiffness(X, Y) = Vρ' * (W .* h .* X) .+ Vθ' * (W .* h .* Y)
    A, B, M = stiffness(Vρ, Vθ), V' * (W ./ h .* V), V' * (W .* h .* V)
    if isfinite(Bi)
        wall = nr:nr:(nr * nθ)
        A .+= (Bi * 2π / nθ) .* (V[wall, :]' * (h[wall] .* V[wall, :]))
    end
    return (; A, B, M, A_wall = stiffness(Uρ, Uθ), B_wall = V' * (W ./ h .* U), M_wall = V' * (W .* h .* U))
end

# K x = λ M x with X'MX = 1 and λ ascending, as in `_cylinder_modes`. If `conserved`, the
# first basis function is the constant and has λ = 0.
function _ring_modes(K, M; conserved)
    B = K .+ M
    scale = 1 ./ sqrt.(diag(B))
    X = scale .* eigen(Symmetric(scale .* M .* scale'), Symmetric(scale .* B .* scale')).vectors[:, end:-1:1]
    X ./= sqrt.(sum(X .* (M * X); dims = 1))
    X = X * (3I - X' * M * X) / 2
    conserved && (X[:, 1] = [i == 1 ? 1 / sqrt(M[1, 1]) : 0.0 for i in axes(M, 1)])
    λ = vec(sum(X .* (K * X); dims = 1))
    conserved && (λ[1] = 0)
    return λ, X
end

# The modes of one parity. Wall data enter through G, their integrals against cos(mθ) or
# sin(mθ): `load * G` is the forcing of the modes, and the lift is the field with section
# coefficients `lift * G` plus `harmonics * G`.
struct SolidTorusPart{A1, A2, A3}
    range::UnitRange{Int}           # rows of the coefficients
    blocks::Vector{UnitRange{Int}}  # rows of `section` for each order m
    wave::A2                        # (nθ, orders): cos(mθ) or sin(mθ)
    turn::A2                        # its derivative
    values::A3                      # (nr, n, orders): basis in r, and its derivative
    dr::A3
    dθ::A3                          # values / r
    modes::A3                       # (n, n, K+1)
    load::A3                        # (n, orders, K+1)
    lift::A3                        # the same, or no columns for finite h_side
    harmonics::A3                   # (nr, 1, orders): ρ^m
    wall_adjoint::A2                # (orders, nθ)
    angular::A3                     # scratch from here on, (nr, 2(K+1), orders)
    radial::A1
    section::A2                     # (n, 2(K+1)): real and imaginary part of k = 0, of k = 1, ...
    modal::A2
end

struct SolidTorusPlan{T, A3, A2, A4, C3, C2, P, FP, BP} <: AbstractSpectralPlan
    domain::SolidTorusDomain
    threaded::Bool
    disc::Vector{CylinderModes}
    parts::P                # cos and sin
    eigenvalues::A2
    dφ::C2
    r::A3
    θ::A3
    φ::A3
    h::A3                   # distance from the ring's axis over major_radius
    quadrature::A3
    weight::A3              # of the section, for analyze, (nr, 1, nθ)
    toroidal_adjoint::A2    # (nφ, 2(K+1))
    rfft::FP
    brfft::BP
    grid::A3                # scratch from here on
    fourier::C3
    packed::A4              # (nr, 2, K+1, nθ)
end

gridsize(p::SolidTorusPlan) = size(p.grid)
coeffsize(p::SolidTorusPlan) = size(p.eigenvalues)
"`laplacian_eigenvalues(p::SolidTorusPlan)`: eigenvalues of the conduction operator over the heat capacity."
laplacian_eigenvalues(p::SolidTorusPlan) = p.eigenvalues
derivative_symbols(p::SolidTorusPlan) = (; ∂φ = p.dφ)
"`nodes(p::SolidTorusPlan)`: `(r, θ, φ)`, in the order of the grid dimensions."
nodes(p::SolidTorusPlan) = (p.r, p.θ, p.φ)
quadrature_weights(p::SolidTorusPlan) = p.quadrature

function cartesian_nodes(p::SolidTorusPlan)
    R = eltype(p.r)(p.domain.major_radius) .* p.h
    return R .* cos.(p.φ), R .* sin.(p.φ), p.r .* sin.(p.θ) .* one.(p.φ)
end

"""
    plan(d::SolidTorusDomain, ArrayType = Array, T = Float64; fft = FFTL,
         threaded = Threads.nthreads() > 1 && d.N >= 24)

Coefficients have size `(n, K+1)`: modes of the section, first those even in `Z`, then the
odd ones, each in order of increasing decay rate, for each toroidal wavenumber. A plan owns
scratch buffers and must not be used from two tasks at once. `threaded` (`Array` only)
splits the products with the eigenvectors over `Threads.nthreads()` tasks; other products use
the threads of BLAS.

Transforms on other array types use only `mul!` and broadcasting, `PermutedDimsArray`
included, which is tested on `JLArray` but has not been run on a GPU. Such a run needs a plan with
`CuArray`, `CUDA.allowscalar(false)`, a real transform along the third dimension from `fft`
(`FFTL` or `CUDA.CUFFT`), memory for the eigenvectors (see `SolidTorusDomain`) and wall data
and fields on the device. Tables are built on the host. Expect the `2(K+1)` products with
single eigenvector matrices and the `2N+1` with radial tables, one small kernel launch each, to
limit the speed; a batched product (`CUDA.CUBLAS.gemm_batched!`) would replace the former.
"""
function plan(
        d::SolidTorusDomain, ::Type{ArrayType} = Array, ::Type{T} = Float64; fft = FFTL,
        threaded::Bool = Threads.nthreads() > 1 && d.N >= 24,
    ) where {ArrayType <: AbstractArray, T <: AbstractFloat}
    (; N, K, nr, nθ, nφ, major_radius, radius, k_r, k_φ, heat_capacity) = d
    flush = sqrt(floatmin(T))
    backend(x) = ArrayType(T.(ifelse.(abs.(x) .< flush, 0.0, x)))
    Bi, ε = _ring_biot(d), radius / major_radius
    disc = _ring_disc(d)
    ρ, wρ = _cylinder_disc_rule(nr)
    θ, φ = 2π .* (0:(nθ - 1)) ./ nθ, 2π .* (0:(nφ - 1)) ./ nφ
    h = 1 .+ ε .* ρ .* cos.(θ')
    size_ = radius * sqrt(major_radius)      # S_ki = (function on the unit disc) / size_

    last_row, eigenvalues = 0, Matrix{Float64}[]
    parts = map((1, 2)) do parity
        forms = _ring_forms(d, disc, parity)
        orders = _ring_orders(N, parity)
        counts = [length(disc[m + 1].λ) for m in orders]
        n, stops = sum(counts), cumsum(counts)
        V, dV, U = zeros(nr, maximum(counts), length(orders)), zeros(nr, maximum(counts), length(orders)), zeros(nr, 1, length(orders))
        for (i, m) in enumerate(orders)
            P, dP = _cylinder_disc_functions(m, N, ρ)
            V[:, 1:counts[i], i], dV[:, 1:counts[i], i] = _ring_norm(m) .* (P * disc[m + 1].X), _ring_norm(m) .* (dP * disc[m + 1].X)
            U[:, 1, i] = P[:, 1]
        end
        wave = reduce(hcat, [_ring_wave(parity, m, θ) for m in orders])
        turn = reduce(hcat, [_ring_turn(parity, m, θ) for m in orders])
        λ, X, load = zeros(n, K + 1), zeros(n, n, K + 1), zeros(n, length(orders), K + 1)
        lift = zeros(n, isinf(Bi) ? length(orders) : 0, K + 1)
        # Bubbles vanish at the wall and the wall function is 1 there.
        trace = reduce(hcat, [_ring_norm(m) .* (orders .== m) .* disc[m + 1].X[1:1, :] for m in orders])
        for k in 0:K
            κ² = k_φ / k_r * (k * ε)^2
            λ[:, k + 1], X_ = _ring_modes(forms.A .+ κ² .* forms.B, forms.M; conserved = parity == 1 && Bi == 0 && k == 0)
            X[:, :, k + 1] = X_
            if isinf(Bi)
                overlap = X_' * forms.M_wall
                load[:, :, k + 1] = (λ[:, k + 1] .* overlap .- X_' * (forms.A_wall .+ κ² .* forms.B_wall)) .*
                    (k_r / (heat_capacity * radius^2) * size_)
                lift[:, :, k + 1] = -size_ .* (X_ * overlap)
            else
                load[:, :, k + 1] = X_' * trace' .* (sqrt(major_radius) / heat_capacity)
            end
        end
        push!(eigenvalues, λ)
        adjoint_ = isinf(Bi) ? wave' .* [m == 0 ? 1 : 2 for m in orders] ./ nθ : wave' .* h[end:end, :] .* (2π / nθ)
        range = (last_row + 1):(last_row += n)
        SolidTorusPart(
            range, UnitRange.(stops .- counts .+ 1, stops), backend(wave), backend(turn),
            backend(V ./ size_), backend(dV ./ (size_ * radius)), backend(V ./ (size_ * radius .* ρ)), backend(X),
            backend(load), backend(lift), backend(U), backend(adjoint_), backend(zeros(nr, 2(K + 1), length(orders))),
            backend(zeros(maximum(counts) * 2(K + 1))), backend(zeros(n, 2(K + 1))), backend(zeros(n, 2(K + 1))),
        )
    end

    grid = ArrayType(zeros(T, nr, nθ, nφ))
    fourier = ArrayType(zeros(Complex{T}, nr, nθ, nφ ÷ 2 + 1))
    λ = -k_r / (heat_capacity * radius^2) .* reduce(vcat, eigenvalues)
    section = wρ .* h .* (2π / nθ * radius^2 * major_radius)
    toroidal = reduce(hcat, [[cos.(k .* φ) -sin.(k .* φ)] for k in 0:K]) .* (sqrt(2π) / nφ)
    fields = (
        d, threaded, disc, parts, backend(λ), ArrayType(Complex{T}.(im .* (0:K)' .* one.(λ))),
        backend(reshape(radius .* ρ, :, 1, 1)), backend(reshape(θ, 1, :, 1)), backend(reshape(φ, 1, 1, :)),
        backend(reshape(h, nr, nθ, 1)), backend(reshape(section .* (2π / nφ), nr, nθ, 1)), backend(reshape(section .* (sqrt(2π) / nφ), nr, 1, nθ)),
        backend(toroidal), real_plans(fft, grid, fourier, 3)..., grid, fourier, backend(zeros(nr, 2, K + 1, nθ)),
    )
    return SolidTorusPlan{
        T, typeof(grid), typeof(fields[5]), typeof(fields[end]), typeof(fourier), typeof(fields[6]),
        typeof(parts), typeof(fields[14]), typeof(fields[15]),
    }(fields...)
end

_ring_columns(k) = (2k + 1):(2k + 2)
_ring_packed(p) = reshape(p.packed, :, size(p.packed, 4))
_ring_angular(part) = reshape(part.angular, :, size(part.angular, 3))

# out[:, k] = tables[:, :, k] * in[:, k] for each wavenumber, or with the transposed tables.
function _ring_apply!(out, tables, in, ::Bool; adjoint = false)
    for k in 0:(size(tables, 3) - 1)
        table = view(tables, :, :, k + 1)
        mul!(view(out, :, _ring_columns(k)), adjoint ? transpose(table) : table, view(in, :, _ring_columns(k)))
    end
    return out
end
function _ring_apply!(out::Matrix, tables::Array, in::Matrix, threaded::Bool; adjoint = false)
    kernel! = adjoint ? _ring_adjoint_kernel! : _ring_kernel!
    if threaded
        Threads.@threads for k in axes(tables, 3)
            kernel!(out, tables, in, k)
        end
    else
        foreach(k -> kernel!(out, tables, in, k), axes(tables, 3))
    end
    return out
end

# Four columns of the table at a time.
function _ring_adjoint_kernel!(out::Matrix{T}, tables, in, k) where {T}
    rows, columns = axes(tables, 1), size(tables, 2)
    re, im_ = _ring_columns(k - 1)
    j = 1
    @inbounds while j + 3 <= columns
        r1 = r2 = r3 = r4 = i1 = i2 = i3 = i4 = zero(T)
        @simd for i in rows
            x, y = in[i, re], in[i, im_]
            t1, t2, t3, t4 = tables[i, j, k], tables[i, j + 1, k], tables[i, j + 2, k], tables[i, j + 3, k]
            r1, r2, r3, r4 = muladd(t1, x, r1), muladd(t2, x, r2), muladd(t3, x, r3), muladd(t4, x, r4)
            i1, i2, i3, i4 = muladd(t1, y, i1), muladd(t2, y, i2), muladd(t3, y, i3), muladd(t4, y, i4)
        end
        out[j, re], out[j + 1, re], out[j + 2, re], out[j + 3, re] = r1, r2, r3, r4
        out[j, im_], out[j + 1, im_], out[j + 2, im_], out[j + 3, im_] = i1, i2, i3, i4
        j += 4
    end
    @inbounds for l in j:columns
        x = y = zero(T)
        @simd for i in rows
            x, y = muladd(tables[i, l, k], in[i, re], x), muladd(tables[i, l, k], in[i, im_], y)
        end
        out[l, re], out[l, im_] = x, y
    end
    return nothing
end
function _ring_kernel!(out::Matrix{T}, tables, in, k) where {T}
    rows, columns = axes(tables, 1), size(tables, 2)
    re, im_ = _ring_columns(k - 1)
    fill!(view(out, :, re:im_), zero(T))
    j = 1
    @inbounds while j + 3 <= columns
        r1, r2, r3, r4 = in[j, re], in[j + 1, re], in[j + 2, re], in[j + 3, re]
        i1, i2, i3, i4 = in[j, im_], in[j + 1, im_], in[j + 2, im_], in[j + 3, im_]
        @simd ivdep for i in rows
            t1, t2, t3, t4 = tables[i, j, k], tables[i, j + 1, k], tables[i, j + 2, k], tables[i, j + 3, k]
            out[i, re] = muladd(t4, r4, muladd(t3, r3, muladd(t2, r2, muladd(t1, r1, out[i, re]))))
            out[i, im_] = muladd(t4, i4, muladd(t3, i3, muladd(t2, i2, muladd(t1, i1, out[i, im_]))))
        end
        j += 4
    end
    @inbounds for l in j:columns
        x, y = in[l, re], in[l, im_]
        @simd ivdep for i in rows
            out[i, re] = muladd(tables[i, l, k], x, out[i, re])
            out[i, im_] = muladd(tables[i, l, k], y, out[i, im_])
        end
    end
    return nothing
end

# Between `part.angular` and `part.section`, order by order. The rows of one order are not
# contiguous in `section`, so they go through a buffer.
_ring_buffer(part, rows) = (columns = size(part.section, 2); reshape(view(part.radial, 1:(length(rows) * columns)), length(rows), columns))
function _ring_radial_adjoint!(part)
    for (i, rows) in enumerate(part.blocks)
        isempty(rows) && continue
        buffer = _ring_buffer(part, rows)
        mul!(buffer, transpose(view(part.values, :, eachindex(rows), i)), view(part.angular, :, :, i))
        view(part.section, rows, :) .= buffer
    end
end
function _ring_radial!(part, table)
    for (i, rows) in enumerate(part.blocks)
        if isempty(rows)
            fill!(view(part.angular, :, :, i), 0)
            continue
        end
        buffer = _ring_buffer(part, rows)
        buffer .= view(part.section, rows, :)
        mul!(view(part.angular, :, :, i), view(table, :, eachindex(rows), i), buffer)
    end
end

_ring_check(p, u, a) = (size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"));
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))")))

# Coefficients of both parts from their `modal` buffers.
function _ring_unpack!(a, p)
    for part in p.parts
        modal = reshape(part.modal, size(part.modal, 1), 2, :)
        view(a, part.range, :) .= complex.(view(modal, :, 1, :), view(modal, :, 2, :))
    end
    return a
end

function analyze!(a, p::SolidTorusPlan, u)
    _ring_check(p, u, a)
    p.grid .= u
    mul!(p.fourier, p.rfft, p.grid)
    spectrum = PermutedDimsArray(view(p.fourier, :, :, 1:(p.domain.K + 1)), (1, 3, 2))
    view(p.packed, :, 1, :, :) .= p.weight .* real.(spectrum)
    view(p.packed, :, 2, :, :) .= p.weight .* imag.(spectrum)
    for part in p.parts
        mul!(_ring_angular(part), _ring_packed(p), part.wave)
        _ring_radial_adjoint!(part)
        _ring_apply!(part.modal, part.modes, part.section, p.threaded; adjoint = true)
    end
    return _ring_unpack!(a, p)
end

# Grid values of the section fields in `p.packed`.
function _ring_to_grid!(u, p::SolidTorusPlan{T}) where {T}
    fill!(p.fourier, 0)
    spectrum = PermutedDimsArray(view(p.fourier, :, :, 1:(p.domain.K + 1)), (1, 3, 2))
    spectrum .= T(1 / sqrt(2π)) .* complex.(view(p.packed, :, 1, :, :), view(p.packed, :, 2, :, :))
    mul!(p.grid, p.brfft, p.fourier)
    u .= p.grid
    return u
end

function _ring_synthesize!(u, p, a, table, wave = :wave)
    fill!(p.packed, 0)
    for part in p.parts
        modal = reshape(part.modal, size(part.modal, 1), 2, :)
        view(modal, :, 1, :) .= real.(view(a, part.range, :))
        view(modal, :, 2, :) .= imag.(view(a, part.range, :))
        _ring_apply!(part.section, part.modes, part.modal, p.threaded)
        _ring_radial!(part, getfield(part, table))
        mul!(_ring_packed(p), _ring_angular(part), transpose(getfield(part, wave)), true, true)
    end
    return _ring_to_grid!(u, p)
end

function synthesize!(u, p::SolidTorusPlan, a)
    _ring_check(p, u, a)
    return _ring_synthesize!(u, p, a, :values)
end

"`analyze(p::SolidTorusPlan, u)`: L² projection of `u` onto the modes, which vanish on the wall if `h_side = Inf`."
analyze(p::SolidTorusPlan{T}, u) where {T} = analyze!(similar(u, Complex{T}, coeffsize(p)), p, u)
synthesize(p::SolidTorusPlan{T}, a) where {T} = synthesize!(similar(a, T, gridsize(p)), p, a)

"`gradient(p::SolidTorusPlan, a)`: grid components `(∂r, ∂θ/r, ∂φ/R)`, `R` the distance from the ring's axis. `(e_r, e_θ, e_φ)` is left-handed."
function gradient(p::SolidTorusPlan{T}, a) where {T}
    grid() = similar(a, T, gridsize(p))
    vφ = _ring_synthesize!(grid(), p, p.dφ .* a, :values)
    vφ ./= T(p.domain.major_radius) .* p.h
    return _ring_synthesize!(grid(), p, a, :dr), _ring_synthesize!(grid(), p, a, :dθ, :turn), vφ
end

"""
    evaluate(p::SolidTorusPlan, a, X, Y, Z)

Values of the modes with coefficients `a` at Cartesian points of the closed ring, on the
host. With `h_side = Inf` they vanish on the wall, see `wall_lift`.
"""
function evaluate(p::SolidTorusPlan{T}, a, X::AbstractArray, Y::AbstractArray, Z::AbstractArray) where {T}
    (; N, K, major_radius, radius) = p.domain
    a = Array(a)
    x, y, φ = vec(hypot.(X, Y)) .- major_radius, vec(Float64.(Z)), vec(atan.(Y, X))
    ρ, θ = hypot.(x, y) ./ radius, atan.(y, x)
    total = zeros(ComplexF64, length(ρ), K + 1)
    for (parity, part) in enumerate(p.parts)
        modes = Array(part.modes)
        c = reduce(hcat, [modes[:, :, k] * a[part.range, k] for k in 1:(K + 1)])
        total .+= _ring_section(p.disc, N, parity, ρ, θ)[1][1] * c
    end
    waves = [(k == 0 ? 1 : 2) * cis(k * angle) for angle in φ, k in 0:K]
    return reshape(T.(vec(sum(real.(total .* waves); dims = 2)) ./ (radius * sqrt(2π * major_radius))), size(Z))
end

function _ring_data(p, g)
    dims = gridsize(p)[2:3]
    g isa Number && return fill!(similar(p.grid, dims), g)
    size(g) == dims || throw(DimensionMismatch("wall data must have size $dims"))
    return g
end

"""
    wall_load(p::SolidTorusPlan; side = nothing, flux = nothing)

Coefficients of the forcing by wall data: `∂t a = λ a + wall_load`. `side` is the far-side
temperature `g` (the temperature itself for `h_side = Inf`) and `flux` a heat flow `q` INTO
the ring per area, each a number or an array of size `(nθ, nφ)`.
"""
function wall_load(p::SolidTorusPlan{T}; side = nothing, flux = nothing) where {T}
    h = p.domain.h_side
    isinf(h) && flux !== nothing && throw(ArgumentError("a wall with fixed temperature takes no flux"))
    b = fill!(similar(p.fourier, coeffsize(p)), 0)
    side === flux === nothing && return b
    inflow = isinf(h) ? _ring_data(p, side) :
        (side === nothing ? false : T(h) .* _ring_data(p, side)) .+ (flux === nothing ? false : _ring_data(p, flux))
    G = inflow * p.toroidal_adjoint
    foreach(part -> _ring_apply!(part.modal, part.load, part.wall_adjoint * G, false), p.parts)
    return _ring_unpack!(b, p)
end

"`wall_source(p::SolidTorusPlan; side, flux)`: grid field whose coefficients are `wall_load`, for use in `nonlinear!`."
wall_source(p::SolidTorusPlan; walls...) = synthesize(p, wall_load(p; walls...))

"`wall_lift(p::SolidTorusPlan; side)`: grid values of the part of `T` that carries fixed wall temperatures, `T = synthesize(p, a) + wall_lift(p; side)`. Zero for finite `h_side`."
function wall_lift(p::SolidTorusPlan; side = nothing, flux = nothing)
    u = fill!(similar(p.grid), 0)
    isinf(p.domain.h_side) && side !== nothing || return u
    G = _ring_data(p, side) * p.toroidal_adjoint
    fill!(p.packed, 0)
    for part in p.parts
        data = part.wall_adjoint * G
        _ring_apply!(part.section, part.lift, data, false)
        _ring_radial!(part, part.values)
        part.angular .+= part.harmonics .* reshape(permutedims(data), 1, size(data, 2), :)
        mul!(_ring_packed(p), _ring_angular(part), transpose(part.wave), true, true)
    end
    return _ring_to_grid!(u, p)
end

"""
    solve_poisson(p::SolidTorusPlan, f; side = nothing, flux = nothing, shift = 0)

Solution of `𝓛T - shift T = f`, `𝓛` the conduction operator over the heat capacity, with
wall data as in `wall_load`. The steady temperature for a heat source `q` is
`solve_poisson(p, -q ./ c)`. With an insulated wall and no shift the solution has zero mean,
and an imbalance between `f` and `flux` is dropped with a warning.
"""
function solve_poisson(p::SolidTorusPlan{T}, f; shift = 0, walls...) where {T}
    λ, d = laplacian_eigenvalues(p), p.domain
    a = analyze(p, f)
    isempty(walls) || (a .-= wall_load(p; walls...))
    if d.h_side == 0 && shift == 0
        excess = real(sum(view(a, 1:1, 1:1)))
        abs(excess) > sqrt(eps(T)) * sqrt(sum(abs2, a)) &&
            @warn "solve_poisson: source and wall flux do not balance; the mean is ignored" mean = excess / sqrt(2π^2 * d.radius^2 * d.major_radius)
    end
    a .= ifelse.(λ .== T(shift), zero(eltype(a)), a ./ (λ .- T(shift)))
    u = synthesize(p, a)
    isinf(d.h_side) && !isempty(walls) && (u .+= wall_lift(p; walls...))
    return u
end

"""
    solid_torus_problem(p; source! = nothing, side = nothing, flux = nothing, params = nothing)

`SpectralProblem` for heat conduction in the ring, as `cylinder_problem`: `side` and `flux`
are as in `wall_load` or functions of time, and `source!(q, T, ctx, params, t)` writes the heat
source per volume. For `h_side = Inf` add `wall_lift` to the fields that `solve` returns.
"""
function solid_torus_problem(p::SolidTorusPlan{T}; source! = nothing, side = nothing, flux = nothing, params = nothing) where {T}
    at(g, t) = g isa Function ? g(t) : g
    walls(t) = (; side = at(side, t), flux = at(flux, t))
    driven = !(side === flux === nothing)
    lifted = side !== nothing && isinf(p.domain.h_side)
    c = T(p.domain.heat_capacity)
    function nonlinear!(dU, U, ctx, params, t)
        if source! !== nothing
            source!(dU[1], lifted ? U[1] .+ wall_lift(p; walls(t)...) : U[1], ctx, params, t)
            dU[1] ./= c
        end
        driven && (dU[1] .+= wall_source(p; walls(t)...))
        return nothing
    end
    return SpectralProblem(p, 1; symbol = (λ, ds, _) -> (λ,), nonlinear! = driven || source! !== nothing ? nonlinear! : nothing, params)
end
