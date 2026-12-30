# Unit 2-sphere: Gauss-Legendre colatitudes, equispaced longitudes, orthonormal
# harmonics Y_l^m = P̄_l^m(cos θ) e^{imφ} with the Condon-Shortley phase. A real
# field is u = Σ_l a[l,0] Y_l^0 + 2 Re Σ_{m>0,l} a[l,m] Y_l^m, so
# ∫u² = Σ_l |a[l,0]|² + 2 Σ_{m>0} |a[l,m]|².

using FastGaussQuadrature: gausslegendre
using LinearAlgebra: mul!
using KernelAbstractions: @kernel, @index, @Const, get_backend

export SphereDomain, cartesian_nodes, evaluate

struct SphereDomain <: AbstractSpectralDomain
    L::Int
    nlat::Int
    nlon::Int
end

"""
    SphereDomain(L; oversample = 1)

Harmonics up to degree `L`. The grid integrates degree `2 oversample L` exactly,
with `nlat >= oversample L + 1/2` (rounded up to even) Gauss nodes and `nlon >=
2 oversample L + 1` (rounded up to an even 2-3-5 smooth number) longitudes. As on
the torus, `oversample = (p+1)/2` dealiases a degree-`p` polynomial nonlinearity.
"""
function SphereDomain(L::Integer; oversample::Real = 1)
    L >= 0 || throw(ArgumentError("L must be non-negative"))
    oversample >= 1 || throw(ArgumentError("oversample must be >= 1"))
    degree = ceil(Int, 2 * oversample * L)
    nlat = 2 * max(1, cld(degree + 1, 4))
    nlon = 2 * nextprod((2, 3, 5), max(1, cld(degree + 1, 2)))
    return SphereDomain(L, nlat, nlon)
end

# `K` selects the transform kernels: `:loops` (hand-written, `Array`), `:kernel`
# (KernelAbstractions) or `:generic` (broadcasting and `mul!` only).
struct SpherePlan{K, T, P, E, F, W, FP, BP, S, R, C, D, G, M, K2} <: AbstractSpectralPlan
    domain::SphereDomain
    ntasks::Int
    table::P                  # P̄ at the northern nodes, l = m:L+1, even l-m first
    offsets::Vector{Int}      # start of each order's block in `table`
    koffsets::K2              # `offsets` on the backend, :kernel only
    firstrow::Vector{Int}     # rows before this are negligible for the order
    even::E                   # (nlat/2, re/im, L+1): parts symmetric about the equator
    odd::E
    fourier::F                # not :loops
    grid::W                   # not :loops
    rfft::FP
    brfft::BP
    scratch::S                # per task (row, spectra, FFT plans), :loops only
    gather::R                 # :generic only
    weights::D                # (nlat/2,) Gauss weights times 2π/nlon
    extended::C               # (L+2, L+1) coefficient scratch for derivatives
    extended2::C
    eigenvalues::G
    dφ::M
    dθlower::G                # ∂θ and divergence recurrence multipliers
    dθupper::G
    divupper::G
    divlower::G
    sinθ::D
    θ::G
    φ::G
    quadrature::G
end

gridsize(p::SpherePlan) = (p.domain.nlat, p.domain.nlon)
coeffsize(p::SpherePlan) = (p.domain.L + 1, p.domain.L + 1)
laplacian_eigenvalues(p::SpherePlan) = p.eigenvalues
derivative_symbols(p::SpherePlan) = (; ∂φ = p.dφ)
nodes(p::SpherePlan) = (p.θ, p.φ)
quadrature_weights(p::SpherePlan) = p.quadrature

"`cartesian_nodes(p)`: `(x, y, z)` grid arrays of the unit-sphere points."
function cartesian_nodes(p::SpherePlan)
    θ, φ = nodes(p)
    return sin.(θ) .* cos.(φ), sin.(θ) .* sin.(φ), cos.(θ) .* one.(φ)
end

# Associated Legendre functions: forward recursion in degree for the fully
# normalised P̄, carried in extended range (Fukushima 2012) because the seeds
# sin^m θ underflow. A value is `mantissa * 2^(960 scale)` with `scale <= 0`.

const _BIG = 2.0^960
const _SMALL = 2.0^-960
const _LIMIT = 2.0^480

_unscale(v, scale) = v * ifelse(scale == 0, 1.0, ifelse(scale == -1, _SMALL, 0.0))

# Advance the sectoral seeds P̄_{m-1}^{m-1} to P̄_m^m.
function _sectoral!(mantissa, scale, s, m)
    c = m == 0 ? 0.0 : -sqrt((2m + 1) / 2m)
    @inbounds for j in eachindex(mantissa, scale, s)
        v = m == 0 ? sqrt(1 / 4π) : c * s[j] * mantissa[j]
        small = (abs(v) < 1 / _LIMIT) & (v != 0)
        mantissa[j] = ifelse(small, v * _BIG, v)
        scale[j] = m == 0 ? 0 : scale[j] - small
    end
end

# Calls `f(l, values)` for l = m:lmax with values[j] = P̄_l^m(x[j]).
function _column!(f, m, lmax, x, mantissa, seedscale)
    previous, current, scale = zero(mantissa), copy(mantissa), copy(seedscale)
    values = _unscale.(current, scale)
    f(m, values)
    for l in (m + 1):lmax
        α = sqrt((4.0 * l^2 - 1) / (l^2 - m^2))
        β = sqrt(((l - 1.0)^2 - m^2) / (4.0 * (l - 1)^2 - 1))
        @inbounds @simd for j in eachindex(x, previous, current, scale, values)
            next = α * (x[j] * current[j] - β * previous[j])
            big = abs(next) > _LIMIT
            shrink = ifelse(big, _SMALL, 1.0)
            previous[j] = current[j] * shrink
            current[j] = next * shrink
            scale[j] += big
            values[j] = _unscale(current[j], scale[j])
        end
        f(l, values)
    end
end

# Columns of order m and parity `par` (l - m even or odd) in a table up to `lmax`.
_ncolumns(lmax, m, par) = fld(lmax - m - par, 2) + 1

function _legendre_table(::Type{T}, L, x, s) where {T}
    nh, lmax = length(x), L + 1
    offsets = cumsum([0; [nh * (lmax - m + 1) for m in 0:L]])
    table = Vector{T}(undef, offsets[end])
    firstrow = fill(nh, L + 1)

    seeds = zeros(nh, L + 1)
    scales = zeros(Int, nh, L + 1)
    mantissa, scale = zeros(nh), zeros(Int, nh)
    for m in 0:L
        _sectoral!(mantissa, scale, s, m)
        seeds[:, m + 1] = mantissa
        scales[:, m + 1] = scale
    end

    # Keeps denormals out of the kernels and bounds the truncation error.
    flush = sqrt(floatmin(T))
    negligible = eps(T) / 100
    Threads.@threads :dynamic for m in 0:L
        neven = _ncolumns(lmax, m, 0)
        first = nh
        _column!(m, lmax, x, seeds[:, m + 1], scales[:, m + 1]) do l, values
            par = isodd(l - m)
            column = par * neven + (l - m - par) ÷ 2
            out = view(table, (offsets[m + 1] + column * nh) .+ (1:nh))
            @. out = ifelse(abs(values) < flush, zero(T), T(values))
            row = findfirst(v -> abs(v) > negligible, values)
            row === nothing || (first = min(first, row))
        end
        firstrow[m + 1] = first
    end
    return table, offsets, firstrow
end

# One latitude per plan execution.
_row_plans(fft, ::Type{T}, nlon) where {T} =
    real_plans(fft, zeros(T, nlon), zeros(Complex{T}, nlon ÷ 2 + 1), 1)

"""
    plan(d::SphereDomain, ArrayType = Array, T = Float64; threaded, kernels = :auto, fft = FFTL)

`kernels = :auto` picks `:loops` for `Array` and `:kernel` otherwise. `:kernel`
runs each Legendre step as one KernelAbstractions kernel; `:generic` uses only
broadcasting and `mul!`, for array types without a KernelAbstractions backend.
`threaded` (`:loops` only) splits transforms over `Threads.nthreads()` tasks;
threaded transforms allocate task objects, serial ones do not allocate. A plan
owns scratch buffers and must not be used from two tasks at once. The Fourier
step uses FFTL on every array type unless `fft` names another backend.
"""
function plan(
        d::SphereDomain, ::Type{ArrayType} = Array, ::Type{T} = Float64;
        threaded::Bool = Threads.nthreads() > 1 && d.L >= 32, kernels::Symbol = :auto, fft = FFTL,
    ) where {ArrayType <: AbstractArray, T <: AbstractFloat}
    kernels in (:auto, :loops, :kernel, :generic) ||
        throw(ArgumentError("kernels must be :auto, :loops, :kernel or :generic"))
    (; L, nlat, nlon) = d
    nh, nfreq = nlat ÷ 2, nlon ÷ 2 + 1
    mode = kernels !== :auto ? kernels : ArrayType <: Array ? :loops : :kernel
    fast = mode === :loops
    fast && !(ArrayType <: Array) && throw(ArgumentError("kernels = :loops needs Array"))
    ntasks = fast && threaded ? Threads.nthreads() : 1

    z, w = gausslegendre(nlat)
    reverse!(z)                          # θ ascending
    reverse!(w)
    s = @. sqrt((1 - z) * (1 + z))
    table, offsets, firstrow = _legendre_table(T, L, z[1:nh], s[1:nh])

    backend(x) = ArrayType(x)
    zeroed(S, dims...) = backend(zeros(S, dims...))

    degrees = 0:L
    orders = (0:L)'
    mask = degrees .>= orders
    # ε_l^m = sqrt((l² - m²) / (4l² - 1)), zero where l <= m
    ε(l, m) = l > m ? sqrt((l^2 - m^2) / (4l^2 - 1)) : 0.0
    real_table(f, rows, cols) = backend(T[f(l, m) for l in rows, m in cols])
    dθlower = real_table((l, m) -> l > m ? (l - 1) * ε(l, m) : 0.0, 1:(L + 1), 0:L)
    dθupper = real_table((l, m) -> l >= m ? (l + 2) * ε(l + 1, m) : 0.0, 0:(L - 1), 0:L)
    divupper = real_table((l, m) -> l >= m ? l * ε(l + 1, m) : 0.0, 0:L, 0:L)
    divlower = real_table((l, m) -> l >= m ? (l + 1) * ε(l, m) : 0.0, 1:L, 0:L)

    if fast
        fourier = grid = gather = nothing
        # Plans are per task too: a backend may give a plan its own work buffers.
        rfft = brfft = nothing
        scratch = [
            (zeros(T, nlon), zeros(Complex{T}, nfreq), zeros(Complex{T}, nfreq), _row_plans(fft, T, nlon)...)
                for _ in 1:ntasks
        ]
    else
        fourier = zeroed(Complex{T}, nlat, nfreq)
        grid = zeroed(T, nlat, nlon)
        gather = mode === :generic ? zeroed(T, 2 * (L + 2)) : nothing
        rfft, brfft = real_plans(fft, zeroed(T, nlat, nlon), zeroed(Complex{T}, nlat, nfreq), 2)
        scratch = nothing
    end

    ptable = backend(table)
    even = zeroed(T, nh, 2, L + 1)
    odd = zeroed(T, nh, 2, L + 1)
    weights = backend(T.(w[1:nh] .* (2π / nlon)))
    extended = zeroed(Complex{T}, L + 2, L + 1)
    extended2 = zeroed(Complex{T}, L + 2, L + 1)
    eigenvalues = backend(T.(-degrees .* (degrees .+ 1) .* mask))
    dφ = backend(Complex{T}.(im .* orders .* mask))
    sinθ = backend(T.(s))
    θ = backend(reshape(T.(acos.(z)), nlat, 1))
    φ = backend(reshape(T[2π * k / nlon for k in 0:(nlon - 1)], 1, nlon))
    quadrature = backend(reshape(T.(w .* (2π / nlon)), nlat, 1))

    koffsets = mode === :kernel ? backend(offsets) : nothing

    fields = (
        d, ntasks, ptable, offsets, koffsets, firstrow, even, odd, fourier, grid, rfft, brfft, scratch,
        gather, weights, extended, extended2, eigenvalues, dφ, dθlower, dθupper, divupper,
        divlower, sinθ, θ, φ, quadrature,
    )
    types = map(typeof, (ptable, even, fourier, grid, rfft, brfft, scratch, gather, extended, weights, eigenvalues, dφ, koffsets))
    return SpherePlan{mode, T, types...}(fields...)
end

# Run `f(task, i)` for i in 1:n. Interleaving balances the triangular Legendre
# loop; contiguous chunks avoid false sharing in the Fourier loop.
function _foreach(f::F, ntasks, n; interleave) where {F}
    if ntasks == 1
        for i in 1:n
            f(1, i)
        end
    else
        _foreach_threaded(f, ntasks, n, interleave)
    end
    return nothing
end

function _foreach_threaded(f::F, ntasks, n, interleave) where {F}
    Threads.@threads :dynamic for t in 1:ntasks
        range = interleave ? (t:ntasks:n) : ((div((t - 1) * n, ntasks) + 1):div(t * n, ntasks))
        for i in range
            f(t, i)
        end
    end
end

# Grid -> weighted even/odd Fourier parts.
function _fourier_forward!(p::SpherePlan{:loops}, u)
    (; L, nlat) = p.domain
    E, O = p.even, p.odd
    _foreach(p.ntasks, nlat ÷ 2; interleave = false) do t, j
        row, north, south, rfft, _ = p.scratch[t]
        @inbounds for n in eachindex(row)
            row[n] = u[j, n]
        end
        mul!(north, rfft, row)
        @inbounds for n in eachindex(row)
            row[n] = u[nlat + 1 - j, n]
        end
        mul!(south, rfft, row)
        w = p.weights[j]
        @inbounds for m in 1:(L + 1)
            E[j, 1, m] = w * (real(north[m]) + real(south[m]))
            E[j, 2, m] = w * (imag(north[m]) + imag(south[m]))
            O[j, 1, m] = w * (real(north[m]) - real(south[m]))
            O[j, 2, m] = w * (imag(north[m]) - imag(south[m]))
        end
    end
end

function _fourier_backward!(u, p::SpherePlan{:loops})
    (; L, nlat) = p.domain
    E, O = p.even, p.odd
    _foreach(p.ntasks, nlat ÷ 2; interleave = false) do t, j
        row, north, south, _, brfft = p.scratch[t]
        fill!(north, 0)
        fill!(south, 0)
        @inbounds for m in 1:(L + 1)
            north[m] = complex(E[j, 1, m] + O[j, 1, m], E[j, 2, m] + O[j, 2, m])
            south[m] = complex(E[j, 1, m] - O[j, 1, m], E[j, 2, m] - O[j, 2, m])
        end
        mul!(row, brfft, north)
        @inbounds for n in eachindex(row)
            u[j, n] = row[n]
        end
        mul!(row, brfft, south)
        @inbounds for n in eachindex(row)
            u[nlat + 1 - j, n] = row[n]
        end
    end
end

function _fourier_forward!(p::SpherePlan, u)
    (; L, nlat) = p.domain
    nh = nlat ÷ 2
    p.grid .= u
    mul!(p.fourier, p.rfft, p.grid)
    north = view(p.fourier, 1:nh, 1:(L + 1))
    south = view(p.fourier, nlat:-1:(nh + 1), 1:(L + 1))
    view(p.even, :, 1, :) .= p.weights .* (real.(north) .+ real.(south))
    view(p.even, :, 2, :) .= p.weights .* (imag.(north) .+ imag.(south))
    view(p.odd, :, 1, :) .= p.weights .* (real.(north) .- real.(south))
    view(p.odd, :, 2, :) .= p.weights .* (imag.(north) .- imag.(south))
    return nothing
end

function _fourier_backward!(u, p::SpherePlan)
    (; L, nlat) = p.domain
    nh = nlat ÷ 2
    er, ei = view(p.even, :, 1, :), view(p.even, :, 2, :)
    or, oi = view(p.odd, :, 1, :), view(p.odd, :, 2, :)
    fill!(p.fourier, 0)
    view(p.fourier, 1:nh, 1:(L + 1)) .= complex.(er .+ or, ei .+ oi)
    view(p.fourier, nlat:-1:(nh + 1), 1:(L + 1)) .= complex.(er .- or, ei .- oi)
    mul!(p.grid, p.brfft, p.fourier)
    u .= p.grid
    return nothing
end

# The Legendre step. `a` has L+1 rows, or L+2 for derivative scratch.

_block(p, m, par) =
    p.offsets[m + 1] + par * _ncolumns(p.domain.L + 1, m, 0) * (p.domain.nlat ÷ 2)

function _legendre_synthesis!(p::SpherePlan{:loops}, a)
    lmax = size(a, 1) - 1
    nh = p.domain.nlat ÷ 2
    _foreach(p.ntasks, p.domain.L + 1; interleave = true) do _, i
        m = i - 1
        for (par, out) in ((0, p.even), (1, p.odd))
            fill!(view(out, :, :, i), 0)
            _synthesis_kernel!(out, p.table, _block(p, m, par), nh, p.firstrow[i], a, m, par, _ncolumns(lmax, m, par))
        end
    end
end

function _synthesis_kernel!(out, table, offset, nh, j0, a, m, par, ncols)
    degree(k) = m + par + 2k + 1         # row in `a` of 0-based column k
    k = 0
    @inbounds while k + 4 <= ncols
        c1, c2, c3, c4 = a[degree(k), m + 1], a[degree(k + 1), m + 1], a[degree(k + 2), m + 1], a[degree(k + 3), m + 1]
        o1 = offset + k * nh
        o2, o3, o4 = o1 + nh, o1 + 2nh, o1 + 3nh
        @simd ivdep for j in j0:nh
            t1, t2, t3, t4 = table[o1 + j], table[o2 + j], table[o3 + j], table[o4 + j]
            out[j, 1, m + 1] += muladd(t1, real(c1), t2 * real(c2)) + muladd(t3, real(c3), t4 * real(c4))
            out[j, 2, m + 1] += muladd(t1, imag(c1), t2 * imag(c2)) + muladd(t3, imag(c3), t4 * imag(c4))
        end
        k += 4
    end
    @inbounds while k < ncols
        c = a[degree(k), m + 1]
        o = offset + k * nh
        @simd ivdep for j in j0:nh
            out[j, 1, m + 1] += table[o + j] * real(c)
            out[j, 2, m + 1] += table[o + j] * imag(c)
        end
        k += 1
    end
end

function _legendre_analysis!(a, p::SpherePlan{:loops})
    lmax = size(a, 1) - 1
    nh = p.domain.nlat ÷ 2
    fill!(a, 0)
    _foreach(p.ntasks, p.domain.L + 1; interleave = true) do _, i
        m = i - 1
        for (par, data) in ((0, p.even), (1, p.odd))
            _analysis_kernel!(a, p.table, _block(p, m, par), nh, p.firstrow[i], data, m, par, _ncolumns(lmax, m, par))
        end
    end
end

function _analysis_kernel!(a, table, offset, nh, j0, data, m, par, ncols)
    T = eltype(table)
    degree(k) = m + par + 2k + 1
    k = 0
    @inbounds while k + 4 <= ncols
        o1 = offset + k * nh
        o2, o3, o4 = o1 + nh, o1 + 2nh, o1 + 3nh
        r1 = r2 = r3 = r4 = i1 = i2 = i3 = i4 = zero(T)
        @simd for j in j0:nh
            t1, t2, t3, t4 = table[o1 + j], table[o2 + j], table[o3 + j], table[o4 + j]
            x, y = data[j, 1, m + 1], data[j, 2, m + 1]
            r1 = muladd(t1, x, r1)
            i1 = muladd(t1, y, i1)
            r2 = muladd(t2, x, r2)
            i2 = muladd(t2, y, i2)
            r3 = muladd(t3, x, r3)
            i3 = muladd(t3, y, i3)
            r4 = muladd(t4, x, r4)
            i4 = muladd(t4, y, i4)
        end
        a[degree(k), m + 1] = complex(r1, i1)
        a[degree(k + 1), m + 1] = complex(r2, i2)
        a[degree(k + 2), m + 1] = complex(r3, i3)
        a[degree(k + 3), m + 1] = complex(r4, i4)
        k += 4
    end
    @inbounds while k < ncols
        o = offset + k * nh
        r = i = zero(T)
        @simd for j in j0:nh
            r = muladd(table[o + j], data[j, 1, m + 1], r)
            i = muladd(table[o + j], data[j, 2, m + 1], i)
        end
        a[degree(k), m + 1] = complex(r, i)
        k += 1
    end
end

_table_block(p, m, par, ncols) =
    reshape(view(p.table, _block(p, m, par) .+ (1:(p.domain.nlat ÷ 2 * ncols))), p.domain.nlat ÷ 2, ncols)

function _legendre_synthesis!(p::SpherePlan{:generic}, a)
    lmax = size(a, 1) - 1
    for m in 0:p.domain.L, (par, out) in ((0, p.even), (1, p.odd))
        ncols = _ncolumns(lmax, m, par)
        target = view(out, :, :, m + 1)
        if ncols == 0
            fill!(target, 0)
            continue
        end
        coefficients = view(a, (m + par + 1):2:(lmax + 1), m + 1)
        c = reshape(view(p.gather, 1:(2 * ncols)), ncols, 2)
        view(c, :, 1) .= real.(coefficients)
        view(c, :, 2) .= imag.(coefficients)
        mul!(target, _table_block(p, m, par, ncols), c)
    end
    return nothing
end

function _legendre_analysis!(a, p::SpherePlan{:generic})
    lmax = size(a, 1) - 1
    fill!(a, 0)
    for m in 0:p.domain.L, (par, data) in ((0, p.even), (1, p.odd))
        ncols = _ncolumns(lmax, m, par)
        ncols == 0 && continue
        c = reshape(view(p.gather, 1:(2 * ncols)), ncols, 2)
        mul!(c, transpose(_table_block(p, m, par, ncols)), view(data, :, :, m + 1))
        view(a, (m + par + 1):2:(lmax + 1), m + 1) .= complex.(view(c, :, 1), view(c, :, 2))
    end
    return nothing
end

# The :kernel Legendre step: one launch each way. Synthesis has a work item per
# (latitude, order), analysis one per (degree, order).

@kernel function _synthesis_step!(even, odd, @Const(table), @Const(offsets), @Const(a), L)
    j, i = @index(Global, NTuple)
    @inbounds begin
        nh, lmax, m = size(even, 1), size(a, 1) - 1, i - 1
        for par in 0:1
            o = offsets[i] + par * _ncolumns(L + 1, m, 0) * nh + j
            re = im_ = zero(eltype(even))
            for l in (m + par):2:lmax
                t, c = table[o], a[l + 1, i]
                re = muladd(t, real(c), re)
                im_ = muladd(t, imag(c), im_)
                o += nh
            end
            out = par == 0 ? even : odd
            out[j, 1, i] = re
            out[j, 2, i] = im_
        end
    end
end

@kernel function _analysis_step!(a, @Const(table), @Const(offsets), @Const(even), @Const(odd), L)
    n, i = @index(Global, NTuple)
    @inbounds begin
        nh, l, m = size(even, 1), n - 1, i - 1
        re = im_ = zero(eltype(even))
        if l >= m
            par = (l - m) & 1
            o = offsets[i] + (par * _ncolumns(L + 1, m, 0) + (l - m - par) ÷ 2) * nh
            data = par == 0 ? even : odd
            for j in 1:nh
                t = table[o + j]
                re = muladd(t, data[j, 1, i], re)
                im_ = muladd(t, data[j, 2, i], im_)
            end
        end
        a[n, i] = complex(re, im_)
    end
end

function _legendre_synthesis!(p::SpherePlan{:kernel}, a)
    step! = _synthesis_step!(get_backend(p.even))
    step!(p.even, p.odd, p.table, p.koffsets, a, p.domain.L; ndrange = (p.domain.nlat ÷ 2, p.domain.L + 1))
    return nothing
end

function _legendre_analysis!(a, p::SpherePlan{:kernel})
    step! = _analysis_step!(get_backend(p.even))
    step!(a, p.table, p.koffsets, p.even, p.odd, p.domain.L; ndrange = size(a))
    return nothing
end

function analyze!(a, p::SpherePlan, u)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    return _analyze!(a, p, u)
end

function _analyze!(a, p, u)
    _fourier_forward!(p, u)
    _legendre_analysis!(a, p)
    return a
end

function synthesize!(u, p::SpherePlan, a)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    return _synthesize!(u, p, a)
end

function _synthesize!(u, p, a)
    _legendre_synthesis!(p, a)
    _fourier_backward!(u, p)
    return u
end

analyze(p::SpherePlan{K, T}, u) where {K, T} =
    analyze!(similar(u, Complex{T}, coeffsize(p)), p, u)
synthesize(p::SpherePlan{K, T}, a) where {K, T} =
    synthesize!(similar(a, T, gridsize(p)), p, a)

# ∂θ uses sin θ ∂θ P̄_l = l ε_{l+1} P̄_{l+1} - (l+1) ε_l P̄_{l-1}, so it needs one
# extra degree and the same table as the values.
function gradient(p::SpherePlan{K, T}, a) where {K, T}
    L = p.domain.L
    b = p.extended
    fill!(b, 0)
    view(b, 2:(L + 2), :) .= p.dθlower .* a
    view(b, 1:L, :) .-= p.dθupper .* view(a, 2:(L + 1), :)
    vθ = _synthesize!(similar(a, T, gridsize(p)), p, b)
    vθ ./= p.sinθ
    low = view(b, 1:(L + 1), :)
    low .= p.dφ .* a
    vφ = _synthesize!(similar(a, T, gridsize(p)), p, low)
    vφ ./= p.sinθ
    return vθ, vφ
end

# Adjoint of `gradient`: <div v, Y> = -<v, ∇Y>, evaluated with the same discrete sums.
function divergence(p::SpherePlan{K, T}, v::NTuple{2, AbstractArray}) where {K, T}
    L = p.domain.L
    A, B = p.extended, p.extended2
    _analyze!(A, p, v[1] ./ p.sinθ)
    _analyze!(B, p, v[2] ./ p.sinθ)
    out = p.dφ .* view(B, 1:(L + 1), :)
    out .-= p.divupper .* view(A, 2:(L + 2), :)
    view(out, 2:(L + 1), :) .+= p.divlower .* view(A, 1:L, :)
    return out
end

"""
    evaluate(p, a, θ, φ)
    evaluate(p, a, x, y, z)

Values of the expansion `a` at arbitrary points, given by colatitude/longitude or
by Cartesian direction, as an array shaped like the point arrays. Runs on the
host at `O(points * L^2)`.
"""
function evaluate(p::SpherePlan{K, T}, a, θ::AbstractArray, φ::AbstractArray) where {K, T}
    size(θ) == size(φ) || throw(DimensionMismatch("θ and φ must have equal size"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    coefficients = Array(a)
    θh, φh = vec(Float64.(Array(θ))), vec(Float64.(Array(φ)))
    values = zeros(Float64, length(θh))
    chunks = collect(Iterators.partition(eachindex(θh), 64))
    Threads.@threads :dynamic for chunk in chunks
        _evaluate_chunk!(view(values, chunk), coefficients, view(θh, chunk), view(φh, chunk), p.domain.L)
    end
    return copyto!(similar(θ, T, size(θ)), T.(values))
end

function evaluate(p::SpherePlan, a, x::AbstractArray, y::AbstractArray, z::AbstractArray)
    return evaluate(p, a, atan.(hypot.(x, y), z), atan.(y, x))
end

function _evaluate_chunk!(out, a, θ, φ, L)
    x, s = cos.(θ), sin.(θ)
    mantissa, scale = zeros(length(x)), zeros(Int, length(x))
    re, im_ = zero(x), zero(x)
    for m in 0:L
        _sectoral!(mantissa, scale, s, m)
        fill!(re, 0)
        fill!(im_, 0)
        _column!(m, L, x, mantissa, scale) do l, values
            c = a[l + 1, m + 1]
            @. re += values * real(c)
            @. im_ += values * imag(c)
        end
        if m == 0
            out .+= re
        else
            @. out += 2 * (re * cos(m * φ) - im_ * sin(m * φ))
        end
    end
end
