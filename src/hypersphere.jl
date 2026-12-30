# Unit sphere S^n in R^(n+1), any n >= 2, in the nested polar angles
#
#     x_{n+1} = cos θ1,  x_n = sin θ1 cos θ2,  ...,  x_3 = sin θ1 ... sin θ_{n-2} cos θ_{n-1},
#     (x_1, x_2) = sin θ1 ... sin θ_{n-1} (cos φ, sin φ).
#
# θ1 is the polar angle of S^n, θ2 that of the S^(n-1) at fixed θ1, and so on down to
# S^2. Harmonics are products over the chain of degrees l1 >= l2 >= ... >= l_n = m >= 0,
#
#     Y = Π_j P_{l_j, l_{j+1}}(θ_j) e^{imφ},    P_{l,q}(θ) = sin^q θ × (polynomial of degree l-q in cos θ),
#
# where on S^k the polynomials are Gegenbauer C^(q + (k-1)/2)_{l-q}, normalised so that
# P_{l,q}, l >= q, are orthonormal for the weight sin^(k-1) θ dθ of that sphere. The
# Laplace-Beltrami eigenvalue on S^n is -l1 (l1 + n - 1).
#
# Conventions follow sphere.jl: m >= 0 stored, u = Σ a Y (m = 0) + 2 Re Σ a Y (m > 0),
# Condon-Shortley phase, orthonormal Y. For n = 2 the coefficients are those of
# `SphereDomain`.
#
# A transform is the FFT in φ and one table product per polar angle: the angle j takes
# l_j to θ_j for each value of l_{j+1}, with everything else along for the ride.

using FastGaussQuadrature: gaussjacobi
using KernelAbstractions: @kernel, @index, @Const, get_backend
using LinearAlgebra: mul!

export HypersphereDomain

struct HypersphereDomain{n} <: AbstractSpectralDomain
    L::Int
    nθ::Int      # nodes in every polar angle
    nφ::Int
end

"""
    HypersphereDomain(n, L; oversample = 1)

The unit sphere `S^n` in `R^(n+1)`, `n >= 2`, with harmonics up to degree `L`. The grid
integrates degree `2 oversample L` exactly; `oversample = (p+1)/2` dealiases a degree-`p`
polynomial nonlinearity.

Grid arrays have size `(nθ, ..., nθ, nφ)`, Gauss–Gegenbauer nodes in the polar angles
`θ1, ..., θ_{n-1}`, equispaced azimuths. Coefficient arrays have size `(L+1, ..., L+1)`,
indexed `[l1+1, l2+1, ..., m+1]` and zero unless `l1 >= l2 >= ... >= m`. A fraction of about
`1/n!` of the entries are harmonics; the array takes about as much memory as a grid
field without oversampling.
"""
function HypersphereDomain(n::Integer, L::Integer; oversample::Real = 1)
    n >= 2 || throw(ArgumentError("the sphere dimension must be at least 2"))
    L >= 0 || throw(ArgumentError("L must be non-negative"))
    oversample >= 1 || throw(ArgumentError("oversample must be >= 1"))
    degree = ceil(Int, 2 * oversample * L)
    return HypersphereDomain{Int(n)}(L, 2 * max(1, cld(degree + 1, 4)), 2 * nextprod((2, 3, 5), max(1, cld(degree + 1, 2))))
end

# cos θ P_{l,q} = b(l+1) P_{l+1,q} + b(l) P_{l-1,q} on S^k.
function _hyper_recurrence(k, l, q)
    l == q && return 0.0
    λ, ν = q + (k - 1) / 2, l - q
    return sqrt(ν * (ν + 2λ - 1) / ((ν + λ) * (ν + λ - 1))) / 2
end

# P_{l,q} on S^k as [node, l+1, q+1], from c = cos θ and s = sin θ. Plain doubles are
# enough: a seed sin^q θ underflows only where P is negligible (checked to L = 1800, wrong
# by L = 2600, where the tables would no longer fit in memory anyway).
function _hyper_table(k, L, c, s)
    P = zeros(length(c), L + 1, L + 1)
    total = iseven(k) ? 2.0 : π / 2                 # ∫ sin^(k-1) θ dθ
    for i in (iseven(k) ? 4 : 5):2:k
        total *= (i - 2) / (i - 1)
    end
    seed = fill(1 / sqrt(total), length(c))
    for q in 0:L
        q > 0 && (seed .*= sqrt((q + (k - 1) / 2) / (q + k / 2 - 1)) .* s)
        P[:, q + 1, q + 1] = seed
        for l in (q + 1):L
            low = max(l - 1, 1)                     # unused, times zero, when l - 1 = q
            @views @. P[:, l + 1, q + 1] = (c * P[:, l, q + 1] - $(_hyper_recurrence(k, l - 1, q)) * P[:, low, q + 1]) /
                $(_hyper_recurrence(k, l, q))
        end
    end
    return P
end

# ∂θ of a table: sin θ ∂θ P_l = l cos θ P_l - (2l + k - 1) b(l) P_{l-1}.
function _hyper_derivative(k, L, c, s, P)
    dP = zero(P)
    for q in 0:L, l in max(q, 1):L
        @views @. dP[:, l + 1, q + 1] = (l * c * P[:, l + 1, q + 1] - $((2l + k - 1) * _hyper_recurrence(k, l, q)) * P[:, l, q + 1]) / s
    end
    return dP
end

# The factor of e^{imφ} in the last table.
_hyper_phase(L) = [(-1)^m / sqrt(2π) for _ in 1:1, _ in 1:1, m in 0:L]

# The angle j. `spectral` is (θ_1..θ_{j-1}, l_j, l_{j+1}, rest) and `physical` has θ_j in
# place of l_j; `rest` runs over the lower degrees, re/im and the batch.
struct HyperStage{A, B}
    table::A                 # (nθ, L+1, L+1)
    derivative::A
    spectral::B
    physical::B
    jobs::Vector{Tuple{UnitRange{Int}, Int, UnitRange{Int}}}     # :blas only: (rows, l_{j+1}, rest)
end

# `Mode` is `:blas` (small matrix products, `Array`) or `:kernel` (KernelAbstractions). A
# plan transforms `batch` fields at once: 1 on the sphere, one per radius in a ball.
struct HyperspherePlan{Mode, T, n, A, C, V, S, B, F} <: AbstractSpectralPlan
    domain::HypersphereDomain{n}
    batch::Int
    ntasks::Int
    stages::S
    coefficients::B          # ((L+1), (L+1)^(n-1), 2, batch): split re/im, input of stage 1
    orders::B                # (nθ^(n-1), L+1, 2, batch): output of the last stage
    transforms::F            # (grid, fourier, rfft, brfft), per task for :blas
    weights::V               # (nθ^(n-1),)
    eigenvalues::A
    dφ::C
    sines::NTuple{n, A}      # sin θ1 ... sin θ_{j-1}: length of ∂/∂θ_j
    coordinates::NTuple{n, A}
    quadrature::A
end

gridsize(p::HyperspherePlan) = _hyper_gridsize(p.domain)
_hyper_gridsize(d::HypersphereDomain{n}) where {n} = ntuple(j -> j == n ? d.nφ : d.nθ, Val(n))
coeffsize(p::HyperspherePlan{Mode, T, n}) where {Mode, T, n} = ntuple(_ -> p.domain.L + 1, Val(n))
laplacian_eigenvalues(p::HyperspherePlan) = p.eigenvalues
derivative_symbols(p::HyperspherePlan) = (; ∂φ = p.dφ)
"`nodes(p::HyperspherePlan)`: `(θ1, ..., θ_{n-1}, φ)`."
nodes(p::HyperspherePlan) = p.coordinates
quadrature_weights(p::HyperspherePlan) = p.quadrature

"`cartesian_nodes(p::HyperspherePlan)`: the `n + 1` coordinates `(x_1, ..., x_{n+1})` of the grid points; for `n = 2` they are `(x, y, z)`."
cartesian_nodes(p::HyperspherePlan) = _hyper_cartesian(nodes(p), true)

function _hyper_cartesian(angles::NTuple{n, Any}, radius) where {n}
    sines(j) = reduce((x, y) -> x .* y, map(θ -> sin.(θ), angles[1:j]); init = radius)
    full(x) = x .* one.(reduce((x, y) -> x .+ y, angles))
    φ = angles[n]
    polar = ntuple(i -> full(sines(n - 1 - i) .* cos.(angles[n - i])), n - 1)
    return (sines(n - 1) .* cos.(φ), sines(n - 1) .* sin.(φ), polar...)
end

"""
    plan(d::HypersphereDomain, ArrayType = Array, T = Float64; threaded, kernels = :auto, fft = FFTL)

`kernels = :auto` picks `:blas` for `Array` (small matrix products, split over
`Threads.nthreads()` tasks if `threaded`) and `:kernel` otherwise (one KernelAbstractions
kernel per polar angle). `fft` is the FFT module, as for `SphereDomain`. A plan owns
scratch buffers and must not be used from two tasks at once.
"""
function plan(
        d::HypersphereDomain, ::Type{ArrayType} = Array, ::Type{T} = Float64;
        threaded::Bool = Threads.nthreads() > 1, kernels::Symbol = :auto, fft = FFTL,
    ) where {ArrayType <: AbstractArray, T <: AbstractFloat}
    return _hyper_plan(d, ArrayType, T; threaded, kernels, fft, batch = 1)
end

function _hyper_plan(d::HypersphereDomain{n}, ::Type{ArrayType}, ::Type{T}; threaded, kernels, fft, batch) where {n, ArrayType, T}
    kernels in (:auto, :blas, :kernel) || throw(ArgumentError("kernels must be :auto, :blas or :kernel"))
    mode = kernels !== :auto ? kernels : ArrayType <: Array ? :blas : :kernel
    mode === :blas && !(ArrayType <: Array) && throw(ArgumentError("kernels = :blas needs Array"))
    ntasks = mode === :blas && threaded ? Threads.nthreads() : 1
    (; L, nθ, nφ) = d

    flush = sqrt(floatmin(T))                       # keeps denormals out of the kernels
    backend(x) = ArrayType(T.(ifelse.(abs.(x) .< flush, 0.0, x)))
    axis(x, j) = reshape(x, ntuple(i -> i == j ? length(x) : 1, n))

    rules = map(1:(n - 1)) do j
        c, w = gaussjacobi(nθ, (n - j - 1) / 2, (n - j - 1) / 2)
        c, w = reverse(c), reverse(w)               # θ ascending
        return (; c, s = sqrt.((1 .- c) .* (1 .+ c)), w)
    end
    tables = map(1:(n - 1)) do j
        k, (; c, s) = n - j + 1, rules[j]
        P = _hyper_table(k, L, c, s)
        dP = _hyper_derivative(k, L, c, s, P)
        phase = j == n - 1 ? _hyper_phase(L) : 1
        return backend(P .* phase), backend(dP .* phase)
    end

    coordinates = ntuple(j -> backend(axis(j == n ? 2π / nφ .* (0:(nφ - 1)) : acos.(rules[j].c), j)), n)
    sines = ntuple(n) do j
        backend(reduce((x, y) -> x .* y, [axis(rules[i].s, i) for i in 1:(j - 1)]; init = ones(ntuple(_ -> 1, n))))
    end
    quadrature = reduce((x, y) -> x .* y, [axis(rules[i].w, i) for i in 1:(n - 1)]) .* (2π / nφ)

    chain(I) = issorted(Tuple(I); rev = true)
    degrees = CartesianIndices(ntuple(_ -> 0:L, n))
    λ = [chain(I) ? -float(I[1]) * (I[1] + n - 1) : 0.0 for I in degrees]
    dφ = [chain(I) ? complex(0.0, I[n]) : 0.0im for I in degrees]

    shared = (; tables, weights = backend(vec(quadrature)), eigenvalues = backend(λ), dφ = ArrayType(Complex{T}.(dφ)),
        sines, coordinates, quadrature = backend(quadrature))
    return _hyper_assemble(d, Val(mode), ArrayType, T, shared, fft, ntasks, batch)
end

# Work arrays for `batch` fields around tables that may be shared with another plan.
function _hyper_assemble(d::HypersphereDomain{n}, ::Val{Mode}, ::Type{ArrayType}, ::Type{T}, shared, fft, ntasks, batch) where {n, Mode, ArrayType, T}
    (; L, nθ, nφ) = d
    nl = L + 1
    # Array j is the input of stage j and the output of stage j - 1. `mul!` on views of plain
    # arrays does not allocate; on views of a buffer shared between stages it does.
    buffers = [ArrayType(zeros(T, nθ^(j - 1) * nl^(n - j + 1) * 2 * batch)) for j in 1:n]
    work(j, dims...) = reshape(buffers[j], dims)

    stages = ntuple(n - 1) do j
        pre, rest = nθ^(j - 1), nl^(n - j - 1) * 2 * batch
        jobs = Mode === :blas ? _hyper_jobs(n, j, L, nθ, batch) : Tuple{UnitRange{Int}, Int, UnitRange{Int}}[]
        return HyperStage(shared.tables[j]..., work(j, pre, nl, nl, rest), work(j + 1, pre, nθ, nl, rest), jobs)
    end
    coefficients = work(1, nl, nl^(n - 1), 2, batch)
    orders = work(n, nθ^(n - 1), nl, 2, batch)

    # The FFT runs over the last axis of a 3D array, `nθ` rows at a time for :blas. GPU FFTs
    # batch over one contiguous range of axes, so :kernel puts the batch before the azimuth.
    rows = Mode === :blas ? (nθ, 1) : (nθ^(n - 1), batch)
    transforms = map(1:ntasks) do _
        grid, fourier = ArrayType(zeros(T, rows..., nφ)), ArrayType(zeros(Complex{T}, rows..., nφ ÷ 2 + 1))
        return (grid, fourier, real_plans(fft, grid, fourier, 3)...)
    end

    (; weights, eigenvalues, dφ, sines, coordinates, quadrature) = shared
    types = map(typeof, (eigenvalues, dφ, weights, stages, coefficients, transforms))
    return HyperspherePlan{Mode, T, n, types...}(
        d, batch, ntasks, stages, coefficients, orders, transforms, weights, eigenvalues, dφ, sines, coordinates, quadrature,
    )
end

_hyper_batch(p::HyperspherePlan{Mode, T}, fft, batch) where {Mode, T} = _hyper_assemble(
    p.domain, Val(Mode), typeof(p.eigenvalues).name.wrapper, T,
    (; tables = map(s -> (s.table, s.derivative), p.stages), p.weights, p.eigenvalues, p.dφ, p.sines, p.coordinates, p.quadrature),
    fft, p.ntasks, batch,
)

# Matrix products covering the entries of stage j with l_{j+1} >= l_{j+2} >= ... >= m. Each
# is kept small (m n k <= 2^18) so that BLAS does not start threads inside a threaded loop.
function _hyper_jobs(n, j, L, nθ, batch)
    nl = L + 1
    limit(columns) = max(1, 2^18 ÷ (columns * nl))
    jobs = Tuple{UnitRange{Int}, Int, UnitRange{Int}}[]
    tiles(range, size) = Iterators.partition(range, size)
    if j == 1 && n == 2
        return [(1:1, q, cols) for q in 0:L for cols in tiles(1:(2 * batch), limit(nθ))]
    elseif j == 1
        # Columns are a run of l_3, for each (l_4, ..., m, re/im, batch).
        lower = CartesianIndices((ntuple(_ -> 0:L, n - 3)..., 1:(2 * batch)))
        for q in 0:L, (i, I) in enumerate(lower)
            chain = Tuple(I)[1:(n - 3)]
            issorted((q, chain...); rev = true) || continue
            first = n == 3 ? 0 : chain[1]
            append!(jobs, [(1:1, q, cols) for cols in tiles(((i - 1) * nl) .+ ((first + 1):(q + 1)), limit(nθ))])
        end
        return jobs
    end
    lower = CartesianIndices((ntuple(_ -> 0:L, n - j - 1)..., 1:(2 * batch)))
    for q in 0:L, (r, I) in enumerate(lower)
        issorted((q, Tuple(I)[1:(n - j - 1)]...); rev = true) || continue
        append!(jobs, [(rows, q, r:r) for rows in tiles(1:nθ^(j - 1), limit(nθ))])
    end
    return jobs
end

function _hyper_synthesis!(p::HyperspherePlan{:blas}, stage, table)
    (; spectral, physical, jobs) = stage
    _foreach(p.ntasks, length(jobs); interleave = true) do _, i
        rows, q, rest = jobs[i]
        degrees = (q + 1):size(table, 2)
        if size(spectral, 1) == 1
            mul!(view(physical, 1, :, q + 1, rest), view(table, :, degrees, q + 1), view(spectral, 1, degrees, q + 1, rest))
        else
            r = first(rest)
            mul!(view(physical, rows, :, q + 1, r), view(spectral, rows, degrees, q + 1, r), transpose(view(table, :, degrees, q + 1)))
        end
        return nothing               # returning the view would allocate it
    end
end

function _hyper_analysis!(p::HyperspherePlan{:blas}, stage, table)
    (; spectral, physical, jobs) = stage
    size(spectral, 1) == 1 && fill!(spectral, 0)     # no job covers the padding
    _foreach(p.ntasks, length(jobs); interleave = true) do _, i
        rows, q, rest = jobs[i]
        degrees = (q + 1):size(table, 2)
        if size(spectral, 1) == 1
            mul!(view(spectral, 1, degrees, q + 1, rest), transpose(view(table, :, degrees, q + 1)), view(physical, 1, :, q + 1, rest))
        else
            r = first(rest)
            mul!(view(spectral, rows, degrees, q + 1, r), view(physical, rows, :, q + 1, r), view(table, :, degrees, q + 1))
        end
        return nothing               # returning the view would allocate it
    end
end

@kernel function _hyper_synthesis_step!(physical, @Const(table), @Const(spectral))
    i, j, q, r = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(physical))
        for l in q:size(table, 2)
            total = muladd(table[j, l, q], spectral[i, l, q, r], total)
        end
        physical[i, j, q, r] = total
    end
end

@kernel function _hyper_analysis_step!(spectral, @Const(table), @Const(physical))
    i, l, q, r = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(spectral))
        if l >= q
            for j in 1:size(table, 1)
                total = muladd(table[j, l, q], physical[i, j, q, r], total)
            end
        end
        spectral[i, l, q, r] = total
    end
end

_hyper_synthesis!(p::HyperspherePlan{:kernel}, stage, table) =
    _hyper_synthesis_step!(get_backend(table))(stage.physical, table, stage.spectral; ndrange = size(stage.physical))
_hyper_analysis!(p::HyperspherePlan{:kernel}, stage, table) =
    _hyper_analysis_step!(get_backend(table))(stage.spectral, table, stage.physical; ndrange = size(stage.spectral))

# Grid <-> `orders`, with the quadrature weights applied on the way in.

function _hyper_fourier!(p::HyperspherePlan{:blas}, u)
    (; orders, weights) = p
    (; nθ, nφ, L) = p.domain
    values = reshape(u, size(orders, 1), nφ, p.batch)
    blocks = size(orders, 1) ÷ nθ
    _foreach(p.ntasks, blocks * p.batch; interleave = false) do task, i
        b, block = divrem(i - 1, blocks) .+ (1, 0)
        grid, fourier, rfft, _ = p.transforms[task]
        @inbounds for k in 1:nφ
            @simd for j in 1:nθ
                grid[j, 1, k] = values[block * nθ + j, k, b]
            end
        end
        mul!(fourier, rfft, grid)
        @inbounds for m in 1:(L + 1)
            @simd ivdep for j in 1:nθ
                x = weights[block * nθ + j] * fourier[j, 1, m]
                orders[block * nθ + j, m, 1, b] = real(x)
                orders[block * nθ + j, m, 2, b] = imag(x)
            end
        end
    end
end

function _hyper_inverse_fourier!(u, p::HyperspherePlan{:blas, T}) where {T}
    (; orders) = p
    (; nθ, nφ, L) = p.domain
    values = reshape(u, size(orders, 1), nφ, p.batch)
    blocks = size(orders, 1) ÷ nθ
    _foreach(p.ntasks, blocks * p.batch; interleave = false) do task, i
        b, block = divrem(i - 1, blocks) .+ (1, 0)
        grid, fourier, _, brfft = p.transforms[task]
        fill!(fourier, 0)
        @inbounds for m in 1:(L + 1)
            @simd ivdep for j in 1:nθ
                fourier[j, 1, m] = complex(orders[block * nθ + j, m, 1, b], orders[block * nθ + j, m, 2, b])
            end
        end
        mul!(grid, brfft, fourier)
        @inbounds for k in 1:nφ
            @simd ivdep for j in 1:nθ
                values[block * nθ + j, k, b] = grid[j, 1, k]
            end
        end
    end
end

_swap_last(x) = PermutedDimsArray(x, (1, 3, 2))

function _hyper_fourier!(p::HyperspherePlan{:kernel}, u)
    grid, fourier, rfft, _ = p.transforms[1]
    grid .= _swap_last(reshape(u, size(grid, 1), size(grid, 3), size(grid, 2)))
    mul!(fourier, rfft, grid)
    kept = _swap_last(view(fourier, :, :, 1:(p.domain.L + 1)))
    view(p.orders, :, :, 1, :) .= p.weights .* real.(kept)
    view(p.orders, :, :, 2, :) .= p.weights .* imag.(kept)
    return nothing
end

function _hyper_inverse_fourier!(u, p::HyperspherePlan{:kernel})
    grid, fourier, _, brfft = p.transforms[1]
    fill!(fourier, 0)
    view(fourier, :, :, 1:(p.domain.L + 1)) .=
        _swap_last(complex.(view(p.orders, :, :, 1, :), view(p.orders, :, :, 2, :)))
    mul!(grid, brfft, fourier)
    reshape(u, size(grid, 1), size(grid, 3), size(grid, 2)) .= _swap_last(grid)
    return nothing
end

# `p.coefficients` -> grid and back, with ∂/∂θ_j of the basis functions in place of their
# values if j > 0.

function _hyper_synthesize!(u, p::HyperspherePlan, j = 0)
    for (i, stage) in enumerate(p.stages)
        _hyper_synthesis!(p, stage, i == j ? stage.derivative : stage.table)
    end
    _hyper_inverse_fourier!(u, p)
    return u
end

function _hyper_analyze!(p::HyperspherePlan, u, j = 0)
    _hyper_fourier!(p, u)
    for i in length(p.stages):-1:1
        _hyper_analysis!(p, p.stages[i], i == j ? p.stages[i].derivative : p.stages[i].table)
    end
    return p.coefficients
end

function _hyper_split!(p::HyperspherePlan, a)
    flat = reshape(a, size(p.coefficients, 1), size(p.coefficients, 2))
    view(p.coefficients, :, :, 1, 1) .= real.(flat)
    view(p.coefficients, :, :, 2, 1) .= imag.(flat)
    return p
end

function _hyper_join!(a, p::HyperspherePlan)
    reshape(a, size(p.coefficients, 1), size(p.coefficients, 2)) .=
        complex.(view(p.coefficients, :, :, 1, 1), view(p.coefficients, :, :, 2, 1))
    return a
end

function analyze!(a, p::HyperspherePlan, u)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    _hyper_analyze!(p, u)
    return _hyper_join!(a, p)
end

function synthesize!(u, p::HyperspherePlan, a)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    return _hyper_synthesize!(u, _hyper_split!(p, a))
end

analyze(p::HyperspherePlan{Mode, T}, u) where {Mode, T} = analyze!(similar(u, Complex{T}, coeffsize(p)), p, u)
synthesize(p::HyperspherePlan{Mode, T}, a) where {Mode, T} = synthesize!(similar(a, T, gridsize(p)), p, a)

"`gradient(p::HyperspherePlan, a)`: grid components in the orthonormal frame `(e_θ1, ..., e_θ{n-1}, e_φ)`."
function gradient(p::HyperspherePlan{Mode, T, n}, a) where {Mode, T, n}
    return ntuple(Val(n)) do j
        _hyper_split!(p, j == n ? p.dφ .* a : a)
        v = _hyper_synthesize!(similar(a, T, gridsize(p)), p, j == n ? 0 : j)
        v ./= p.sines[j]
        return v
    end
end

# Adjoint of `gradient`: <div v, Y> = -<v, ∇Y>, evaluated with the same discrete sums.
function divergence(p::HyperspherePlan{Mode, T, n}, v::NTuple{n, AbstractArray}) where {Mode, T, n}
    component = similar(p.dφ)
    out = fill!(similar(p.dφ), 0)
    for j in 1:n
        _hyper_analyze!(p, v[j] ./ p.sines[j], j == n ? 0 : j)
        _hyper_join!(component, p)
        j == n ? (out .+= p.dφ .* component) : (out .-= component)
    end
    return out
end

"""
    evaluate(p::HyperspherePlan, a, θ1, ..., θ_{n-1}, φ)
    evaluate(p::HyperspherePlan, a, x_1, ..., x_{n+1})

Values of the expansion `a` at arbitrary points, given by `n` arrays of angles or by `n + 1`
of Cartesian coordinates, of which only the direction counts. Runs on the host at
`O(points * (L+1)^n)`.
"""
function evaluate(p::HyperspherePlan{Mode, T, n}, a, points::Vararg{AbstractArray, N}) where {Mode, T, n, N}
    N in (n, n + 1) || throw(ArgumentError("expected $n angles or $(n + 1) Cartesian coordinates"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    allequal(map(size, points)) || throw(DimensionMismatch("point arrays must have equal size"))
    host = map(x -> vec(Float64.(Array(x))), points)
    angles = N == n ? host : _hyper_angles(host)
    coefficients = vec(ComplexF64.(Array(a)))
    values = _hyper_evaluate(p.domain, _ -> coefficients, angles)
    return copyto!(similar(points[1], T, size(points[1])), T.(values))
end

# Angles of the directions x, arbitrary where a direction is undefined.
function _hyper_angles(x::NTuple{N, Vector}) where {N}
    radius(k) = [hypot(ntuple(j -> x[j][i], k)...) for i in eachindex(x[1])]
    return (ntuple(j -> atan.(radius(N - j), x[N + 1 - j]), N - 2)..., atan.(x[2], x[1]))
end

# `coefficients(i)` is the flattened coefficient vector of point i.
function _hyper_evaluate(d::HypersphereDomain{n}, coefficients::F, angles) where {n, F}
    values = zeros(length(angles[1]))
    Threads.@threads :dynamic for chunk in collect(Iterators.partition(eachindex(values), 16))
        tables = map(1:(n - 1)) do j
            θ = angles[j][chunk]
            P = _hyper_table(n - j + 1, d.L, cos.(θ), sin.(θ))
            return j == n - 1 ? P .* _hyper_phase(d.L) : P
        end
        for (i, point) in enumerate(chunk)
            c = coefficients(point)
            for P in tables
                c = _hyper_contract(P, i, c)
            end
            values[point] = real(c[1]) + 2 * sum(m -> real(c[m + 1] * cis(m * angles[n][point])), 1:d.L; init = 0.0)
        end
    end
    return values
end

function _hyper_contract(P, i, c)
    nl = size(P, 2)
    lower = reshape(c, nl, nl, :)
    out = zeros(eltype(c), nl, size(lower, 3))
    @inbounds for r in axes(out, 2), q in 1:nl, l in q:nl
        out[q, r] += P[i, l, q] * lower[l, q, r]
    end
    return vec(out)
end

include("hyperball.jl")
