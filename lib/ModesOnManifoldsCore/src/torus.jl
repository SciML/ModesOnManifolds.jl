using LinearAlgebra: LinearAlgebra, mul!, det, inv

export TorusDomain, TorusPlan, wavenumbers

"""
    TorusDomain(lattice, n; oversample = 1)
    TorusDomain(lengths::Tuple, n::Tuple; oversample = 1)

Flat torus `R^d / lattice`, any `d >= 1`. Columns of `lattice` are the basis
vectors and `n[i]` grid points are equispaced along basis vector `i`. With
`oversample > 1`, `analyze` discards modes with `|k_i| >= n_i / (2 oversample)`
(`3//2` is the 2/3 dealiasing rule).
"""
struct TorusDomain{d} <: AbstractSpectralDomain
    lattice::Matrix{Float64}
    n::NTuple{d,Int}
    oversample::Float64
    function TorusDomain(lattice::AbstractMatrix, n::NTuple{d,Int}; oversample = 1) where {d}
        d >= 1 || throw(ArgumentError("torus dimension must be positive"))
        size(lattice) == (d, d) || throw(DimensionMismatch("lattice must be $d x $d"))
        all(>(0), n) || throw(ArgumentError("grid sizes must be positive"))
        oversample >= 1 || throw(ArgumentError("oversample must be >= 1"))
        det(Matrix{Float64}(lattice)) != 0 || throw(ArgumentError("lattice is singular"))
        new{d}(lattice, n, oversample)
    end
end

TorusDomain(lengths::NTuple{d,Real}, n::NTuple{d,Int}; kw...) where {d} =
    TorusDomain([i == j ? Float64(lengths[i]) : 0.0 for i in 1:d, j in 1:d], n; kw...)

coordinates(::TorusDomain{d}) where {d} = NamedTuple(name => :periodic for name in _torus_names(d))
frame(::TorusDomain{d}) where {d} = NamedTuple(name => (i, _unit_scale) for (i, name) in enumerate(_torus_names(d)))
_torus_names(d) = ntuple(i -> i <= 3 ? (:x, :y, :z)[i] : Symbol(:x, i), d)
_to_cartesian(::TorusDomain{d}, x::Vararg{Any, d}) where {d} = x

# `grid` and `spec` are work arrays: FFT plans only accept arrays shaped like the
# ones they were planned on, and the inverse transform overwrites its input. A
# plan must therefore not be used from two tasks at once.
struct TorusPlan{d,F,B,G,S,R,E,D,X,W} <: AbstractSpectralPlan
    domain::TorusDomain{d}
    forward::F
    backward::B
    grid::G
    spec::S
    filter::R
    eigenvalues::E
    symbols::D
    nodes::X
    weights::W
end

# A real transform over the first dimensions followed by in-place complex
# transforms over the remaining ones, at most three at a time.
struct ForwardFFT{F,R<:Tuple}
    real::F
    rest::R
end
struct BackwardFFT{B,R<:Tuple}
    real::B
    rest::R
end

LinearAlgebra.mul!(spec, f::ForwardFFT, grid) =
    (mul!(spec, f.real, grid); foreach(q -> q * spec, f.rest); spec)
LinearAlgebra.mul!(grid, b::BackwardFFT, spec) =
    (foreach(q -> q * spec, b.rest); mul!(grid, b.real, spec))

# cuFFT plans at most three dimensions at once, so with it (or any backend other
# than FFTL) higher-dimensional transforms of device arrays are composed.
function fft_plans(grid::AbstractArray, spec::AbstractArray, dims; fft = FFTL, kwargs...)
    (length(dims) <= 3 || fft === FFTL || grid isa Array) &&
        return real_plans(fft, grid, spec, dims; kwargs...)
    n1 = size(grid, 1)
    first3 = dims[1:3]
    blocks = Tuple(dims[i:min(i + 2, end)] for i in 4:3:length(dims))
    (ForwardFFT(fft.plan_rfft(grid, first3), map(b -> fft.plan_fft!(spec, b), blocks)),
     BackwardFFT(fft.plan_brfft(spec, n1, first3), map(b -> fft.plan_bfft!(spec, b), blocks)))
end

# Lattice mode numbers, one vector per direction, each along its own axis, so
# that broadcasting over several of them builds coefficient-shaped tables.
along(v, i, d) = reshape(v, ntuple(j -> j == i ? length(v) : 1, d))

frequencies(n, i) = i == 1 ? collect(0:n÷2) : [m <= n ÷ 2 ? m : m - n for m in 0:n-1]

# `:all` keeps the Nyquist index as +n/2, `:none` zeroes it, `:only` keeps nothing else.
function mode_numbers(λ, n::NTuple{d}, part) where {d}
    ntuple(Val(d)) do i
        m = map(frequencies(n[i], i)) do f
            nyquist = 2 * abs(f) == n[i]
            part === :all ? (nyquist ? abs(f) : f) : (part === :none) == nyquist ? 0 : f
        end
        along(copyto!(similar(λ, length(m)), m), i, d)
    end
end

# Σ_i c[i] v[i] over the non-zero c[i], so that the result only extends along the
# directions it depends on.
function combine(c, v)
    terms = [eltype(v[i])(c[i]) .* v[i] for i in eachindex(v) if !iszero(c[i])]
    reduce((x, y) -> x .+ y, terms)
end

# Columns are the reciprocal basis: k = dual * m for integer mode numbers m.
dual_basis(domain::TorusDomain) = 2π * permutedims(inv(domain.lattice))

derivative_name(j) = j <= 3 ? (:∂x, :∂y, :∂z)[j] : Symbol(:∂x, j)

"""
    plan(domain::TorusDomain, ArrayType = Array, T = Float64; kwargs...)

Transforms use FFTL on every array type. `fft = FFTW` or `fft = CUDA.CUFFT`
(any module with `plan_rfft` and `plan_brfft`) selects another backend. On
`Array`, `threads = 1` (more than one allocates on every transform) and `flags`
are passed to the planner.

For `d > 3` the tables that depend on only some directions (`nodes`,
`quadrature_weights`, `derivative_symbols`, `wavenumbers`) have size 1 along the
others: they broadcast like full arrays without using the memory of one.
"""
function plan(domain::TorusDomain{d}, ArrayType = Array, ::Type{T} = Float64; kwargs...) where {d,T}
    n = domain.n
    csize = ntuple(i -> i == 1 ? n[1] ÷ 2 + 1 : n[i], d)
    B, dual = domain.lattice, dual_basis(domain)

    proto = ArrayType(zeros(T, 1))
    shaped(x, sz) = d > 3 ? x : broadcast!(identity, similar(proto, eltype(x), sz), x)

    m = mode_numbers(proto, n, :none)
    nyquist = mode_numbers(proto, n, :only)
    k = ntuple(j -> combine(view(dual, j, :), m), Val(d))

    # A Nyquist index stands for both +n/2 and -n/2. Averaging |k|^2 over the two
    # removes its cross terms and keeps the multiplier Hermitian on skewed lattices.
    eigenvalues = fill!(similar(proto, csize), 0)
    for j in 1:d
        eigenvalues .-= abs2.(k[j])
    end
    for i in 1:d
        eigenvalues .-= T(sum(abs2, view(dual, :, i))) .* abs2.(nyquist[i])
    end

    # Odd derivatives of a Nyquist mode vanish at the grid points.
    symbols = NamedTuple{ntuple(derivative_name, Val(d))}(
        map(kj -> shaped(complex.(zero(T), kj), csize), k))

    fraction = one(T) / T(prod(n))
    filter = fill!(similar(proto, ntuple(_ -> 1, d)), fraction)
    if domain.oversample != 1
        all_modes = mode_numbers(proto, n, :all)
        for i in 1:d
            filter = filter .* (2 .* abs.(all_modes[i]) .* T(domain.oversample) .< n[i])
        end
    end

    positions = ntuple(i -> along(copyto!(similar(proto, n[i]), T.((0:n[i]-1) ./ n[i])), i, d), Val(d))
    coords = ntuple(j -> shaped(combine(view(B, j, :), positions), n), Val(d))
    weights = fill!(similar(proto, d > 3 ? ntuple(_ -> 1, d) : n), T(abs(det(B))) * fraction)

    grid = fill!(similar(proto, n), 0)
    spec = fill!(similar(proto, Complex{T}, csize), 0)
    forward, backward = fft_plans(grid, spec, ntuple(identity, Val(d)); kwargs...)
    TorusPlan(domain, forward, backward, grid, spec, filter, eigenvalues, symbols, coords, weights)
end

"""
    wavenumbers(p::TorusPlan; nyquist = false) -> NTuple{d} of real arrays

Cartesian components `k_j` of the wavevector of every coefficient, broadcastable
to `coeffsize(p)`. By default the Nyquist index is zeroed, as for odd
derivatives (`derivative_symbols` is `im * k_j`). With `nyquist = true` it counts
as `+n/2`, for even powers such as `k_j^4`; then `-Σ k_j^2` equals the
eigenvalues on rectangular lattices.
"""
function wavenumbers(p::TorusPlan{d}; nyquist = false) where {d}
    m = mode_numbers(p.eigenvalues, gridsize(p), nyquist ? :all : :none)
    dual = dual_basis(p.domain)
    k = ntuple(j -> combine(view(dual, j, :), m), Val(d))
    d > 3 ? k : map(kj -> broadcast!(identity, similar(p.eigenvalues), kj), k)
end

# Even powers keep the Nyquist index, as the eigenvalues do on rectangular lattices.
function _derivative_power(p::TorusPlan, name, n)
    iseven(n) && LinearAlgebra.isdiag(p.domain.lattice) || return p.symbols[Symbol(:∂, name)] .^ n
    k = wavenumbers(p; nyquist = true)[findfirst(==(name), keys(coordinates(p)))]
    return (.-k .^ 2) .^ (n ÷ 2)
end

# Matrix entries held by the largest intermediate of `evaluate`.
const EVALUATE_ENTRIES = 2^22

"""
    evaluate(p::TorusPlan, a, x1, ..., xd)

Values of the real trigonometric interpolant with coefficients `a` at the points
with Cartesian coordinates `x1, ..., xd` (arrays of equal size). The result is
`similar` to `x1`. At the nodes it equals `synthesize(p, a)`. Costs
`O(points * coefficients)`.
"""
function evaluate(p::TorusPlan{d}, a, points::AbstractArray...) where {d}
    length(points) == d || throw(DimensionMismatch("expected $d coordinate arrays"))
    all(x -> size(x) == size(points[1]), points) ||
        throw(DimensionMismatch("coordinate arrays must have equal size"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    λ = p.eigenvalues
    T = eltype(λ)
    n, csize = gridsize(p), coeffsize(p)
    Q = length(points[1])
    x = map(y -> copyto!(similar(λ, Q), T.(vec(collect_range(y)))), points)
    # Phase per grid period along each lattice direction: θ = 2π B^-1 x.
    θ = ntuple(i -> combine(view(2π * inv(p.domain.lattice), i, :), x), Val(d))
    modes = map(vec, mode_numbers(λ, n, :all))

    coefficients = reshape(copyto!(p.spec, a), csize[1], :)
    values = fill!(similar(λ, Q), 0)
    for chunk in Iterators.partition(1:Q, max(1, EVALUATE_ENTRIES ÷ size(coefficients, 2)))
        q = length(chunk)
        # A Nyquist mode is the cosine, the average of its two aliases.
        basis(i) = ((phase = θ[i][chunk] .* permutedims(modes[i]);
            ifelse.(2 .* permutedims(modes[i]) .== n[i], complex.(cos.(phase)), cis.(phase))))
        first_basis = basis(1)
        weight = ifelse.((modes[1] .== 0) .| (2 .* modes[1] .== n[1]), one(T), 2 * one(T))
        first_basis .*= permutedims(weight)
        partial = first_basis * coefficients
        for i in 2:d
            stacked = reshape(partial, q, csize[i], :)
            summed = sum(stacked .* reshape(basis(i), q, csize[i], 1); dims = 2)
            partial = reshape(summed, q, size(stacked, 3))
        end
        values[chunk] .= real.(vec(partial))
    end
    return copyto!(similar(points[1], T), values)
end

collect_range(x) = x
collect_range(x::AbstractRange) = collect(x)

gridsize(p::TorusPlan) = p.domain.n
coeffsize(p::TorusPlan) = size(p.spec)
laplacian_eigenvalues(p::TorusPlan) = p.eigenvalues
derivative_symbols(p::TorusPlan) = p.symbols
nodes(p::TorusPlan) = p.nodes
quadrature_weights(p::TorusPlan) = p.weights

# Coefficients are Fourier series coefficients: u(x) = Σ a_k exp(i k·x).
function analyze!(a, p::TorusPlan, u)
    p.grid .= u
    mul!(p.spec, p.forward, p.grid)
    a .= p.spec .* p.filter
    return a
end

function synthesize!(u, p::TorusPlan, a)
    p.spec .= a
    mul!(p.grid, p.backward, p.spec)
    u .= p.grid
    return u
end

analyze(p::TorusPlan, u) = analyze!(similar(p.spec), p, u)
synthesize(p::TorusPlan, a) = synthesize!(similar(p.grid), p, a)

# Multiplies straight into the work array, saving a coefficient-sized temporary.
gradient(p::TorusPlan, a) = map(values(p.symbols)) do s
    p.spec .= s .* a
    u = similar(p.grid)
    mul!(p.grid, p.backward, p.spec)
    u .= p.grid
end

function divergence(p::TorusPlan{d}, v::NTuple{d}) where {d}
    out = fill!(similar(p.spec), 0)
    a = similar(p.spec)
    for (s, component) in zip(values(p.symbols), v)
        out .+= s .* analyze!(a, p, component)
    end
    return out
end
