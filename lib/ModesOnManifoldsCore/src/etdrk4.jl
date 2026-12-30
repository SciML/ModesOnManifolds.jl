# Exponential time integration of ∂t U = 𝓛U + 𝓝(U) for NF real fields, written
# against interface.jl only. State: complex array (coeffsize(plan)..., NF).

using SciMLBase: SciMLBase, SplitODEProblem, solve, step!
using SciMLOperators: DiagonalOperator

export SpectralProblem, SpectralETD1, SpectralETDRK4, SpectralETDRK4K, SpectralBDF, ETDStepper, solve, step!
export to_coefficients, to_grid, coefficient_rhs, split_ode_problem, solve_poisson

"""
    SpectralProblem(plan, nfields; symbol, nonlinear! = nothing, params = nothing, walls = nothing, diffusion = 1)

`symbol(λ, ds, params)` receives the Laplacian eigenvalue array and the
`derivative_symbols` NamedTuple and returns the linear part, built from arrays
and scalars:

- a tuple of `nfields` entries: each field is uncoupled, e.g. `(κ * λ,)`;
- a tuple of `nfields` row tuples (or a `Matrix`): per-mode block coupling, e.g.
  `((0, 1), (c^2 * λ, 0))`. Write tuples: `[0 1; λ 0]` concatenates arrays.

`nonlinear!(dU, U, ctx, params, t)` writes the nonlinear part into the `nfields`
real grid arrays `dU` (zeroed on entry) given grid values `U`. `ctx.plan` is the
plan and `ctx.a[i]` the coefficients of `U[i]`; do not modify either.

`walls` gives wall data, by default zero on all faces: a tuple with the data of each field as in
[`wall_load`](@ref), or a function `(params, t)` that returns such a tuple. A field without data
has `(;)`. `diffusion` is the factor κ of the plan's operator in the linear part, the one of
`κ * λ` in `symbol`: a number, a tuple with one for each field, or a matrix for coupled fields; or
a function of `params` that returns one. The equation is `∂t u = κ 𝓛u + ...`, so data mean the
same for every κ: `∂u/∂n + h u = g`, or `u = g` for `h = Inf`.

With `walls`, `U` and the fields that `solve` takes and returns are the full fields. `ctx.a` are
the coefficients without `wall_lift`, and `ctx.walls[i]` the data at the time of the stage. The
gradient of `U[i]` is `gradient(p, ctx.a[i]) .+ wall_lift_gradient(p, ctx.walls[i])`.
"""
struct SpectralProblem{NF,P,S,N,Q,W,D}
    plan::P
    symbol::S
    nonlinear!::N
    params::Q
    walls::W
    diffusion::D
end

function SpectralProblem(plan, nfields::Integer; symbol, nonlinear! = nothing, params = nothing, walls = nothing, diffusion = 1)
    walls isa Tuple && _check_wall_tuple(walls, nfields)
    return SpectralProblem{Int(nfields),typeof(plan),typeof(symbol),typeof(nonlinear!),typeof(params),typeof(walls),typeof(diffusion)}(
        plan, symbol, nonlinear!, params, walls, diffusion)
end
_check_wall_tuple(walls, NF) = length(walls) == NF && all(w -> w isa NamedTuple, walls) ? walls :
    throw(ArgumentError("`walls` must give a tuple of $NF NamedTuples, one for each field"))

nfields(::SpectralProblem{NF}) where {NF} = NF

field(u, i) = view(u, ntuple(_ -> Colon(), Val(ndims(u) - 1))..., i)
fields(u, ::Val{NF}) where {NF} = ntuple(i -> field(u, i), Val(NF))

function new_state(p, NF)
    λ = laplacian_eigenvalues(p)
    fill!(similar(λ, Complex{eltype(λ)}, (coeffsize(p)..., NF)), 0)
end

"`to_coefficients(plan, U::Tuple)`: state array of the grid fields `U`."
function to_coefficients(p::AbstractSpectralPlan, U::Tuple)
    u = new_state(p, length(U))
    foreach(i -> analyze!(field(u, i), p, U[i]), eachindex(U))
    return u
end

"`to_grid(plan, u)`: tuple of grid fields of the state array `u`."
to_grid(p::AbstractSpectralPlan, u) = ntuple(i -> synthesize(p, field(u, i)), size(u, ndims(u)))

# Linear part evaluated on the CPU: size (cs..., NF) if uncoupled,
# (cs..., NF, NF) for a block symbol.
function linear_part(prob::SpectralProblem{NF}) where {NF}
    p = prob.plan
    λ = laplacian_eigenvalues(p)
    L = prob.symbol(λ, derivative_symbols(p), prob.params)
    entry(s) = Array(complex.(s) .+ zero.(λ))
    stack_last(xs) = cat(xs...; dims = ndims(λ) + 1)
    if L isa Tuple && all(row -> row isa Tuple, L)
        L = [L[i][j] for i in 1:NF, j in 1:NF]
    end
    if L isa Tuple
        length(L) == NF || throw(DimensionMismatch("symbol returned $(length(L)) entries for $NF fields"))
        return stack_last(map(entry, L))
    end
    L isa Matrix && size(L) == (NF, NF) ||
        throw(ArgumentError("symbol must return a tuple of $NF entries or an $NF x $NF block"))
    return reshape(stack_last(map(entry, vec(L))), (coeffsize(p)..., NF, NF))
end

# Taylor coefficients of φ1, φ2, φ3 for |z| < 1.
const PHI_SERIES = ntuple(k -> ntuple(n -> 1 / factorial(n - 1 + k), 20 - k), Val(3))

# The same with φ4.
function phi_functions(z::Complex, ::Val{4})
    φ = phi_functions(z)
    φ4 = abs(z) < 1 ? evalpoly(z, ntuple(n -> 1 / factorial(n + 3), 16)) : (φ[4] - 1 / 6) / z
    return (φ..., φ4)
end

# (e^z, φ1, φ2, φ3). The series avoids the cancellation of the recursion near 0.
function phi_functions(z::Complex)
    if abs(z) < 1
        φ1, φ2, φ3 = map(c -> evalpoly(z, c), PHI_SERIES)
        return (exp(z), φ1, φ2, φ3)
    end
    φ1 = (exp(z) - 1) / z
    φ2 = (φ1 - 1) / z
    φ3 = (φ2 - 1 / 2) / z
    return (exp(z), φ1, φ2, φ3)
end

# Cox–Matthews weights as linear combinations of (e, φ1, φ2, φ3):
# E, E2, Q, f1, g2 (weight of Na + Nb), f3.
function etdrk4_weights(h, full, half)
    E, φ1, φ2, φ3 = full
    E2, ψ1 = half
    (E, E2, h / 2 * ψ1, h * (φ1 - 3φ2 + 4φ3), 2h * (φ2 - 2φ3), h * (4φ3 - φ2))
end

"""
    SpectralETD1()

First-order exponential Euler scheme: one evaluation of the nonlinear part per step.
"""
struct SpectralETD1 <: SciMLBase.AbstractODEAlgorithm end

"""
    SpectralETDRK4()

Fourth-order exponential Runge–Kutta scheme of Cox and Matthews, the default. Prefer it to
[`SpectralETDRK4K`](@ref) for stiff dispersive problems at large steps, such as KdV.
"""
struct SpectralETDRK4 <: SciMLBase.AbstractODEAlgorithm end

"""
    SpectralETDRK4K()

Krogstad's variant of `SpectralETDRK4` (Cox–Matthews): the same four evaluations and
final weights, other internal stages. It keeps order 4 for reactions with data that vary in time
on a wall, where `SpectralETDRK4` falls to 2.4 at worst. With gradient terms such as `u ∂u` at
walls both lose order: measured were 2.5 to 4.1 for this one, 2 to 3.1 for the other, and 4 for
[`SpectralBDF`](@ref). One more weight array.
Prefer it for sources, wall data or gradient terms at walls, and for long runs of waves with
a weak explicit term, where its energy drift was lower.
"""
struct SpectralETDRK4K <: SciMLBase.AbstractODEAlgorithm end

"""
    SpectralBDF(order = 4)

Semi-implicit backward differentiation of order 1 to 4, for symbols without coupling between the
fields. The linear part and wall data are implicit, the nonlinear part is extrapolated. One
evaluation per step, and no loss of order at walls. Explicit advection needs
smaller steps: rotation of a ball at the rate `ω` of the fastest mode was stable up to `dt = 0.6 / ω`,
against `3.2 / ω` for `SpectralETDRK4K`. The first `order - 1` steps, also after each change of the step
size, are `SpectralETDRK4K`.
"""
struct SpectralBDF <: SciMLBase.AbstractODEAlgorithm
    order::Int
    function SpectralBDF(order::Integer = 4)
        1 <= order <= 4 || throw(ArgumentError("order must be 1, 2, 3 or 4"))
        return new(order)
    end
end

method_weights(::SpectralETDRK4, h, φ, z) = etdrk4_weights(h, φ(z), φ(z / 2))
function method_weights(::SpectralETDRK4K, h, φ, z)
    full, half = φ(z), φ(z / 2)
    (etdrk4_weights(h, full, half)..., h * half[3])
end
method_weights(::SpectralETD1, h, φ, z) = ((E, φ1) = φ(z); (E, h * φ1))

# `L` has size (cs..., NF): every entry is an independent scalar.
function coefficient_arrays(alg, h, L)
    weights = [method_weights(alg, h, phi_functions, ComplexF64(h * λ)) for λ in L]
    ntuple(k -> getindex.(weights, k), length(first(weights)))
end

# `L` has size (modes, NF, NF). The top block row of the exponential of the
# augmented matrix is (e^Z, φ1(Z), ..., φK(Z)); unlike an eigendecomposition
# this also covers defective Z, such as the constant mode of the wave equation.
function block_phi_functions(Z::Matrix{ComplexF64}, ::Val{K} = Val(3)) where {K}
    NF = size(Z, 1)
    A = zeros(ComplexF64, (K + 1) * NF, (K + 1) * NF)
    A[1:NF, 1:NF] .= Z
    for i in 1:K*NF
        A[i, i+NF] = 1
    end
    F = exp(A)
    ntuple(k -> F[1:NF, (k-1)*NF+1:k*NF], K + 1)
end

# Modes often share their block (equal |k|, padding), so each distinct one is
# exponentiated once.
function block_coefficient_arrays(alg, h, L)
    nmodes, NF = size(L, 1), size(L, 2)
    blocks = [ComplexF64[h * L[m, i, j] for i in 1:NF, j in 1:NF] for m in 1:nmodes]
    distinct = unique(blocks)
    index = Dict(zip(distinct, eachindex(distinct)))
    exponentiate(Z) = method_weights(alg, h, block_phi_functions, Z)
    first_weights = exponentiate(distinct[1])
    weights = Vector{typeof(first_weights)}(undef, length(distinct))
    Threads.@threads for k in eachindex(distinct)
        weights[k] = exponentiate(distinct[k])
    end
    out = ntuple(_ -> Array{ComplexF64}(undef, size(L)), length(first_weights))
    for m in 1:nmodes, (dest, W) in zip(out, weights[index[blocks[m]]])
        dest[m, :, :] .= W
    end
    return out
end

# Weights for `alg` as arrays of the plan, in the shape of the linear part `L`.
function _weight_arrays(alg, h, L, p)
    λ, cs = laplacian_eigenvalues(p), coeffsize(p)
    weights = if ndims(L) == length(cs) + 2
        NF = size(L, ndims(L))
        W = block_coefficient_arrays(alg, Float64(h), reshape(L, prod(cs), NF, NF))
        map(w -> reshape(w, size(L)), W)
    else
        coefficient_arrays(alg, Float64(h), L)
    end
    C = Complex{eltype(λ)}
    return map(w -> copyto!(similar(λ, C, size(w)), C.(w)), weights)
end

# Wall data in time. The fields are U = synthesize(a) + lift(t) and ∂t a = L a + load(t) + 𝓝.

struct WallTerms{G,B}
    lift::G                 # one grid array per field, no fields if no face has h = Inf
    lift_time::Base.RefValue{Float64}
    buffer::B
end
_wall_terms(prob::SpectralProblem{<:Any,<:Any,<:Any,<:Any,<:Any,Nothing}) = nothing
function _wall_terms(prob::SpectralProblem{NF}) where {NF}
    p = prob.plan
    lift = ntuple(_ -> _grid(p), any(isinf, wall_faces(p)) ? NF : 0)
    return WallTerms(lift, Ref(NaN), _coefficients(p))
end

_wall_data_at(prob, params, t) = prob.walls isa Tuple ? prob.walls : _check_wall_tuple(prob.walls(params, t), nfields(prob))

# Adds the lifts to `U`. They are computed again only if they change.
function _add_lifts!(U, w::WallTerms, prob, data, t)
    isempty(w.lift) && return U
    if !(w.lift_time[] == t || prob.walls isa Tuple && !isnan(w.lift_time[]))
        foreach((lift, g) -> wall_lift!(lift, prob.plan, g), w.lift, data)
        w.lift_time[] = t
    end
    foreach((u, lift) -> u .+= lift, U, w.lift)
    return U
end

_diffusion(κ::Number, i, j) = i == j ? κ : zero(κ)
_diffusion(κ::Union{Tuple,AbstractVector}, i, j) = i == j ? κ[i] : zero(κ[i])
_diffusion(κ::AbstractMatrix, i, j) = κ[i, j]

# out .+= κ load of the data at time t.
function _add_loads!(out, w::WallTerms, prob, params, t)
    κ = prob.diffusion isa Function ? prob.diffusion(params) : prob.diffusion
    for (j, g) in enumerate(_wall_data_at(prob, params, t))
        isempty(g) && continue
        wall_load!(w.buffer, prob.plan, g)
        for i in 1:nfields(prob)
            κij = real(eltype(out))(_diffusion(κ, i, j))
            κij == 0 || (field(out, i) .+= κij .* w.buffer)
        end
    end
    return out
end

# Wall loads vary fast in space, so in the explicit part they would cost the exponential schemes
# their order. Let q solve q' = L q + load, q(t) = 0. Then a - q is free of loads and takes the
# scheme as it is, with 𝓝 evaluated at (a - q) + q. The integral for q is exact for the polynomial
# through the loads at t, t + h/4, t + h/2 and, for the full step, t + h.
struct WallIntegrals{W3,W4,S}
    half_weights::W3
    full_weights::W4
    loads::NTuple{4,S}
    end_time::Base.RefValue{Float64}
    half::S                 # q(t + h/2)
    full::S                 # q(t + h)
    state::S
end
struct WallLoadWeights end
# Up to round-off in the sums of steps, which with a Float32 step is far above that of Float64.
_same_time(t, s, h) = abs(t - s) <= 1e-3 * h
function _load_weights(h, nodes, φ)
    powers = inv([x^j for x in nodes, j in 0:length(nodes)-1])
    return ntuple(i -> h * sum(factorial(j - 1) * powers[j, i] * φ[j+1] for j in eachindex(nodes)), length(nodes))
end
method_weights(::WallLoadWeights, h, φ, z) =
    (_load_weights(h / 2, (0, 1 / 2, 1), φ(z / 2, Val(4)))..., _load_weights(h, (0, 1 / 4, 1 / 2, 1), φ(z, Val(4)))...)

_wall_integrals(prob::SpectralProblem{<:Any,<:Any,<:Any,<:Any,<:Any,Nothing}, h, L) = nothing
function _wall_integrals(prob, h, L)
    state() = new_state(prob.plan, nfields(prob))
    weights = _weight_arrays(WallLoadWeights(), h, L, prob.plan)
    return WallIntegrals(weights[1:3], weights[4:7], ntuple(_ -> state(), 4), Ref(NaN), state(), state(), state())
end

function _integrate_loads!(q::WallIntegrals, w::WallTerms, prob, t, h)
    constant, started = prob.walls isa Tuple, !isnan(q.end_time[])
    constant && started && return q
    load!(k, time) = _add_loads!(fill!(q.loads[k], 0), w, prob, prob.params, time)
    # The end of the last step is the start of this one.
    _same_time(t, q.end_time[], h) ? (q.loads[1] .= q.loads[4]) : load!(1, t)
    foreach(k -> constant ? (q.loads[k] .= q.loads[1]) : load!(k, t + (1 / 4, 1 / 2, 1)[k-1] * h), 2:4)
    q.end_time[] = t + h
    fill!(q.half, 0)
    fill!(q.full, 0)
    foreach(k -> addmul!(q.half, q.half_weights[k], q.loads[k]), 1:3)
    foreach(k -> addmul!(q.full, q.full_weights[k], q.loads[k]), 1:4)
    return q
end

struct ETDStepper{A,P,C,S,G,H,W,Q}
    alg::A
    problem::P
    h::H
    coefficients::C
    stages::S   # coefficient work arrays
    U::G
    dU::G
    walls::W
    integrals::Q
end

"""
    ETDStepper(problem, h; alg = SpectralETDRK4())

Precomputed fixed-step integrator. `step!(stepper, u, t)` advances the state
array `u` in place from `t` to `t + h`.
"""
function ETDStepper(prob::SpectralProblem{NF}, h; alg = SpectralETDRK4()) where {NF}
    p = prob.plan
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    L = linear_part(prob)
    coefficients = _weight_arrays(alg, h, L, p)
    nstages = prob.nonlinear! === nothing ? 1 : alg isa SpectralETD1 ? 2 : 7
    stages = ntuple(_ -> new_state(p, NF), nstages)
    ETDStepper(alg, prob, T(h), coefficients, stages, _field_arrays(prob), _field_arrays(prob), _wall_terms(prob), _wall_integrals(prob, h, L))
end

_field_arrays(prob::SpectralProblem{NF}) where {NF} = ntuple(_ -> fill!(_grid(prob.plan), 0), Val(NF))

# y .+= M * x mode by mode.
function addmul!(y, M, x)
    if ndims(M) == ndims(x)
        y .+= M .* x
    else
        NF = size(x, ndims(x))
        for j in 1:NF, i in 1:NF
            Mij = view(M, ntuple(_ -> Colon(), Val(ndims(M) - 2))..., i, j)
            field(y, i) .+= Mij .* field(x, j)
        end
    end
    return y
end

setmul!(y, M, x) = addmul!(fill!(y, 0), M, x)

# out = transform of 𝓝(synthesis of v), without the wall loads. `v` is the state at `t`, less the
# part `q` of `WallIntegrals` if that is given.
nonlinear_term!(out, s::ETDStepper, v, t, q = nothing) =
    _nonlinear_term!(out, s.problem, s.U, s.dU, s.walls, q === nothing ? v : (s.integrals.state .= v .+ q), s.problem.params, t)
function _nonlinear_term!(out, prob, U, dU, walls, v, params, t)
    p = prob.plan
    N = Val(nfields(prob))
    a = fields(v, N)
    for i in 1:nfields(prob)
        synthesize!(U[i], p, a[i])
        fill!(dU[i], 0)
    end
    if walls === nothing
        prob.nonlinear!(dU, U, (; plan = p, a), params, t)
    else
        data = _wall_data_at(prob, params, t)
        _add_lifts!(U, walls, prob, data, t)
        prob.nonlinear!(dU, U, (; plan = p, a, walls = data), params, t)
    end
    for i in 1:nfields(prob)
        analyze!(field(out, i), p, dU[i])
    end
    return out
end
_half(s::ETDStepper) = s.integrals === nothing ? nothing : s.integrals.half
_full(s::ETDStepper) = s.integrals === nothing ? nothing : s.integrals.full

function SciMLBase.step!(s::ETDStepper, u, t)
    s.integrals === nothing || _integrate_loads!(s.integrals, s.walls, s.problem, t, s.h)
    _step_without_loads!(s, u, t)
    s.integrals === nothing || (u .+= s.integrals.full)
    return u
end

function _step_without_loads!(s, u, t)
    if s.problem.nonlinear! === nothing
        u .= setmul!(s.stages[1], s.coefficients[1], u)
    else
        _nonlinear_step!(s, u, t)
    end
    return u
end

function _nonlinear_step!(s::ETDStepper{SpectralETD1}, u, t)
    next = setmul!(s.stages[1], s.coefficients[1], u)
    addmul!(next, s.coefficients[2], nonlinear_term!(s.stages[2], s, u, t))
    u .= next
end

function _nonlinear_step!(s::ETDStepper{SpectralETDRK4}, u, t)
    E, E2, Q, f1, g2, f3 = s.coefficients
    stage, E2u, a, Nu, Na, Nb, Nc = s.stages
    h = s.h
    nonlinear_term!(Nu, s, u, t)
    setmul!(E2u, E2, u)
    a .= E2u
    addmul!(a, Q, Nu)
    nonlinear_term!(Na, s, a, t + h / 2, _half(s))
    stage .= E2u
    addmul!(stage, Q, Na)
    nonlinear_term!(Nb, s, stage, t + h / 2, _half(s))
    setmul!(stage, E2, a)
    Nc .= 2 .* Nb .- Nu   # Nc is free until the last evaluation
    addmul!(stage, Q, Nc)
    nonlinear_term!(Nc, s, stage, t + h, _full(s))
    setmul!(stage, E, u)
    addmul!(stage, f1, Nu)
    Na .+= Nb
    addmul!(stage, g2, Na)
    addmul!(stage, f3, Nc)
    u .= stage
end

# Krogstad's stages, with ψ for φ at z/2:
#   a = E2 u + h/2 ψ1 Nu,   b = a + h ψ2 (Na - Nu),
#   c = E u + h φ1 Nu + 2h φ2 (Nb - Nu) = E u + f1 Nu + 2 g2 Nb + f3 (2Nb - Nu),
# the last because h φ1 = f1 + 2 g2 + f3 and h φ2 = g2 + f3.
function _nonlinear_step!(s::ETDStepper{SpectralETDRK4K}, u, t)
    E, E2, Q, f1, g2, f3, Q2 = s.coefficients
    stage, next, work, Nu, Na, Nb, Nc = s.stages
    h = s.h
    nonlinear_term!(Nu, s, u, t)
    setmul!(stage, E2, u)
    addmul!(stage, Q, Nu)
    nonlinear_term!(Na, s, stage, t + h / 2, _half(s))
    work .= Na .- Nu
    addmul!(stage, Q2, work)
    nonlinear_term!(Nb, s, stage, t + h / 2, _half(s))
    setmul!(next, E, u)
    addmul!(next, f1, Nu)
    stage .= next
    work .= 2 .* Nb
    addmul!(stage, g2, work)
    work .-= Nu
    addmul!(stage, f3, work)
    nonlinear_term!(Nc, s, stage, t + h, _full(s))
    Na .+= Nb
    addmul!(next, g2, Na)
    addmul!(next, f3, Nc)
    u .= next
end

mutable struct BDFStepper{P,H,E,L,S}
    order::Int
    problem::P
    h::H
    starter::E
    symbol::L
    history::Vector{S}      # states and nonlinear terms, newest first
    sources::Vector{S}
    count::Int              # how many of them are set
    time::Float64
end

_stepper(prob, h, alg) = ETDStepper(prob, h; alg)
function _stepper(prob, h, alg::SpectralBDF)
    L = linear_part(prob)
    states() = [new_state(prob.plan, nfields(prob)) for _ in 1:alg.order]
    symbol = copyto!(new_state(prob.plan, nfields(prob)), _uncoupled(L, prob, "SpectralBDF"))
    starter = ETDStepper(prob, h; alg = SpectralETDRK4K())
    return BDFStepper(alg.order, prob, starter.h, starter, symbol, states(), states(), 0, NaN)
end
_uncoupled(L, prob, who) = ndims(L) == length(coeffsize(prob.plan)) + 1 ? L : throw(ArgumentError("$who needs an uncoupled (tuple) symbol"))

function SciMLBase.step!(s::BDFStepper, u, t)
    prob, h = s.problem, s.h
    _same_time(t, s.time, h) || (s.count = 0)
    s.history, s.sources = circshift(s.history, 1), circshift(s.sources, 1)
    s.count = min(s.count + 1, s.order)
    s.history[1] .= u
    prob.nonlinear! === nothing || nonlinear_term!(s.sources[1], s.starter, u, t)
    s.time = t + h
    s.count < s.order && return step!(s.starter, u, t)

    R = typeof(h)
    α, γ = _SBDF[s.order]
    fill!(u, 0)
    s.starter.walls === nothing || _add_loads!(u, s.starter.walls, prob, prob.params, t + h)
    prob.nonlinear! === nothing || foreach((c, x) -> u .+= R(c) .* x, γ, s.sources)
    u .*= h
    foreach((c, x) -> u .-= R(c) .* x, α[2:end], s.history)
    u ./= R(α[1]) .- h .* s.symbol
    return u
end

# Steps of length at most `dt`, up to round-off, from t0 to tf.
_step_count(t0, tf, dt) = max(1, ceil(Int, (tf - t0) / dt - 1e-8))

"""
    solve(problem::SpectralProblem, U0::Tuple, tspan; dt, alg = SpectralETDRK4(), saveat = nothing)

Integrate from the grid fields `U0`. `saveat` is a spacing or a collection of
times; `tspan` endpoints are always saved. Steps are shortened where needed to
land on the save times. Returns `(t, u)` with `u[k]` a tuple of grid fields.
"""
function SciMLBase.solve(prob::SpectralProblem, U0::Tuple, tspan; dt, alg = SpectralETDRK4(), saveat = nothing)
    length(U0) == nfields(prob) || throw(DimensionMismatch("expected $(nfields(prob)) initial fields"))
    t0, tf = float.(tspan)
    tf > t0 && dt > 0 || throw(ArgumentError("need tspan[2] > tspan[1] and dt > 0"))
    inner = saveat === nothing ? () : saveat isa Number ? (t0:saveat:tf) : saveat
    times = sort!(unique!([t0; tf; filter(t -> t0 < t < tf, collect(float.(inner)))]))
    # A `t0:saveat:tf` range can stop just short of `tf`.
    length(times) > 2 && times[end] - times[end-1] < 1e-8 * (tf - t0) && deleteat!(times, length(times) - 1)

    u = to_coefficients(prob.plan, U0)
    walls = _wall_terms(prob)
    function grid_fields(t)
        U = to_grid(prob.plan, u)
        return walls === nothing ? U : _add_lifts!(U, walls, prob, _wall_data_at(prob, prob.params, t), t)
    end
    saved = [grid_fields(t0)]
    stepper = nothing
    for (a, b) in zip(times, times[2:end])
        n = _step_count(a, b, dt)
        h = (b - a) / n
        if stepper === nothing || !isapprox(h, stepper.h; rtol = 100eps(typeof(stepper.h)))
            stepper = _stepper(prob, h, alg)
        end
        for k in 0:n-1
            step!(stepper, u, a + k * h)
        end
        push!(saved, grid_fields(b))
    end
    return (t = times, u = saved)
end

struct CoefficientRHS{P,L,G,W}
    problem::P
    linear::L
    U::G
    dU::G
    walls::W
end

"""
    coefficient_rhs(problem; linear = true) -> f!

The problem as an ordinary differential equation for its coefficients: `f!(du, u, params, t)`, with
`u` and `du` as from `to_coefficients` or flattened. Wall data are included. `linear = false`
leaves out the part from `symbol`, which is evaluated once, with the `params` of the problem.
`f!` owns scratch arrays: use one for each task.
"""
function coefficient_rhs(prob::SpectralProblem; linear::Bool = true)
    L = nothing
    if linear
        host = linear_part(prob)
        λ = laplacian_eigenvalues(prob.plan)
        L = copyto!(similar(λ, Complex{eltype(λ)}, size(host)), host)
    end
    return CoefficientRHS(prob, L, _field_arrays(prob), _field_arrays(prob), _wall_terms(prob))
end

function (f::CoefficientRHS)(du_, u_, params, t)
    prob = f.problem
    shape = (coeffsize(prob.plan)..., nfields(prob))
    du, u = reshape(du_, shape), reshape(u_, shape)
    # `params` may differ from the last call at this time.
    f.walls === nothing || prob.walls isa Tuple || (f.walls.lift_time[] = NaN)
    if prob.nonlinear! === nothing
        fill!(du, 0)
    else
        _nonlinear_term!(du, prob, f.U, f.dU, f.walls, u, params, t)
    end
    f.linear === nothing || addmul!(du, f.linear, u)
    f.walls === nothing || _add_loads!(du, f.walls, prob, params, t)
    return nothing
end

"""
    split_ode_problem(problem, U0::Tuple, tspan)

`SplitODEProblem` on the flattened coefficient state, for uncoupled symbols only:
the linear part is a `DiagonalOperator`, the nonlinear part and the wall data are explicit.
With `walls` the state is without `wall_lift`.
"""
function split_ode_problem(prob::SpectralProblem, U0::Tuple, tspan)
    u0 = to_coefficients(prob.plan, U0)
    Lvec = vec(copyto!(similar(u0), _uncoupled(linear_part(prob), prob, "split_ode_problem")))
    rhs! = coefficient_rhs(prob; linear = false)
    SplitODEProblem(DiagonalOperator(Lvec), (du, u, _, t) -> rhs!(du, u, prob.params, t), vec(u0), tspan)
end

"""
    solve_poisson(plan, f)

Zero-mean solution of `Δu = f`. The mean of `f` has no solution and is dropped,
with a warning if it is not negligible.
"""
function solve_poisson(p::AbstractSpectralPlan, f)
    λ = laplacian_eigenvalues(p)
    mean = integrate(p, f) / integrate(p, fill!(similar(f), 1))
    _warn_mean("solve_poisson: right-hand side", mean, f)
    a = analyze(p, f)
    a .= ifelse.(λ .== 0, zero(eltype(a)), a ./ λ)
    return synthesize(p, a)
end
