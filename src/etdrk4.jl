# Exponential time integration of ∂t U = 𝓛U + 𝓝(U) for NF real fields, written
# against interface.jl only. State: complex array (coeffsize(plan)..., NF).

using SciMLBase: SciMLBase, SplitODEProblem, solve, step!
using SciMLOperators: DiagonalOperator

export SpectralProblem, SpectralETD1, SpectralETDRK4, SpectralETDRK4K, ETDStepper, solve, step!
export to_coefficients, to_grid, split_ode_problem, solve_poisson

"""
    SpectralProblem(plan, nfields; symbol, nonlinear! = nothing, params = nothing)

`symbol(λ, ds, params)` receives the Laplacian eigenvalue array and the
`derivative_symbols` NamedTuple and returns the linear part, built from arrays
and scalars:

- a tuple of `nfields` entries: each field is uncoupled, e.g. `(κ * λ,)`;
- a tuple of `nfields` row tuples (or a `Matrix`): per-mode block coupling, e.g.
  `((0, 1), (c^2 * λ, 0))`. Write tuples: `[0 1; λ 0]` concatenates arrays.

`nonlinear!(dU, U, ctx, params, t)` writes the nonlinear part into the `nfields`
real grid arrays `dU` (zeroed on entry) given grid values `U`. `ctx.plan` is the
plan and `ctx.a[i]` the coefficients of `U[i]`; do not modify either.
"""
struct SpectralProblem{NF,P,S,N,Q}
    plan::P
    symbol::S
    nonlinear!::N
    params::Q
end

SpectralProblem(plan, nfields::Integer; symbol, nonlinear! = nothing, params = nothing) =
    SpectralProblem{Int(nfields),typeof(plan),typeof(symbol),typeof(nonlinear!),typeof(params)}(
        plan, symbol, nonlinear!, params)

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
final weights, other internal stages. It keeps order 4 for reactions whose value on a
Dirichlet wall varies in time, where `SpectralETDRK4` has order 3. One more weight array.
Prefer it for sources, wall data or gradient terms at walls, and for long runs of waves with
a weak explicit term, where its energy drift was lower.
"""
struct SpectralETDRK4K <: SciMLBase.AbstractODEAlgorithm end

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
# augmented matrix is (e^Z, φ1(Z), φ2(Z), φ3(Z)); unlike an eigendecomposition
# this also covers defective Z, such as the constant mode of the wave equation.
function block_phi_functions(Z::Matrix{ComplexF64})
    NF = size(Z, 1)
    A = zeros(ComplexF64, 4NF, 4NF)
    A[1:NF, 1:NF] .= Z
    for i in 1:3NF
        A[i, i+NF] = 1
    end
    F = exp(A)
    ntuple(k -> F[1:NF, (k-1)*NF+1:k*NF], 4)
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

struct ETDStepper{A,P,C,S,G,H}
    alg::A
    problem::P
    h::H
    coefficients::C
    stages::S   # coefficient work arrays
    U::G
    dU::G
end

"""
    ETDStepper(problem, h; alg = SpectralETDRK4())

Precomputed fixed-step integrator. `step!(stepper, u, t)` advances the state
array `u` in place from `t` to `t + h`.
"""
function ETDStepper(prob::SpectralProblem{NF}, h; alg = SpectralETDRK4()) where {NF}
    p = prob.plan
    cs = coeffsize(p)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    L = linear_part(prob)
    block = ndims(L) == length(cs) + 2
    weights = if block
        W = block_coefficient_arrays(alg, Float64(h), reshape(L, prod(cs), NF, NF))
        map(w -> reshape(w, size(L)), W)
    else
        coefficient_arrays(alg, Float64(h), L)
    end
    coefficients = map(w -> copyto!(similar(λ, Complex{T}, size(w)), Complex{T}.(w)), weights)
    nstages = prob.nonlinear! === nothing ? 1 : alg isa SpectralETD1 ? 2 : 7
    stages = ntuple(_ -> new_state(p, NF), nstages)
    grid() = ntuple(_ -> fill!(similar(λ, T, gridsize(p)), 0), Val(NF))
    ETDStepper(alg, prob, T(h), coefficients, stages, grid(), grid())
end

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

# out = transform of 𝓝(synthesis of v).
function nonlinear_term!(out, s::ETDStepper, v, t)
    prob = s.problem
    p = prob.plan
    N = Val(nfields(prob))
    a = fields(v, N)
    for i in 1:nfields(prob)
        synthesize!(s.U[i], p, a[i])
        fill!(s.dU[i], 0)
    end
    prob.nonlinear!(s.dU, s.U, (; plan = p, a), prob.params, t)
    for i in 1:nfields(prob)
        analyze!(field(out, i), p, s.dU[i])
    end
    return out
end

function SciMLBase.step!(s::ETDStepper, u, t)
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
    nonlinear_term!(Na, s, a, t + h / 2)
    stage .= E2u
    addmul!(stage, Q, Na)
    nonlinear_term!(Nb, s, stage, t + h / 2)
    setmul!(stage, E2, a)
    Nc .= 2 .* Nb .- Nu   # Nc is free until the last evaluation
    addmul!(stage, Q, Nc)
    nonlinear_term!(Nc, s, stage, t + h)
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
    nonlinear_term!(Na, s, stage, t + h / 2)
    work .= Na .- Nu
    addmul!(stage, Q2, work)
    nonlinear_term!(Nb, s, stage, t + h / 2)
    setmul!(next, E, u)
    addmul!(next, f1, Nu)
    stage .= next
    work .= 2 .* Nb
    addmul!(stage, g2, work)
    work .-= Nu
    addmul!(stage, f3, work)
    nonlinear_term!(Nc, s, stage, t + h)
    Na .+= Nb
    addmul!(next, g2, Na)
    addmul!(next, f3, Nc)
    u .= next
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
    saved = [to_grid(prob.plan, u)]
    stepper = nothing
    for (a, b) in zip(times, times[2:end])
        n = _step_count(a, b, dt)
        h = (b - a) / n
        if stepper === nothing || !isapprox(h, stepper.h; rtol = 100eps(typeof(stepper.h)))
            stepper = ETDStepper(prob, h; alg)
        end
        for k in 0:n-1
            step!(stepper, u, a + k * h)
        end
        push!(saved, to_grid(prob.plan, u))
    end
    return (t = times, u = saved)
end

"""
    split_ode_problem(problem, U0::Tuple, tspan)

`SplitODEProblem` on the flattened coefficient state, for uncoupled symbols only:
the linear part is a `DiagonalOperator`, the nonlinear part is explicit.
"""
function split_ode_problem(prob::SpectralProblem, U0::Tuple, tspan)
    u0 = to_coefficients(prob.plan, U0)
    L = linear_part(prob)
    ndims(L) == ndims(u0) || throw(ArgumentError("split_ode_problem needs an uncoupled (tuple) symbol"))
    Lvec = vec(copyto!(similar(u0), L))
    s = ETDStepper(prob, one(real(eltype(u0))); alg = SpectralETD1())
    function explicit!(du, u, _, t)
        if prob.nonlinear! === nothing
            fill!(du, 0)
        else
            nonlinear_term!(reshape(du, size(u0)), s, reshape(u, size(u0)), t)
        end
        return nothing
    end
    SplitODEProblem(DiagonalOperator(Lvec), explicit!, vec(u0), tspan)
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
