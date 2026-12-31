# The SciML solver interface: `solve(prob, alg)` through `init`, `step!` and `solve!`.

const SpectralAlgorithm = Union{SpectralETD1,SpectralETDRK4,SpectralETDRK4K,SpectralBDF}

# Krogstad's scheme keeps its order with moving wall data; Cox and Matthews' allows a larger explicit part of a diffusion term.
default_algorithm(prob) = has_explicit_diffusion(prob.template.system.compiler) ? SpectralETDRK4() : SpectralETDRK4K()

"""
    SpectralIntegrator <: SciMLBase.DEIntegrator

Returned by `init`. `u` is the coefficient state at `t`; `step!(integrator)` takes
one step and `solve!(integrator)` finishes and returns the solution.
"""
mutable struct SpectralIntegrator{Alg,U,T} <: SciMLBase.DEIntegrator{Alg,true,U,T}
    const alg::Alg
    const prob::SpectralPDEProblem
    const u::U
    t::T
    const dt::T
    const stops::Vector{T}          # times a step must land on, `tspan[1]` first
    const saves::Set{T}
    const save_everystep::Bool
    const ts::Vector{T}
    const us::Vector{Any}           # coefficient states at `ts`
    stepper::Any
    interval::Int
    substep::Int
    retcode::SciMLBase.ReturnCode.T
end

Base.show(io::IO, i::SpectralIntegrator) = print(io, "SpectralIntegrator(t = $(i.t), retcode = $(i.retcode))")
Base.show(io::IO, ::MIME"text/plain", i::SpectralIntegrator) = show(io, i)

"""
    init(prob::SpectralPDEProblem, alg = default_algorithm(prob); dt, saveat = nothing, save_everystep = isempty(saveat), warn_explicit = true)

`saveat` is a spacing or a collection of times. As elsewhere in SciML, every step
is saved when it is not given. `warn_explicit = false` silences the warnings about explicit
second-order terms: from `SpectralBDF` always, from the others if the implicit part is too small
for large steps.
"""
function SciMLBase.init(prob::SpectralPDEProblem, alg::SpectralAlgorithm = default_algorithm(prob); dt = nothing,
        saveat = nothing, save_everystep = saveat === nothing || isempty(saveat), warn_explicit = true)
    prob.tspan === nothing && fail("a steady problem has nothing to step: use solve(prob)")
    dt === nothing && fail("$(nameof(typeof(alg))) takes fixed steps: solve(prob, alg; dt = ...)")
    t0, tf = prob.tspan
    tf > t0 && dt > 0 || fail("need tspan[2] > tspan[1] and dt > 0")
    warn_explicit && warn_diffusion(prob, alg)
    requested = saveat === nothing ? Float64[] :
        saveat isa Number ? collect(Float64, t0:saveat:tf) : collect(Float64, saveat)
    # A `t0:saveat:tf` range can stop just short of `tf`.
    saveat isa Number && !isempty(requested) && tf - requested[end] < 1e-8 * (tf - t0) && (requested[end] = tf)
    inside = filter(t -> t0 < t < tf, requested)
    saves = Set(inside)
    ends = save_everystep || isempty(requested) || saveat isa Number
    (ends || tf in requested) && push!(saves, tf)
    start = ends || t0 in requested
    u = copy(prob.u0)
    return SpectralIntegrator{typeof(alg),typeof(u),Float64}(alg, prob, u, t0, Float64(dt),
        sort!(unique!([t0; inside; tf])), saves, save_everystep,
        start ? [t0] : Float64[], start ? Any[copy(u)] : Any[], nothing, 1, 0, SciMLBase.ReturnCode.Default)
end

# Steps are shortened where needed to land on the save times.
function SciMLBase.step!(i::SpectralIntegrator)
    i.retcode == SciMLBase.ReturnCode.Default || return i
    a, b = i.stops[i.interval], i.stops[i.interval+1]
    n = _step_count(a, b, i.dt)
    h = (b - a) / n
    if i.stepper === nothing || !isapprox(h, i.stepper.h; rtol = 100eps(typeof(i.stepper.h)))
        i.stepper = _stepper(i.prob.problem, h, i.alg)
    end
    step!(i.stepper, i.u, a + i.substep * h)
    i.substep += 1
    arrived = i.substep == n
    i.t = arrived ? b : a + i.substep * h
    if i.save_everystep || (arrived && b in i.saves)
        push!(i.ts, i.t)
        push!(i.us, copy(i.u))
    end
    if arrived
        i.interval += 1
        i.substep = 0
        if !all(isfinite, i.u)
            i.retcode = SciMLBase.ReturnCode.Unstable
            warn_unstable(i)
        elseif i.interval == length(i.stops)
            i.retcode = SciMLBase.ReturnCode.Success
        end
    end
    return i
end

# On a surface the metric makes part of every Laplacian explicit.
steps_diffusion_explicitly(c::Compiler) = c.geometry === :surface || has_explicit_diffusion(c)

# Least implicit fraction of a diffusion coefficient at which stiff modes do not grow, measured: 0.5 and 0.596.
least_fraction(::SpectralAlgorithm) = 0.5
least_fraction(::SpectralETDRK4K) = 0.6

function warn_diffusion(prob, alg)
    if alg isa SpectralBDF
        steps_diffusion_explicitly(prob.template.system.compiler) && warn_extrapolated(alg)
        return nothing
    end
    fraction = implicit_fraction(prob)
    (fraction === nothing || fraction >= least_fraction(alg)) && return nothing
    other = fraction >= least_fraction(SpectralETDRK4()) ? "Use `SpectralETDRK4()`, which needs 0.5" : "Use a small dt and check the result by halving it"
    @warn "only the constant part of a diffusion coefficient is stepped implicitly, here $(round(fraction; digits = 3)) of its " *
        "largest value. `$(nameof(typeof(alg)))` needs about $(least_fraction(alg)) to be stable at large steps. Below that the result can be " *
        "wrong with the retcode `Success`. $other. `warn_explicit = false` silences this."
    return nothing
end

# For stiff modes the implicit part is `L u(t + h)` and the explicit one `ε L Σ γ_j u(t - jh)`. The
# extrapolation weights have Σ|γ_j| = 2^order - 1 and alternating signs, so it is stable for ε below 1/Σ|γ_j|.
warn_extrapolated(alg) = @warn "this problem has second or higher derivative terms that are stepped explicitly, because " *
    "their coefficient varies in space or with the unknowns. `SpectralBDF($(alg.order))` is stable only while the varying part " *
    "is below about 1/$(2^alg.order - 1) of the constant part. Beyond that the result can be wrong with the retcode `Success`: " *
    "check it by halving dt, or use `SpectralETDRK4()`. `warn_explicit = false` silences this." maxlog = 1

function warn_unstable(i)
    steps_diffusion_explicitly(i.prob.template.system.compiler) || return nothing
    other = i.alg isa Union{SpectralBDF,SpectralETDRK4K} ? ", or `SpectralETDRK4()`, which is stable with a larger explicit part" : ""
    @warn "the solution is not finite at t = $(i.t). The likely cause is the step dt = $(i.dt): the part of a second or " *
        "higher derivative term that varies in space or with the unknowns is stepped explicitly, which limits dt. " *
        "Try a smaller dt$other."
    return nothing
end

function SciMLBase.solve!(i::SpectralIntegrator)
    while i.retcode == SciMLBase.ReturnCode.Default
        step!(i)
    end
    original = SciMLBase.build_solution(coefficient_problem(i.prob), i.alg, i.ts, map(vec, i.us); retcode = i.retcode)
    return SciMLBase.wrap_sol(original, attach(i.prob))
end

SciMLBase.solve(prob::SpectralPDEProblem, alg::SpectralAlgorithm; kwargs...) = solve!(init(prob, alg; kwargs...))

"""
    solve(prob::SpectralPDEProblem; kwargs...)

Steady problems are solved directly; time-dependent ones with `SpectralETDRK4K()`, or
with `SpectralETDRK4()` if a second-order term is stepped explicitly, as in `div(k * ∇(u))` with a
varying `k`: it is stable with a larger explicit part.
"""
SciMLBase.solve(prob::SpectralPDEProblem; kwargs...) =
    prob.tspan === nothing ? solve_steady(prob; kwargs...) : solve(prob, default_algorithm(prob); kwargs...)

"""
    solve(prob::SpectralPDEProblem, alg::SciMLBase.AbstractODEAlgorithm; kwargs...)

Hands the coefficient system to an ODE solver (load OrdinaryDiffEq): a
`SplitODEProblem` with a diagonal linear operator when the fields are uncoupled.
"""
function SciMLBase.solve(prob::SpectralPDEProblem, alg::SciMLBase.AbstractODEAlgorithm; kwargs...)
    prob.tspan === nothing && fail("a steady problem takes no time stepper: use solve(prob)")
    return SciMLBase.wrap_sol(solve(coefficient_problem(prob), alg; kwargs...), attach(prob))
end

"The ODE of the coefficient state `vec(u)` that a `SpectralPDEProblem` stands for."
function coefficient_problem(prob::SpectralPDEProblem)
    core = prob.problem
    ndims(linear_part(core)) == ndims(prob.u0) && return split_ode_problem(core, prob.initial, prob.tspan)
    rhs! = coefficient_rhs(core)
    return SciMLBase.ODEProblem((du, u, _, t) -> rhs!(du, u, core.params, t), vec(copy(prob.u0)), prob.tspan)
end

function solve_steady(prob)
    (; g, operators) = prob.steady
    u = if prob.surface === nothing
        Tuple(solve_mode(prob.plan, prob.domain, op, gi, walls_of(prob, i, false)) for (i, (op, gi)) in enumerate(zip(operators, g)))
    else
        Tuple(surface_poisson(prob.surface, .-gi ./ only(values(op))).u for (op, gi) in zip(operators, g))
    end
    retcode = all(f -> all(isfinite, f), u) ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.Failure
    return SciMLBase.wrap_sol((; u, retcode), attach(prob))
end
