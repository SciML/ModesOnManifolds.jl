# The SciML solver interface: `solve(prob, alg)` through `init`, `step!` and `solve!`.

const ETDAlgorithm = Union{SpectralETD1,SpectralETDRK4,SpectralETDRK4K}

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
    init(prob::SpectralPDEProblem, alg = SpectralETDRK4(); dt, saveat = nothing, save_everystep = isempty(saveat))

`saveat` is a spacing or a collection of times. As elsewhere in SciML, every step
is saved when it is not given.
"""
function SciMLBase.init(prob::SpectralPDEProblem, alg::ETDAlgorithm = SpectralETDRK4(); dt = nothing,
        saveat = nothing, save_everystep = saveat === nothing || isempty(saveat))
    prob.tspan === nothing && fail("a steady problem has nothing to step: use solve(prob)")
    dt === nothing && fail("$(nameof(typeof(alg))) takes fixed steps: solve(prob, alg; dt = ...)")
    t0, tf = prob.tspan
    tf > t0 && dt > 0 || fail("need tspan[2] > tspan[1] and dt > 0")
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
    n = max(1, ceil(Int, (b - a) / i.dt - 1e-8))
    h = (b - a) / n
    if i.stepper === nothing || !isapprox(h, i.stepper.h; rtol = 100eps(typeof(i.stepper.h)))
        i.stepper = ETDStepper(i.prob.problem, h; alg = i.alg)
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
        elseif i.interval == length(i.stops)
            i.retcode = SciMLBase.ReturnCode.Success
        end
    end
    return i
end

function SciMLBase.solve!(i::SpectralIntegrator)
    while i.retcode == SciMLBase.ReturnCode.Default
        step!(i)
    end
    original = SciMLBase.build_solution(coefficient_problem(i.prob), i.alg, i.ts, map(vec, i.us); retcode = i.retcode)
    return SciMLBase.wrap_sol(original, attach(i.prob))
end

SciMLBase.solve(prob::SpectralPDEProblem, alg::ETDAlgorithm; kwargs...) = solve!(init(prob, alg; kwargs...))

"""
    solve(prob::SpectralPDEProblem; kwargs...)

Steady problems are solved directly; time-dependent ones with `SpectralETDRK4()`.
"""
SciMLBase.solve(prob::SpectralPDEProblem; kwargs...) =
    prob.tspan === nothing ? solve_steady(prob; kwargs...) : solve(prob, SpectralETDRK4(); kwargs...)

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
    L = linear_part(core)
    shape = size(prob.u0)
    ndims(L) == length(shape) && return split_ode_problem(core, prob.initial, prob.tspan)
    linear = copyto!(similar(prob.u0, eltype(prob.u0), size(L)), L)
    # Built on first use: `solve!` attaches this problem to every solution, and
    # the weight tables of a block symbol are not cheap.
    cache = Ref{Any}(nothing)
    function rhs!(du, u, _, t)
        v, dv = reshape(u, shape), reshape(du, shape)
        if core.nonlinear! === nothing
            fill!(dv, 0)
        else
            cache[] === nothing && (cache[] = ETDStepper(core, one(real(eltype(prob.u0))); alg = SpectralETD1()))
            nonlinear_term!(dv, cache[], v, t)
        end
        addmul!(dv, linear, v)
        return nothing
    end
    return SciMLBase.ODEProblem(rhs!, vec(copy(prob.u0)), prob.tspan)
end

function solve_steady(prob)
    (; g, operators) = prob.steady
    u = if prob.surface === nothing
        Tuple(solve_mode(prob.plan, prob.domain, op, gi) for (op, gi) in zip(operators, g))
    else
        Tuple(surface_poisson(prob.surface, gi ./ op[unit(1)]).u for (op, gi) in zip(operators, g))
    end
    retcode = all(f -> all(isfinite, f), u) ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.Failure
    return SciMLBase.wrap_sol((; u, retcode), attach(prob))
end
