# MethodOfLines problems shared by mol_fd.jl and mol_fourier.jl.
include(joinpath(@__DIR__, "..", "common.jl"))
using MethodOfLines, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF, SciMLBase, SparseArrays
using SparseConnectivityTracer, SparseMatrixColorings, LinearSolve, OrdinaryDiffEqTsit5
using ModelingToolkit: t_nounits as t
const Symbolics = ModelingToolkit.Symbolics
const SymbolicUtils = Symbolics.SymbolicUtils

const SETUP_BUDGET = 120.0 # seconds; a setup longer than this ends the space sweep

@parameters x y z
@variables u(..)
const Dt, Dx, Dy, Dz = Differential(t), Differential(x), Differential(y), Differential(z)
space(p) = [x, y, z][1:p.dim]

function pdesystem(p)
    X = space(p)
    U = u(t, X...)
    lhs = Dt(U)
    rhs = if p === BURGERS
        p.ν * Dx(Dx(U)) - U * Dx(U) + p.f(t, x)
    elseif p === BURGERS_FRONT
        p.ν * Dx(Dx(U)) - U * Dx(U)
    elseif p === VARADV
        -Dx(U) / (1 + EPS_A * cos(x))
    elseif p === ALLEN_CAHN
        p.ν * (Dx(Dx(U)) + Dy(Dy(U))) + U - U^3 + p.f(t, x, y)
    elseif p === REACTION_3D
        p.ν * (Dx(Dx(U)) + Dy(Dy(U)) + Dz(Dz(U))) + U - U^3 + p.f(t, x, y, z)
    else
        -Dx(U)
    end
    # u(0, x...) = u₀, and periodicity in each direction
    ends(d, a) = u(t, [e == d ? a : X[e] for e in 1:p.dim]...)
    bcs = [u(0, X...) ~ p.u(0, X...); [ends(d, 0) ~ ends(d, 2π) for d in 1:p.dim]]
    domains = [t ∈ Interval(0.0, p.T); [v ∈ Interval(0.0, 2π) for v in X]]
    return PDESystem(lhs ~ rhs, bcs, domains, [t; X], [U]; name = Symbol(p.name))
end

# Grid coordinates of every unknown, from its array indices; node i is at (i-1)h.
function node_coordinates(unknowns, n)
    index(s) = Symbolics.value.(SymbolicUtils.arguments(Symbolics.unwrap(s))[2:end])
    return [ntuple(d -> (index(s)[d] - 1) * 2π / n, length(index(s))) for s in unknowns]
end

# The explicit form: `mtkcompile` of the discretized system, solved by FBDF.
function ode_setup(p, disc, n; sparse_jacobian, explicit = false)
    system, tspan = symbolic_discretize(pdesystem(p), disc)
    compiled = mtkcompile(system)
    prob = ODEProblem(compiled, nothing, tspan)
    coords = node_coordinates(unknowns(compiled), n)
    exact = [p.u(p.T, c...) for c in coords]
    if sparse_jacobian && !explicit
        J = float.(jacobian_sparsity((du, v) -> prob.f(du, v, prob.p, 0.0), similar(prob.u0), prob.u0,
            TracerSparsityDetector()))
        colors = column_colors(coloring(J, ColoringProblem(), GreedyColoringAlgorithm()))
        inner = prob.f
        f = ODEFunction{true, SciMLBase.FullSpecialize}((du, v, q, s) -> inner(du, v, q, s);
            jac_prototype = J, colorvec = colors)
        prob = ODEProblem(f, prob.u0, tspan, prob.p)
    end
    alg = explicit ? Tsit5() : sparse_jacobian ? FBDF(linsolve = KLUFactorization()) : FBDF()
    solver = explicit ? "Tsit5 (ODEProblem via mtkcompile)" : sparse_jacobian ? "FBDF, sparse Jacobian, KLU (ODEProblem via mtkcompile)" :
        "FBDF, dense Jacobian (ODEProblem via mtkcompile)"
    run(tol) = () -> begin
        sol = solve(prob, alg; abstol = tol, reltol = tol, save_everystep = false, wrap = Val(false))
        SciMLBase.successful_retcode(sol) ? sol.u[end] : fill(Inf, length(prob.u0))
    end
    far = p === VARADV ? (away_from_jumps(first.(coords)),) : ()
    return run, exact, solver, length(prob.u0), far
end

# The default: `discretize`, which gives a DAEProblem.
function dae_setup(p, disc, n)
    prob = discretize(pdesystem(p), disc)
    # The solution includes both ends of each periodic direction: score each node
    # once, which also leaves out the corner that no equation constrains.
    grid = range(0, 2π, length = n + 1)[2:end]
    exact = [p.u(p.T, c...) for c in Iterators.product(ntuple(_ -> grid, p.dim)...)]
    run(tol) = () -> begin
        sol = solve(prob, DFBDF(); abstol = tol, reltol = tol, saveat = [p.T])
        SciMLBase.successful_retcode(sol) || return fill(Inf, size(exact))
        values = sol[u(t, space(p)...)]
        values[end, ntuple(_ -> 2:(n + 1), p.dim)...]
    end
    far = p === VARADV ? (away_from_jumps(grid),) : ()
    return run, exact, "DFBDF, dense Jacobian (default DAEProblem)", length(prob.u0), far
end

const TOLERANCES = [10.0^-k for k in 3:2:11]

function space_sweep(method, p, sizes, setup)
    for n in sizes
        local run, exact, solver, unknowns, far
        build = try
            warm = @elapsed((run, exact, solver, unknowns, far) = setup(n))
            # the first build of a run includes compiling MethodOfLines itself
            n == first(sizes) ? @elapsed((run, exact, solver, unknowns, far) = setup(n)) : warm
        catch e
            push!(SKIPPED, "$method $(p.name) n=$n setup: " * first(sprint(showerror, e), 300))
            println(last(SKIPPED))
            break
        end
        base = (; method, problem = p.name, n, unknowns, solver)
        r = sweep_time(tol -> () -> (run(tol), exact, far...), TOLERANCES; key = :tol, base, setup = build)
        # a size where every run fails (too coarse to be stable) does not end the sweep
        if build > SETUP_BUDGET || (r !== nothing && r.solve_min > BUDGET / 2)
            push!(SKIPPED, "$method $(p.name): sizes beyond n=$n (setup $(round(build; digits = 1)) s)")
            break
        end
    end
end

const PROBS = Dict("burgers" => BURGERS, "allencahn" => ALLEN_CAHN, "advection" => ADVECTION,
    "rd3" => REACTION_3D,
    "front" => BURGERS_FRONT, "varadv" => VARADV)
versions() = (; MethodOfLines = string(pkgversion(MethodOfLines)),
    ModelingToolkit = string(pkgversion(ModelingToolkit)))
