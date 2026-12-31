# From classified terms to plan, symbol and kernels.

"""
    SpectralMetadata

What `wrap_sol` needs to present a result in the variables of the `PDESystem`.
"""
struct SpectralMetadata{hasTime} <: SciMLBase.AbstractDiscretizationMetadata{hasTime}
    discretization::SpectralDiscretization
    pdesys::PDESystem
    problem::Any   # the `SpectralPDEProblem` being solved; `nothing` until then
end
SpectralMetadata{h}(disc, pdesys) where {h} = SpectralMetadata{h}(disc, pdesys, nothing)

attach(prob) = typeof(prob.metadata)(prob.metadata.discretization, prob.metadata.pdesys, prob)

"""
    SpectralSystem

What `symbolic_discretize` returns: the classified equations, before any grid
exists. `exact[(row, column)]` maps operator monomials, powers of `(Δ, ∂1, ..., ∂d)` on a
`d`-torus and of `(Δ, ∂φ)` on a sphere, to their coefficients, `pointwise[row]` is
evaluated on the grid, and `initial[i]` is the initial value of state `names[i]`.
"""
struct SpectralSystem
    compiler::Compiler
    names::Vector{Any}    # state entries: the dependent variables, then time derivatives
    exact::Dict{Tuple{Int,Int},Dict{Monomial,Any}}   # coefficients: numbers or expressions in parameters
    pointwise::Dict{Int,Num}
    initial::Dict{Int,Num}
    defaults::Vector{Float64}   # values of `compiler.parameters`
    tspan::Union{Nothing,Tuple{Float64,Float64}}
    metadata::SpectralMetadata
end

operator_name(m, c) = (m[1] == 0 ? "" : "Δ^$(m[1]) ") *
    join("∂_$(c.coordinates[c.periodic ? j : c.symmetry])^$(m[j+1]) " for j in 1:length(m)-1 if m[j+1] > 0)

function Base.show(io::IO, sys::SpectralSystem)
    c = sys.compiler
    print(io, "SpectralSystem(", sys.tspan === nothing ? "steady" : "tspan = $(sys.tspan)", ")")
    for (row, name) in enumerate(sys.names)
        terms = ["$v $(operator_name(m, c))$(sys.names[j])" for ((i, j), op) in sys.exact if i == row for (m, v) in op]
        haskey(sys.pointwise, row) && push!(terms, "pointwise($(sys.pointwise[row]))")
        lhs = sys.tspan === nothing ? "0" : "d/dt $name"
        print(io, "\n  ", lhs, " = ", isempty(terms) ? "0" : join(sort!(terms), " + "))
        haskey(sys.initial, row) && print(io, ",   initially ", sys.initial[row])
    end
    isempty(c.primitives) ||
        print(io, "\n  with ", join(("$s = $(p.kind) $(p.monomial) of $(p.source isa Int ? sys.names[p.source] : join(expressions(p.source), ", "))"
            for (p, s) in c.primitives), ", "))
end

"""
    SpectralPDEProblem <: SciMLBase.AbstractPDEProblem

What `discretize` returns. `u0` is the initial coefficient state of size
`(coeffsize(plan)..., nfields)`, `initial` the same fields on the grid and `p` the
parameter values, in the order of `parameters`. A steady problem has
`tspan === nothing`.
"""
struct SpectralPDEProblem <: SciMLBase.AbstractPDEProblem
    problem::Any          # core `SpectralProblem`; `nothing` for a steady system
    u0::Any
    initial::Tuple
    tspan::Union{Nothing,Tuple{Float64,Float64}}
    p::Any                # vector of parameter values, `NullParameters` without any
    plan::AbstractSpectralPlan
    surface::Any
    domain::SpatialDomain
    time::Any
    coordinates::Vector{Any}
    names::Vector{Any}
    oversample::Float64
    exact::Dict{Tuple{Int,Int},Dict{Monomial,Float64}}
    steady::Any
    walls::Any            # `WallData`, or `nothing` without data on a wall
    metadata::SpectralMetadata
    parameters::Vector{Any}
    template::Any         # what does not depend on `u0`, `tspan` or `p`
end

function Base.show(io::IO, prob::SpectralPDEProblem)
    kind = prob.tspan === nothing ? "steady" : "tspan = $(prob.tspan)"
    print(io, "SpectralPDEProblem($kind, $(join(prob.names, ", ")), grid $(gridsize(prob.plan)), oversample $(prob.oversample))")
end
Base.show(io::IO, ::MIME"text/plain", prob::SpectralPDEProblem) = show(io, prob)

# `p` as a vector in the order of `parameters`; pairs change single entries.
function parameter_vector(prob, p)
    p === prob.p && return p
    old = prob.p
    old isa SciMLBase.NullParameters && fail("this problem has no parameters")
    if p isa AbstractDict || (p isa AbstractVector && !isempty(p) && first(p) isa Pair) || p isa Pair
        q = copy(old)
        for (name, value) in (p isa Pair ? (p,) : p)
            i = findfirst(x -> isequal(x, unwrap(name)), prob.parameters)
            i === nothing && fail("`$name` is not a live parameter of this problem; these are: $(join(prob.parameters, ", ")). " *
                "Exponents and the coefficients of wall conditions (`h`) are compiled in: change them with a new `discretize`")
            q[i] = value
        end
        return q
    end
    length(p) == length(old) || fail("expected $(length(old)) parameter values, in the order $(join(prob.parameters, ", "))")
    return convert(typeof(old), collect(p))
end

"""
    remake(prob::SpectralPDEProblem; u0, tspan, p)

`p` is a vector in the order of `prob.parameters`, or pairs `κ => 2.0` for some of
them. Initial conditions that use a parameter are evaluated again, unless `u0` is
given. Nothing is recompiled.
"""
function SciMLBase.remake(prob::SpectralPDEProblem; u0 = nothing, tspan = prob.tspan, p = prob.p)
    steady = prob.tspan === nothing
    steady && (u0 === nothing && tspan === nothing) || !steady ||
        fail("a steady problem has no `u0` or `tspan`")
    q = parameter_vector(prob, p)
    steady && return instantiate(prob.template, q, nothing, nothing)
    if u0 === nothing && (q === prob.p || !prob.template.parametric_initial)
        u0 = prob.u0
    end
    return instantiate(prob.template, q, Float64.(Tuple(tspan)), u0)
end

function coordinate_arrays(p, domain, surface, variables)
    n = length(variables)
    cartesian = domain isa WalledDomain && iscartesian(domain, variables)
    model = model_of(domain)
    domain isa WalledDomain && return cartesian ? cartesian_nodes(p) : nodes(p)
    n == length(nodes(p)) && return nodes(p)
    domain isa CurvedSurface && return surface.positions
    model isa RoundSphere && return cartesian_nodes(p)
    fail("$n coordinates do not fit this domain")
end

function choose_oversample(disc, c, terms)
    disc.oversample === :auto || return Float64(disc.oversample)
    placeholders = [unwrap(s) for (_, s) in c.primitives]
    # what is evaluated and transformed on the way counts as much as the result
    terms = [terms; reduce(vcat, (expressions(prim.source) for (prim, _) in c.primitives); init = Num[])]
    degrees = [degree(ex, placeholders, c.coordinates) for ex in terms]
    if any(isnothing, degrees)
        @warn "the pointwise part is not polynomial, so aliasing cannot be removed exactly; using oversample = 2" terms = terms[findall(isnothing, degrees)]
        return 2.0
    end
    p = maximum(degrees; init = 0)
    # The metric factors of a surface are one more spatially varying factor.
    c.geometry === :surface && (p = max(p, 1) + 1)
    return max(1.0, (p + 1) / 2)
end

function make_plan(disc, c, oversample)
    domain = disc.domain
    if domain isa WalledDomain
        walled = with_walls(core_domain(domain, disc.resolution; oversample); wall_coefficients(c.walls)...)
        return plan(walled, disc.arraytype, disc.precision; disc.plan_kwargs...)
    end
    model = model_of(domain)
    spectral = if model isa RoundSphere
        (; L) = disc.resolution
        model.n == 2 ? SphereDomain(L; oversample) : HypersphereDomain(model.n, L; oversample)
    else
        d = size(model.lattice, 1)
        (; n) = disc.resolution
        n = n isa Integer ? ntuple(_ -> Int(n), d) : Tuple(Int.(n))
        length(n) == d || fail("n must have $d entries")
        # Round the grid up so that `n` modes per direction survive the dealiasing filter.
        m = oversample == 1 ? n : map(k -> 2 * nextprod((2, 3, 5), ceil(Int, oversample * k / 2)), n)
        TorusDomain(model.lattice, m; oversample)
    end
    return plan(spectral, disc.arraytype, disc.precision; disc.plan_kwargs...)
end

# Δ written out as Σ ∂j² goes back to `λ`, which is exact at every mode.
function fold_laplacian!(operator, dimension)
    for m in collect(keys(operator))
        haskey(operator, m) && m[2] == 2 || continue
        base = (m[1], ntuple(_ -> 0, dimension)...)
        squares = [bump(base, j + 1, 2) for j in 1:dimension]
        all(s -> isequal(get(operator, s, nothing), operator[m]), squares) || continue
        v = operator[m]
        foreach(s -> delete!(operator, s), squares)
        operator[bump(base, 1)] = haskey(operator, bump(base, 1)) ? operator[bump(base, 1)] + v : v
    end
    return operator
end

# The number a coefficient stands for at the parameter values `q`.
function coefficient_value(v, parameters, q)
    v isa Num || return Float64(v)
    value = number(Symbolics.substitute(v, Dict(x => Float64(y) for (x, y) in zip(parameters, q))))
    value isa Real && isfinite(value) || fail("coefficient `$v` is $value at these parameter values")
    return Float64(value)
end

evaluate_operators(exact, parameters, q) = Dict(k => Dict(m => coefficient_value(v, parameters, q)
    for (m, v) in operator) for (k, operator) in exact)

# Sum of the multipliers of one matrix entry.
function entry_symbol(p, domain, operator)
    λ = laplacian_eigenvalues(p)
    out = fill!(similar(λ, Complex{eltype(λ)}), 0)
    for (m, v) in operator
        out .+= v .* multiplier(p, domain, m)
    end
    return out
end

function linear_symbol(p, domain, exact, NF)
    entries = Dict(k => entry_symbol(p, domain, op) for (k, op) in exact)
    entry(i, j) = get(entries, (i, j), 0)
    L = all(k -> k[1] == k[2], keys(entries)) ?
        ntuple(i -> entry(i, i), NF) : ntuple(i -> ntuple(j -> entry(i, j), NF), NF)
    return (λ, ds, params) -> L
end

const diffusion_monomial = (1, 0)     # Δ on a domain with walls

add_lift!(u, p, walls) = isempty(walls) ? u : (u .+= wall_lift(p, walls))
walls_of(prob, i, t) = prob.walls === nothing ? (;) : prob.walls(prob.p, t)[i]

function solve_mode(p, domain, operator, g, walls)
    s = entry_symbol(p, domain, operator)
    b = analyze(p, g)
    isempty(walls) || (b .+= get(operator, diffusion_monomial, 0) .* wall_load(p, walls))
    scale = maximum(abs, b)
    dropped = maximum(abs.(b) .* (s .== 0))
    dropped > sqrt(eps(real(eltype(b)))) * scale &&
        @warn "steady solve: the source has a component in the null space of the operator (e.g. a non-zero mean for Poisson), which is ignored" dropped
    b .= ifelse.(s .== 0, zero(eltype(b)), .-b ./ s)
    return add_lift!(synthesize(p, b), p, walls)
end

# Plan, surface and the coordinate symbols that kernels read.
function build_grid(disc, c, expressions)
    domain = disc.domain
    oversample = choose_oversample(disc, c, expressions)
    p = make_plan(disc, c, oversample)
    surface = c.geometry === :surface ? ParametricSurface(p, domain.embedding(p)...) : nothing
    arrays = coordinate_arrays(p, domain, surface, c.coordinates)
    return (; p, surface, arrays, oversample)
end

# Kernels of expressions that are evaluated once per problem, over coordinates and parameters.
function grid_kernels(c, arrays, expressions)
    symbols = [Pair{Num,Any}[Num(x) => a for (x, a) in zip(c.coordinates, arrays)]; parameter_symbols(c)]
    return map(ex -> Kernel(ex, symbols), expressions)
end

on_grid(p, kernel, q) = (λ = laplacian_eigenvalues(p); T = eltype(λ);
    kernel(similar(λ, T, gridsize(p)), (), zero(T), q))

parameter_free(c, expression) = !depends(expression, c.parameters)

# Everything that is compiled or tabulated once; `instantiate` adds `u0`, `tspan` and `p`.
struct Template{S,P,F,A,N,K<:Tuple}
    system::S
    plan::P
    surface::F
    arrays::A
    nonlinear!::N
    kernels::K            # initial values, or the sources of a steady problem
    walls::Any
    oversample::Float64
    parametric_initial::Bool
    diffusion::Any        # field index => kernels of `explicit_diffusion`
end

function Template(sys::SpectralSystem)
    c, disc = sys.compiler, sys.metadata.discretization
    evolving = sys.tspan !== nothing
    on_each = evolving ? [sys.initial[i] for i in eachindex(sys.names)] : [sys.pointwise[i] for i in eachindex(c.calls)]
    (; p, surface, arrays, oversample) = build_grid(disc, c, evolving ? collect(values(sys.pointwise)) : on_each)
    nonlinear! = !evolving || isempty(sys.pointwise) ? nothing :
        build_pointwise(c, p, disc.domain, sort!(collect(sys.pointwise); by = first), arrays)
    kernels = Tuple(grid_kernels(c, arrays, on_each))
    diffusion = evolving ? [i => explicit_diffusion(sys, i) for i in eachindex(c.calls)] : []
    return Template(sys, p, surface, arrays, nonlinear!, kernels, wall_data(c, p), oversample,
        !all(ex -> parameter_free(c, ex), on_each),
        [i => grid_kernels(c, arrays, k) for (i, k) in diffusion if k !== nothing])
end

function SpectralPDEProblem(sys::SpectralSystem)
    template = Template(sys)
    T = eltype(laplacian_eigenvalues(template.plan))
    q = isempty(sys.compiler.parameters) ? SciMLBase.NullParameters() : T.(sys.defaults)
    return instantiate(template, q, sys.tspan, nothing)
end

function instantiate(b::Template, q, tspan, u0)
    sys, p, surface = b.system, b.plan, b.surface
    c, disc = sys.compiler, sys.metadata.discretization
    exact = evaluate_operators(sys.exact, c.parameters, q isa SciMLBase.NullParameters ? () : q)
    common = (p, surface, disc.domain)
    if tspan === nothing
        steady = (; g = map(k -> on_grid(p, k, q), collect(b.kernels)),
            operators = [exact[(i, i)] for i in eachindex(c.calls)])
        return SpectralPDEProblem(nothing, nothing, (), nothing, q, common..., nothing, c.coordinates, sys.names,
            b.oversample, exact, steady, b.walls, sys.metadata, c.parameters, b)
    end
    NF = length(sys.names)
    initial = u0 === nothing ? map(k -> on_grid(p, k, q), b.kernels) : to_grid(p, u0)
    u0 === nothing && (u0 = to_coefficients(p, initial))
    nonlinear! = b.nonlinear!
    coefficient(row, j, m) = get(get(exact, (row, j), Dict{Monomial,Float64}()), m, 0.0)
    core = if c.geometry === :surface
        surface_problem(surface, NF; reaction! = nonlinear!, params = q,
            diffusion = [coefficient(i, j, unit(c, 1)) for i in 1:NF, j in 1:NF],
            linear = [coefficient(i, j, unit(c, 0)) for i in 1:NF, j in 1:NF])
    else
        SpectralProblem(p, NF; symbol = linear_symbol(p, disc.domain, exact, NF), nonlinear!, params = q,
            (b.walls === nothing ? (;) : (; b.walls, diffusion = [coefficient(i, j, unit(c, 1)) for i in 1:NF, j in 1:NF]))...)
    end
    return SpectralPDEProblem(core, u0, initial, tspan, q, common..., c.time, c.coordinates, sys.names,
        b.oversample, exact, nothing, b.walls, sys.metadata, c.parameters, b)
end
