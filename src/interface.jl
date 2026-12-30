# PDEBase's hooks, in the order `symbolic_discretize` calls them. PDEBase does the
# parsing (variables, domains, parameters, conditions); the term classifier and
# code generator are ours.

PDEBase.get_time(disc::SpectralDiscretization) = disc.time

PDEBase.supported_conditions(::SpectralDiscretization) = PDEBase.SupportedConditions(
    geometries = (FlatTorus, RoundSphere, CurvedSurface), dirichlet = false, neumann = false,
    robin = false, periodic = false, interface = false,
    notes = "Closed domains: there is no boundary; periodicity is built into FlatTorus.")
PDEBase.supported_conditions(::SpectralDiscretization{<:WalledDomain}) = PDEBase.SupportedConditions(
    geometries = (SolidBall, SolidCylinder, SolidTorus, Annulus), dirichlet = true, neumann = true,
    robin = true, periodic = false, interface = false,
    notes = "One condition per face and unknown, linear with constant coefficients.")

check_coordinates(domain::WalledDomain, variables) = iscartesian(domain, variables)
function check_coordinates(domain, variables)
    n = length(variables)
    if domain isa FlatTorus
        d = size(domain.lattice, 1)
        n == d || fail("a $d-dimensional FlatTorus needs $d coordinates, got $n")
    else
        d = model_of(domain) isa RoundSphere ? model_of(domain).n : 2
        n in (d, d + 1) || fail("bind the $d angles or the $(d + 1) ambient coordinates of a sphere or surface, got $n coordinates")
    end
end

# Preflight on the system as written.
function PDEBase.interface_errors(pdesys::PDESystem, disc::SpectralDiscretization)
    spatial = 0
    for pairing in pdesys.domain
        variables = unwrap(pairing.variables)
        if pairing.domain isa SpatialDomain
            pairing.domain == disc.domain || fail("the PDESystem's domain is not the domain of the SpectralDiscretization")
            spatial += 1
            check_coordinates(disc.domain, bound_variables(pairing))
        elseif !(pairing.domain isa DomainSets.AbstractInterval && disc.time !== nothing && isequal(variables, unwrap(disc.time)))
            fail("unsupported domain `$(pairing.domain)` for `$variables`: pair the spatial coordinates with a FlatTorus, RoundSphere or CurvedSurface, and give a time variable to SpectralDiscretization(Ω, t; ...)")
        end
    end
    disc.time === nothing || any(p -> isequal(unwrap(p.variables), unwrap(disc.time)), pdesys.domain) ||
        fail("`$(disc.time)` has no domain in the PDESystem; for a steady problem use SpectralDiscretization(Ω; ...)")
    spatial == 1 || fail("bind all spatial coordinates in one pairing with a FlatTorus, RoundSphere or CurvedSurface")
    # PDEBase rewrites Grad, Divergence and Laplacian as flat Cartesian derivatives.
    disc.domain isa FlatTorus || PDEBase.expand_vector_operators(pdesys) === pdesys ||
        fail("Symbolics' Grad, Divergence, Curl and Laplacian are Cartesian; on a sphere or surface use Δ, ∇ and div of this package")
    return nothing
end

# Runs before `parse_bcs`, whose own messages assume a domain with a boundary.
function PDEBase.interface_errors(pdesys::PDESystem, v::PDEBase.VariableMap, disc::SpectralDiscretization)
    for bc in pdesys.bcs
        kind = try
            PDEBase.classify_condition(v, bc).kind
        catch e
            e isa ArgumentError || rethrow()
            :boundary
        end
        kind === :initial && continue
        disc.domain isa WalledDomain && (PDEBase._first_trace(bc) === nothing ?
            fail("unsupported condition `$bc`: it is neither at the initial time nor on a face " *
                "($(join(repr.(face_names(disc.domain)), ", "))); write `u(t, Γ)` with `Γ = boundarypiece(Ω, face)`") : continue)
        fail("unsupported condition `$bc`: a closed domain has no boundary, so only initial conditions `u(t0, x...) ~ ...` are accepted (periodicity is built into the domain)")
    end
    return nothing
end

function parameter_values(pdesys)
    values = Dict{Any,Any}()
    for field in (:initial_conditions, :defaults)
        hasproperty(pdesys, field) && getproperty(pdesys, field) !== nothing || continue
        for (k, v) in getproperty(pdesys, field)
            values[unwrap(k)] = v
        end
    end
    ps = pdesys.ps
    if ps isa AbstractVector
        for p in ps
            p isa Pair && (values[unwrap(p.first)] = p.second)
        end
    end
    return values
end

# Expanded, so that the constant part of a coefficient such as `2 + cos(x)` is found.
prepare(ex, parameters) = unwrap(Symbolics.expand(Symbolics.expand_derivatives(Num(unwrap(Symbolics.substitute(ex, parameters))))))

mutable struct SpectralSpace <: PDEBase.AbstractDiscreteSpace
    compiler::Compiler
    parameters::Dict{Any,Any}     # substituted into the equations
    defaults::Vector{Float64}     # of the live parameters, `compiler.parameters`
    conditions::Any               # what `read_walls` returned
end

function PDEBase.construct_discrete_space(v::PDEBase.VariableMap, disc::SpectralDiscretization)
    domain = disc.domain
    geometry = domain isa CurvedSurface ? :surface : domain isa FlatTorus ? :torus : domain isa WalledDomain ? :walled : :sphere
    periodic = model_of(domain) isa FlatTorus
    coordinates = collect(Any, map(unwrap, v.spatial_axes))
    dimension = geometry === :torus ? length(coordinates) : geometry === :sphere ? domain.n :
        geometry === :walled ? length(coordinates) : 2
    symmetry = geometry === :walled ? symmetry_index(domain) : dimension
    operations = collect(Any, v.depvar_ops)       # declared order; `v.ū` is not
    calls = Any[unwrap(op(v.args[op]...)) for op in operations]
    compiler = Compiler(geometry, domain, periodic, dimension, symmetry, v.time, coordinates, operations, calls,
        zeros(Int, length(calls)), Dict{Int,Int}(), [], [], nothing)
    return SpectralSpace(compiler, Dict(), Float64[], nothing)
end

struct SpectralEquationMap <: PDEBase.AbstractVarEqMapping
    field::Dict{Any,Int}      # equation -> the field it determines
    calls::Vector{Any}
end

PDEBase.get_eqvar(m::SpectralEquationMap, eq) = m.calls[m.field[eq]]

# Time order of each field in `ex`.
function time_orders!(orders, c, ex)
    ex = unwrap(ex)
    iscall(ex) || return orders
    op = operation(ex)
    if op isa Differential && isequal(op.x, c.time)
        i = field_index(c, unwrap(arguments(ex)[1]))
        i === nothing || (orders[i] = max(orders[i], op.order))
    end
    foreach(a -> time_orders!(orders, c, a), arguments(ex))
    return orders
end

# Decides which field each equation determines and lays out the state.
function PDEBase.construct_var_equation_mapping(equations, boundarymap, s::SpectralSpace, disc::SpectralDiscretization)
    c = s.compiler
    length(equations) == length(c.calls) || fail("need exactly one equation per dependent variable")
    c.geometry === :walled && (s.conditions = read_walls(c, boundarymap))
    c.time === nothing &&
        return SpectralEquationMap(Dict{Any,Int}(eq => i for (i, eq) in enumerate(equations)), c.calls)

    per_equation = [time_orders!(zeros(Int, length(c.calls)), c, prepare(eq.lhs - eq.rhs, s.parameters)) for eq in equations]
    c.orders .= reduce((a, b) -> max.(a, b), per_equation)
    all(iszero, c.orders) && fail("no time derivative in the system: for a steady problem use SpectralDiscretization(Ω; ...)")
    fields = Dict{Any,Int}()
    for (eq, orders) in zip(equations, per_equation)
        top = findall(i -> orders[i] > 0 && orders[i] == c.orders[i], eachindex(orders))
        (length(top) == 1 && c.orders[top[1]] <= 2 && !(top[1] in values(fields))) || fail(
            "unsupported equation `$eq`: each equation must determine `Dt(u)` or `Dt(Dt(u))` of its own variable (no mass matrices or constraints)")
        fields[eq] = top[1]
    end
    n = length(c.calls)
    for i in findall(==(2), c.orders)
        c.velocity[i] = (n += 1)
    end
    return SpectralEquationMap(fields, c.calls)
end

# Parameter values are the one thing `VariableMap` does not carry: take them here,
# the last hook before the equations that receives the `PDESystem`.
function PDEBase.construct_differential_discretizer(pdesys, s::SpectralSpace, disc::SpectralDiscretization, orders)
    values = parameter_values(pdesys)
    # An exponent decides how a power is evaluated and dealiased, so it stays a number.
    fixed = Set{Any}()
    foreach(eq -> exponent_variables!(fixed, unwrap(eq.lhs - eq.rhs)), [pdesys.eqs isa Equation ? [pdesys.eqs] : pdesys.eqs; pdesys.bcs])
    # The coefficients of a wall condition fix the modes.
    s.conditions === nothing || foreach(((α, β),) -> union!(fixed, Symbolics.get_variables(α), Symbolics.get_variables(β)), s.conditions[2])
    for entry in (pdesys.ps isa AbstractVector ? pdesys.ps : [])
        name = unwrap(entry isa Pair ? entry.first : entry)
        value = haskey(values, name) ? number(values[name]) : nothing
        (value isa Real && !(name in fixed)) || continue
        push!(s.compiler.parameters, name)
        push!(s.defaults, value)
        delete!(values, name)
    end
    merge!(s.parameters, values)
    s.conditions === nothing || (s.compiler.walls = Walls(s.compiler, s.conditions..., s.parameters))
    return nothing
end

function exponent_variables!(found, ex)
    iscall(ex) || return found
    args = arguments(ex)
    operation(ex) === (^) && foreach(v -> push!(found, v), Symbolics.get_variables(args[2]))
    foreach(a -> exponent_variables!(found, unwrap(a)), args)
    return found
end

struct SpectralState <: PDEBase.AbstractDiscretizationState
    exact::Dict{Tuple{Int,Int},Dict{Monomial,Any}}
    remainder::Dict{Int,Num}
end

PDEBase.construct_disc_state(::SpectralDiscretization) =
    SpectralState(Dict{Tuple{Int,Int},Dict{Monomial,Any}}(), Dict{Int,Num}())

function PDEBase.discretize_equation!(state::SpectralState, pde::Equation, vareqmap::SpectralEquationMap,
        eqvar, bcmap, depvars, s::SpectralSpace, derivweights, indexmap, disc::SpectralDiscretization)
    c = s.compiler
    split = lower!(Split(), c, prepare(pde.lhs - pde.rhs, s.parameters), 1.0)
    if c.time === nothing
        steady_equation!(state, c, pde, split)
    else
        evolution_equation!(state, c, vareqmap.field[pde], pde, split)
    end
    return nothing
end

# Solves `scale * Dt^n u + rest = 0` and sorts `rest` into the state.
function evolution_equation!(state, c, i, eq, split)
    names = c.calls
    id = unit(c, 0)
    (collect(keys(split.time)) == [(i, id)] && !iszero(split.time[(i, id)])) || fail(
        "unsupported equation `$eq`: its highest time derivative must appear alone, with a constant coefficient (no mass matrices)")
    factor = -1 / split.time[(i, id)]
    row = get(c.velocity, i, i)
    haskey(c.velocity, i) && (state.exact[(i, row)] = Dict{Monomial,Any}(id => 1.0))
    pointwise_terms = Num[factor * term for term in split.pointwise]
    for ((j, m), v) in split.exact
        value = factor * v
        iszero(value) && continue
        c.geometry === :walled && check_exact(c, m, names[i])
        if c.geometry === :surface && !(m == id || m == unit(c, 1))
            m[1] > 0 && fail("unsupported operator in the equation for `$(names[i])`: a surface supports Δ once (no Δ², no ∂φΔ)")
            push!(pointwise_terms, value * apply!(c, m, j))
        else
            add!(get!(() -> Dict{Monomial,Any}(), state.exact, (row, j)), m, value)
        end
    end
    isempty(pointwise_terms) || (state.remainder[row] = sum(pointwise_terms; init = Num(0)))
    return nothing
end

# `Σ 𝓛u + g = 0` for a single unknown.
function steady_equation!(state, c, eq, split)
    fields = unique(first(k) for (k, v) in split.exact if !iszero(v))
    (length(fields) == 1 && !haskey(state.remainder, fields[1])) ||
        fail("unsupported steady equation `$eq`: each needs its own single unknown (coupled steady systems are not supported)")
    i = fields[1]
    isempty(c.primitives) ||
        fail("unsupported steady equation `$eq`: the unknown may only appear linearly with constant coefficients")
    operator = Dict{Monomial,Any}(m => v for ((_, m), v) in split.exact if !iszero(v))
    c.geometry !== :surface || keys(operator) == Set((unit(c, 1),)) ||
        fail("unsupported steady equation `$eq`: on a surface only `a Δ(u) ~ f` can be solved")
    state.exact[(i, i)] = operator
    state.remainder[i] = sum(split.pointwise; init = Num(0))
    return nothing
end

# Symbolic initial values by state index; the grid does not exist yet.
function PDEBase.generate_ic_defaults(ics, s::SpectralSpace, disc::SpectralDiscretization)
    c = s.compiler
    c.time === nothing && return Dict{Int,Num}()
    out = Dict{Int,Num}()
    for ic in ics
        i, order = field_index(c, unwrap(ic.u)), ic.order
        lhs = unwrap(ic.eq.lhs)
        order == 1 && iscall(lhs) && operation(lhs) isa Differential && (lhs = unwrap(arguments(lhs)[1]))
        (order <= 1 && field_index(c, lhs) == i) ||
            fail("unsupported initial condition `$(ic.eq)`: write `u(t0, x...) ~ f(x...)` or `Dt(u(t0, x...)) ~ g(x...)`")
        order == 1 && !haskey(c.velocity, i) && fail("`$(ic.eq)`: an initial time derivative only belongs to a second-order equation")
        index = order == 0 ? i : c.velocity[i]
        haskey(out, index) && fail("two initial conditions for the same quantity: `$(ic.eq)`")
        rhs = prepare(ic.eq.rhs, s.parameters)
        for v in Symbolics.get_variables(rhs)
            any(x -> isequal(x, v), c.coordinates) || isparameter(c, v) || fail("initial condition `$(ic.eq)` may depend on the coordinates only, not on `$v`")
        end
        out[index] = Num(rhs)
    end
    for (i, call) in enumerate(c.calls)
        haskey(out, i) || fail("missing initial condition for `$call`")
        haskey(c.velocity, i) && !haskey(out, c.velocity[i]) && fail("missing initial condition for the time derivative of `$call`")
    end
    return out
end

function PDEBase.generate_metadata(s::SpectralSpace, disc::SpectralDiscretization, pdesys, boundarymap, complexmap, u0 = [])
    complexmap === nothing || fail("complex equations are not supported")
    return SpectralMetadata{Val(s.compiler.time !== nothing)}(disc, pdesys)
end

# The "system" of this discretizer is a `SpectralSystem`, not an MTK `System`.
function PDEBase.generate_system(state::SpectralState, s::SpectralSpace, u0, tspan, metadata::SpectralMetadata,
        disc::SpectralDiscretization; checks = true)
    c = s.compiler
    span = tspan === nothing ? nothing : (Float64(tspan[1]), Float64(tspan[2]))
    c.geometry === :torus && foreach(op -> fold_laplacian!(op, c.dimension), values(state.exact))
    names = Any[c.calls; [unwrap(Differential(c.time)(Num(c.calls[i]))) for i in sort!(collect(keys(c.velocity)))]]
    return SpectralSystem(c, names, state.exact, state.remainder, u0, s.defaults, span, metadata), span
end

# PDEBase's `discretize` for this family would run `mtkcompile` on the system.
"""
    discretize(pdesys, disc::SpectralDiscretization) -> SpectralPDEProblem
"""
SciMLBase.discretize(pdesys::PDESystem, disc::SpectralDiscretization; checks = true) =
    SpectralPDEProblem(first(SciMLBase.symbolic_discretize(pdesys, disc; checks)))
