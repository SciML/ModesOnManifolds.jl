# Sorts every term of a right-hand side into
#   exact:     constant × (operator monomial) × one field, or
#   pointwise: everything else, a scalar expression in placeholders that stand
#              for grid values of fields, their derivatives and intermediates.

# Operator monomial: powers of (Δ, ∂1, ..., ∂d) on a d-torus, of (Δ, ∂φ) on a sphere of
# any dimension. The length is that of the problem, see `unit`. Monomials are gone once
# the kernels are built, so their length need not be known to the compiler.
const Monomial = Tuple{Int,Vararg{Int}}
isidentity(m::Monomial) = all(iszero, m)
bump(m::Monomial, i, n = 1) = Base.setindex(m, m[i] + n, i)    # throws if there is no slot `i`

unwrap(x) = Symbolics.unwrap(x)

# The value of an expression without variables, else `nothing`.
function number(ex)
    v = SymbolicUtils.unwrap_const(unwrap(ex))
    v isa Number && return v
    (iscall(v) && operation(v) isa Function && !(operation(v) in OPERATORS)) || return nothing
    args = map(number, arguments(v))
    return any(isnothing, args) ? nothing : operation(v)(args...)
end

# `ex` as a coefficient if it has no field and no coordinate in it: a number, or
# an expression in the live parameters.
function constant(c, ex)
    v = number(ex)
    v === nothing || return v
    ex = unwrap(ex)
    isparameter(c, ex) && return Num(ex)
    iscall(ex) || return nothing
    op = operation(ex)
    (op isa Function && !(op isa SymbolicUtils.Operator) && !(op in OPERATORS)) || return nothing
    args = map(a -> constant(c, a), arguments(ex))
    return any(isnothing, args) ? nothing : Num(op(args...))
end

isparameter(c, ex) = any(q -> isequal(q, ex), c.parameters)

symbolic(x) = x isa Num ? x : Num(Float64(x))

# A grid quantity: a field (`source::Int`) or an intermediate, under an operator.
struct Primitive
    kind::Symbol          # :multiplier, :grad, :surface_laplacian, :surface_grad, :divergence
    monomial::Monomial
    component::Int
    source::Any           # field index, Auxiliary, or Flux for :divergence
end

struct Auxiliary
    expression::Num
end
Base.:(==)(a::Auxiliary, b::Auxiliary) = isequal(a.expression, b.expression)

struct Flux
    components::Vector{Num}      # in the frame of the core's `gradient`
end
Base.:(==)(a::Flux, b::Flux) = isequal(a.components, b.components)

expressions(::Int) = Num[]
expressions(a::Auxiliary) = [a.expression]
expressions(a::Flux) = a.components

mutable struct Compiler
    geometry::Symbol                 # :torus, :sphere, :surface, :walled
    domain::Any
    periodic::Bool                   # the model domain is a torus
    dimension::Int
    symmetry::Int                    # index of φ on a sphere; of the coordinate with a diagonal derivative
    time::Any
    coordinates::Vector{Any}
    operations::Vector{Any}          # operation of each dependent variable
    calls::Vector{Any}               # the dependent variables as written
    orders::Vector{Int}              # time order of each field, 0 in a steady system
    velocity::Dict{Int,Int}          # field -> state index of its time derivative
    parameters::Vector{Any}          # kept symbolic, so that `remake` can change them
    primitives::Vector{Pair{Primitive,Num}}   # in a valid evaluation order
    walls::Any                       # `Walls` once the conditions are read
end

fail(message) = throw(ArgumentError(message))

# The monomial of a single operator: 1 is Δ, j + 1 is ∂j, 0 the identity.
unit(c::Compiler, i) = ntuple(k -> Int(k == i), c.periodic ? 1 + c.dimension : 2)

function placeholder!(c::Compiler, prim::Primitive)
    for (p, s) in c.primitives
        p.kind == prim.kind && p.monomial == prim.monomial && p.component == prim.component &&
            p.source == prim.source && return s
    end
    # `#` keeps the name apart from ordinary identifiers. Not `gensym`: equal problems
    # must give equal expressions, or their kernels are compiled again.
    symbol = Num(SymbolicUtils.Sym{SymbolicUtils.SymReal}(Symbol("#q", length(c.primitives) + 1); type = Real))
    push!(c.primitives, prim => symbol)
    return symbol
end

value!(c, i::Int) = placeholder!(c, Primitive(:multiplier, unit(c, 0), 0, i))

field_index(c, ex) = iscall(ex) ? findfirst(op -> isequal(op, operation(ex)), c.operations) : nothing

function check_field(c, ex, i)
    isequal(arguments(ex), arguments(c.calls[i])) ||
        fail("unsupported term `$ex`: a field may only appear as `$(c.calls[i])` (no shifted or fixed arguments)")
    return i
end

coordinate_index(c, x) = findfirst(y -> isequal(x, y), c.coordinates)

struct Split
    exact::Dict{Tuple{Int,Monomial},Any}
    pointwise::Vector{Num}
    time::Dict{Tuple{Int,Monomial},Any}   # highest time derivatives, to be solved for
end
Split() = Split(Dict{Tuple{Int,Monomial},Any}(), Num[], Dict{Tuple{Int,Monomial},Any}())

add!(terms, key, v) = (terms[key] = get(terms, key, 0.0) + v)

# Adds `factor * monomial(ex)` to `s`, distributing over sums and constants.
function lower!(s::Split, c::Compiler, ex, factor, m::Monomial = unit(c, 0))
    ex = unwrap(ex)
    v = constant(c, ex)
    if v !== nothing
        v isa Real || fail("unsupported term `$v`: only real coefficients")
        isidentity(m) && !iszero(factor * v) && push!(s.pointwise, symbolic(factor * v))
        return s
    end
    i = field_index(c, ex)
    if i !== nothing
        check_field(c, ex, i)
        add!(s.exact, (i, m), factor)
        return s
    end
    if c.geometry === :walled && (parts = second_order_factor(ex)) !== nothing && (isidentity(m) || !islinear(c, ex))
        isidentity(m) || fail("unsupported term `$ex` inside another derivative on a domain with walls")
        return lower_flux!(s, c, parts..., factor)
    end
    if iscall(ex)
        op, args = operation(ex), arguments(ex)
        if op === (+)
            foreach(a -> lower!(s, c, a, factor, m), args)
            return s
        elseif op === (*)
            constants = map(a -> constant(c, a), args)
            rest = args[findall(isnothing, constants)]
            if length(rest) == 1
                return lower!(s, c, rest[1], factor * prod(filter(!isnothing, constants); init = 1.0), m)
            end
        elseif op === (/) && constant(c, args[2]) !== nothing
            return lower!(s, c, args[1], factor / constant(c, args[2]), m)
        elseif op === Δ
            return lower!(s, c, args[1], factor, bump(m, 1))
        elseif op === divgrad
            k, a = Num(args[1]), Num(args[2])
            constant(c, k) === nothing || return lower!(s, c, k * Δ(a), factor, m)
            return lower!(s, c, Symbolics.expand(k * Δ(a)) + graddot(k, a), factor, m)
        elseif op isa Differential
            return differentiate!(s, c, ex, op, args[1], factor, m)
        end
    end
    if isidentity(m)
        push!(s.pointwise, factor * pointwise(c, ex))
    else
        # An operator on something nonlinear: evaluate it, transform, then apply.
        push!(s.pointwise, factor * apply!(c, m, Auxiliary(pointwise(c, ex))))
    end
    return s
end

function differentiate!(s, c, ex, op, arg, factor, m)
    x, order = op.x, op.order
    if c.time !== nothing && isequal(x, c.time)
        a = unwrap(arg)
        i = field_index(c, a)
        i === nothing && fail("unsupported term `$ex`: time derivatives must be taken of a single dependent variable")
        check_field(c, a, i)
        if order == c.orders[i]
            add!(s.time, (i, m), factor)
        elseif order == 1 && haskey(c.velocity, i)
            add!(s.exact, (c.velocity[i], m), factor)
        else
            fail("unsupported time derivative `$ex`")
        end
        return s
    end
    j = coordinate_index(c, x)
    j === nothing && fail("unsupported term `$ex`: `$x` is not a coordinate of the system")
    c.geometry === :walled && return differentiate_walled!(s, c, ex, j, order, arg, factor, m)
    c.geometry === :torus || length(c.coordinates) == c.dimension ||
        fail("unsupported term `$ex`: derivatives with respect to ambient coordinates are not defined on the surface; use Δ, ∇ and div, or bind the model coordinates")
    c.periodic && return lower!(s, c, arg, factor, bump(m, j + 1, order))
    j == c.symmetry && return lower!(s, c, arg, factor, bump(m, 2, order))
    (order == 1 && isidentity(m)) ||
        fail("unsupported term `$ex`: only a single first derivative in a polar angle is available; write second derivatives with Δ")
    # the gradient is in the orthonormal frame: ∂θj is its component times sin θ1 ⋯ sin θj-1
    derivative = placeholder!(c, Primitive(:grad, unit(c, 0), j, source!(c, arg)))
    scale = prod((sin(Num(c.coordinates[i])) for i in 1:j-1); init = Num(1))
    push!(s.pointwise, factor * scale * derivative)
    return s
end

# Field index if `ex` is a field, else an intermediate grid quantity.
function source!(c, ex)
    ex = unwrap(ex)
    i = field_index(c, ex)
    i === nothing && return Auxiliary(pointwise(c, ex))
    return check_field(c, ex, i)
end

# Placeholder for the operator monomial `m` applied to `source`.
function apply!(c::Compiler, m::Monomial, source)
    isidentity(m) && return source isa Int ? value!(c, source) : source.expression
    c.geometry === :walled && return apply_walled!(c, m, source)
    if c.geometry === :surface && m[1] > 0
        m == unit(c, 1) || fail("unsupported operator on a surface: only a single Δ (no Δ², no ∂φΔ)")
        return placeholder!(c, Primitive(:surface_laplacian, m, 0, source))
    end
    return placeholder!(c, Primitive(:multiplier, m, 0, source))
end

function realise(c::Compiler, s::Split)
    isempty(s.time) || fail("unsupported term: the highest time derivative of a field must appear linearly, outside any nonlinearity")
    out = Num(0)
    for ((i, m), v) in sort!(collect(s.exact); by = first)
        out += v * apply!(c, m, i)
    end
    return out + sum(s.pointwise; init = Num(0))
end

# `ex` as a scalar expression in placeholders, coordinates and time.
function pointwise(c::Compiler, ex)
    ex = unwrap(ex)
    v = number(ex)
    v === nothing || return Num(Float64(v))
    i = field_index(c, ex)
    i === nothing || return value!(c, check_field(c, ex, i))
    # before `iscall`: an entry of an array variable, `x[1]`, is a call
    (isparameter(c, ex) || coordinate_index(c, ex) !== nothing || isequal(ex, c.time)) && return Num(ex)
    if !iscall(ex)
        fail("`$ex` has no value: give every parameter a default, e.g. `[$ex => 1.0]`")
    end
    op, args = operation(ex), arguments(ex)
    (op === Δ || op === divgrad || op isa Differential) && return realise(c, lower!(Split(), c, ex, 1.0))
    op === graddot && return gradient_product(c, args[1], args[2])
    op isa Function || fail("unsupported term `$ex`")
    if op === (^)
        # An integer exponent must stay one: `u^2.0` is a call to `pow`.
        n = number(args[2])
        n !== nothing && isinteger(n) && return pointwise(c, args[1])^Int(n)
    end
    return Num(op(map(a -> pointwise(c, a), args)...))
end

function gradient_product(c::Compiler, a, b)
    # The gradient of a constant vanishes.
    (constant(c, a) === nothing && constant(c, b) === nothing) || return Num(0)
    c.geometry === :walled && return sum(gradient_components(c, a) .* gradient_components(c, b))
    u, v = source!(c, a), source!(c, b)
    if c.geometry === :torus
        return sum(apply!(c, unit(c, j + 1), u) * apply!(c, unit(c, j + 1), v) for j in 1:c.dimension)
    end
    kind, n = c.geometry === :sphere ? (:grad, c.dimension) : (:surface_grad, 3)
    component(s, k) = placeholder!(c, Primitive(kind, unit(c, 0), k, s))
    return sum(component(u, k) * component(v, k) for k in 1:n)
end

# Polynomial degree in the grid quantities, `nothing` if not polynomial. A factor
# that varies in space counts as one degree: it widens the spectrum like a field.
function degree(ex, fields, coordinates)
    ex = unwrap(ex)
    number(ex) === nothing || return 0
    any(q -> isequal(q, ex), fields) && return 1
    any(x -> isequal(x, ex), coordinates) && return 1
    iscall(ex) || return 0
    op, args = operation(ex), arguments(ex)
    degrees = map(a -> degree(a, fields, coordinates), args)
    if !any(a -> depends(a, fields), args)
        return any(d -> d != 0, degrees) ? 1 : 0
    end
    any(isnothing, degrees) && return nothing
    op === (+) && return maximum(degrees)
    op === (*) && return sum(degrees)
    op === (/) && !depends(args[2], fields) && return degrees[1] + degrees[2]
    if op === (^)
        n = number(args[2])
        n !== nothing && isinteger(n) && n >= 0 && return Int(n) * degrees[1]
    end
    return nothing
end

depends(ex, variables) = any(v -> any(q -> isequal(q, v), variables), Symbolics.get_variables(ex))
