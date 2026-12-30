# Domains with walls: reading the conditions, and lowering second-order terms weakly.
#
# The modes meet homogeneous wall conditions, so their Laplacian is exact for `κ Δ(u)` only, with a
# constant κ. Everything else of second order is `div F` for a flux F that is evaluated on the grid,
# and enters through `-∫F ⋅ ∇φ + ∮(F ⋅ n)φ`, which needs nothing of F at the wall.

# --- Conditions

"""
    Walls

The conditions `∂u/∂n + h u = g` (`u = g` for `h = Inf`) on every face. `data[i, k]` is `g` for state
`i` on `faces[k]`.
"""
struct Walls
    faces::Vector{Symbol}
    h::Vector{Float64}
    data::Matrix{Num}
end
isfixed(w::Walls, i) = any(k -> isinf(w.h[k]) && !iszero_symbolic(w.data[i, k]), eachindex(w.faces))
homogeneous(w::Walls) = all(iszero_symbolic, w.data)
iszero_symbolic(x) = (v = number(x); v !== nothing && iszero(v))
wall_coefficients(w::Walls) = NamedTuple{Tuple(w.faces)}(Tuple(w.h))

spatial_pairing(pdesys) = only(p for p in pdesys.domain if p.domain isa SpatialDomain)
bound_variables(pairing) = (x = unwrap(pairing.variables); iscall(x) && operation(x) === tuple ? arguments(x) : [x])

# Conditions on the ends of a coordinate, `u(t, 1.0, θ)` and `Dr(u(t, 1.0, θ))`, in terms of faces.
function PDEBase.lower_boundaries(pdesys::PDESystem, disc::SpectralDiscretization{<:WalledDomain})
    Ω = disc.domain
    variables = bound_variables(spatial_pairing(pdesys))
    iscartesian(Ω, variables) && return pdesys
    declared = Dict{Any,Any}(operation(unwrap(u)) => arguments(unwrap(u)) for u in pdesys.dvs)
    faces = Dict(e[3] => BoundaryPiece(Ω, e[3]) for e in wall_ends(Ω))
    bcs = [on_faces(bc.lhs, declared, variables, Ω, faces) ~ on_faces(bc.rhs, declared, variables, Ω, faces) for bc in pdesys.bcs]
    return with_conditions(pdesys, bcs)
end

function with_conditions(pdesys, bcs)
    return PDESystem(pdesys.eqs, bcs, pdesys.domain, pdesys.ivs, pdesys.dvs, pdesys.ps;
        initial_conditions = pdesys.initial_conditions, systems = pdesys.systems, metadata = pdesys.metadata,
        name = nameof(pdesys))
end

# `(trace, coordinate, sign of its axis)` if `ex` is a dependent variable on an end of a coordinate.
function trace_on_end(ex, declared, variables, Ω, faces)
    iscall(ex) && haskey(declared, operation(ex)) || return nothing
    args, own = arguments(ex), declared[operation(ex)]
    length(args) == length(own) || return nothing
    fixed = findall(i -> any(v -> isequal(own[i], v), variables) && !isequal(args[i], own[i]), eachindex(own))
    length(fixed) == 1 || return nothing
    value = number(args[only(fixed)])
    value isa Real || return nothing
    j = findfirst(v -> isequal(own[only(fixed)], v), variables)
    for (coordinate, position, face, sign) in wall_ends(Ω)
        coordinate == j && isapprox(value, position; atol = 1e-12) || continue
        spatial = findall(a -> any(v -> isequal(a, v), variables), own)
        kept = [i == first(spatial) ? faces[face] : args[i] for i in eachindex(own) if i == first(spatial) || !(i in spatial)]
        return unwrap(operation(ex)(kept...)), j, sign, faces[face]
    end
    return nothing
end

function on_faces(ex, declared, variables, Ω, faces)
    ex = unwrap(ex)
    iscall(ex) || return Num(ex)
    trace = trace_on_end(ex, declared, variables, Ω, faces)
    trace === nothing || return Num(trace[1])
    op, args = operation(ex), arguments(ex)
    if op isa Differential
        trace = trace_on_end(unwrap(args[1]), declared, variables, Ω, faces)
        if trace !== nothing
            u, j, sign, Γ = trace
            isequal(op.x, variables[j]) && op.order == 1 && return sign * Num(NormalDerivative(Γ)(u))
            fail("unsupported wall condition with `$ex`: only the first derivative along `$(variables[j])` is normal to $(Γ)")
        end
        return Num(ex)
    end
    haskey(declared, op) && return Num(ex)
    return Num(op(map(a -> on_faces(a, declared, variables, Ω, faces), args)...))
end

# `(α, β, datum)` of `α ∂u/∂n + β u = datum`.
function read_condition(c, condition)
    (; u, piece, eq) = condition
    value, slope = (Num(SymbolicUtils.Sym{SymbolicUtils.SymReal}(Symbol(name); type = Real)) for name in ("#value", "#slope"))
    residual = PDEBase.substitute_traces(unwrap(eq.lhs - eq.rhs), Dict(unwrap(NormalDerivative(piece)(u)) => unwrap(slope)))
    residual = unwrap(PDEBase.substitute_traces(residual, Dict(unwrap(u) => unwrap(value))))
    try
        PDEBase.assert_no_traces(residual)
    catch e
        e isa ArgumentError || rethrow()
        fail("unsupported wall condition `$eq`: it may contain `$u` and its normal derivative only")
    end
    derivative(x) = Symbolics.expand(Symbolics.expand_derivatives(Differential(x)(Num(residual))))
    α, β = derivative(slope), derivative(value)
    for coefficient in (α, β), v in Symbolics.get_variables(coefficient)
        any(p -> isequal(p, v), (unwrap(value), unwrap(slope))) && fail("unsupported wall condition `$eq`: it must be linear in `$u`")
        (isequal(v, c.time) || coordinate_index(c, v) !== nothing) &&
            fail("unsupported wall condition `$eq`: the coefficients of `$u` and its normal derivative must be constant, since they fix the modes")
    end
    datum = -Num(Symbolics.substitute(residual, Dict(unwrap(value) => 0.0, unwrap(slope) => 0.0)))
    any(op -> occurs(op, datum), c.operations) && fail("unsupported wall condition `$eq`: the data must not contain an unknown")
    return α, β, datum
end

occurs(op, ex) = (ex = unwrap(ex); iscall(ex) && (isequal(op, operation(ex)) || any(a -> occurs(op, a), arguments(ex))))

# The conditions of every field on every face, as `(α, β, datum, equation)`.
function read_walls(c, boundarymap)
    faces = collect(Symbol, face_names(c.domain))
    return faces, [begin
        found = [b for (Γ, list) in boundarymap[op] if Γ isa BoundaryPiece && Γ.name === face for b in list]
        isempty(found) && fail("missing condition for `$(c.calls[i])` on the face :$face; " *
            "an insulated wall is `NormalDerivative(Γ)(u(t, Γ)) ~ 0` with `Γ = boundarypiece(Ω, :$face)`")
        length(found) == 1 || fail("$(length(found)) conditions for `$(c.calls[i])` on the face :$face")
        (read_condition(c, only(found))..., only(found).eq)
    end for (i, op) in enumerate(c.operations), face in faces]
end

# With the values of the parameters that are compiled in.
function Walls(c, faces, conditions, values)
    fixed(ex, eq) = (v = number(prepare(ex, values)); v isa Real && isfinite(v) ? Float64(v) :
        fail("wall condition `$eq`: the coefficient `$ex` has no value"))
    NF = length(c.calls) + length(c.velocity)
    data = fill(Num(0), NF, length(faces))
    h = map(eachindex(faces)) do k
        coefficients = map(1:length(c.calls)) do i
            α, β, datum, eq = conditions[i, k]
            α, β = fixed(α, eq), fixed(β, eq)
            α == β == 0 && fail("wall condition `$eq` does not contain `$(c.calls[i])`")
            coefficient = α == 0 ? Inf : β / α
            coefficient >= 0 || fail("wall condition `$eq`: `∂u/∂n + h u = g` needs h >= 0, got h = $coefficient")
            data[i, k] = Num(prepare(datum, values)) / (α == 0 ? β : α)
            check_data(c, data[i, k], eq)
            haskey(c.velocity, i) && (data[c.velocity[i], k] = Symbolics.expand_derivatives(Differential(c.time)(data[i, k])))
            return coefficient
        end
        allequal(coefficients) || fail("all unknowns share one set of modes, so they need the same kind of condition and the same h " *
            "on the face :$(faces[k]); got h = $(join(coefficients, ", ")) for $(join(c.calls, ", ")), where Inf is a fixed value")
        return first(coefficients)
    end
    return Walls(faces, h, data)
end

function check_data(c, datum, eq)
    for v in Symbolics.get_variables(datum)
        coordinate_index(c, v) !== nothing || isparameter(c, v) || isequal(v, c.time) ||
            fail("wall condition `$eq`: `$v` has no value; the data may depend on the coordinates, the time and parameters")
    end
end

# --- Terms

# `(k, a)` if `ex` is `div(k ∇a)` times other factors, `k` including them, and the extra factor alone.
function second_order_factor(ex)
    iscall(ex) || return nothing
    op, args = operation(ex), arguments(ex)
    op === Δ && return Num(1), Num(args[1]), Num(1)
    op === divgrad && return Num(args[1]), Num(args[2]), Num(1)
    if op === (/)
        parts = second_order_factor(unwrap(args[1]))
        return parts === nothing ? nothing : (parts[1], parts[2], parts[3] / Num(args[2]))
    end
    op === (*) || return nothing
    found = findall(f -> second_order_factor(unwrap(f)) !== nothing, args)
    length(found) == 1 || return nothing
    k, a, extra = second_order_factor(unwrap(args[only(found)]))
    others = prod(Num(f) for (i, f) in enumerate(args) if i != only(found); init = Num(1))
    return k, a, extra * others
end

sum_terms(ex) = (ex = unwrap(Symbolics.expand(ex)); iscall(ex) && operation(ex) === (+) ? collect(Any, arguments(ex)) : Any[ex])

# A sum of constant multiples of fields and of their derivatives that are diagonal in the modes.
function islinear(c, ex)
    ex = unwrap(ex)
    constant(c, ex) === nothing || return true
    field_index(c, ex) === nothing || return true
    iscall(ex) || return false
    op, args = operation(ex), arguments(ex)
    op === (+) && return all(a -> islinear(c, a), args)
    op === (/) && return constant(c, args[2]) !== nothing && islinear(c, args[1])
    op === Δ && return islinear(c, args[1])
    op === divgrad && return constant(c, args[1]) !== nothing && islinear(c, args[2])
    op isa Differential && return coordinate_index(c, op.x) == c.symmetry && islinear(c, args[1])
    op === (*) || return false
    rest = filter(a -> constant(c, a) === nothing, args)
    return length(rest) == 1 && islinear(c, only(rest))
end

# Adds `factor * extra * div(k ∇a) = factor * (div(extra k ∇a) - k ∇extra ⋅ ∇a)`.
function lower_flux!(s, c, k, a, extra, factor)
    if constant(c, extra) === nothing
        push!(s.pointwise, -factor * pointwise(c, k) * gradient_product(c, unwrap(extra), unwrap(a)))
    end
    parts(terms, test) = (sum(Num, filter(test, terms); init = Num(0)), sum(Num, filter(!test, terms); init = Num(0)))
    fixed, varying = parts(sum_terms(extra * k), x -> constant(c, x) !== nothing)
    linear, nonlinear = parts(sum_terms(a), x -> islinear(c, x))
    iszero_symbolic(fixed) || lower!(s, c, linear, factor * constant(c, fixed), unit(c, 1))
    flux = zeros(Num, c.dimension)
    for (coefficient, argument) in ((fixed, nonlinear), (varying, a))
        (iszero_symbolic(coefficient) || constant(c, argument) !== nothing) && continue
        flux .+= pointwise(c, coefficient) .* gradient_components(c, argument)
    end
    all(iszero_symbolic, flux) || push!(s.pointwise, factor * placeholder!(c, Primitive(:divergence, unit(c, 0), 0, Flux(flux))))
    return s
end

# `∇ex` on the grid by the chain rule: `Σ ∂ex/∂u_i ∇u_i` and the explicit dependence on position.
function gradient_components(c, ex)
    ex = unwrap(ex)
    stand_ins = [Num(SymbolicUtils.Sym{SymbolicUtils.SymReal}(Symbol("#u", i); type = Real)) for i in eachindex(c.calls)]
    forward = Dict{Any,Any}(call => unwrap(v) for (call, v) in zip(c.calls, stand_ins))
    backward = Dict{Any,Any}(unwrap(v) => call for (call, v) in zip(c.calls, stand_ins))
    plain = Num(Symbolics.substitute(ex, forward))
    any(op -> occurs(op, plain), (c.operations..., OPERATORS...)) &&
        fail("unsupported term: a derivative of `$ex`, which contains a derivative; write second derivatives with Δ or div")
    partial(x) = Symbolics.expand_derivatives(Differential(x)(plain))
    components = zeros(Num, c.dimension)
    for (i, v) in enumerate(stand_ins)
        slope = partial(v)
        iszero_symbolic(slope) && continue
        slope = pointwise(c, Symbolics.substitute(slope, backward))
        for k in 1:c.dimension
            components[k] += slope * field_gradient!(c, i, k)
        end
    end
    for (j, x) in enumerate(c.coordinates)
        slope = partial(Num(x))
        iszero_symbolic(slope) && continue
        iscartesian(c.domain, c.coordinates) &&
            fail("unsupported term: the gradient of `$ex`, which depends on the Cartesian coordinate `$x`; bind `($(join(polar_names(c.domain), ", ")))`")
        component, scale = frame_entry(c.domain, Num.(c.coordinates), j)
        components[component] += pointwise(c, Symbolics.substitute(slope, backward)) / scale
    end
    return components
end

field_gradient!(c, i, k) = placeholder!(c, Primitive(:grad, unit(c, 0), k, i))

function differentiate_walled!(s, c, ex, j, order, arg, factor, m)
    iscartesian(c.domain, c.coordinates) &&
        fail("unsupported term `$ex`: derivatives with respect to Cartesian coordinates are not available; use Δ, ∇ and div, or bind `($(join(polar_names(c.domain), ", ")))`")
    j == c.symmetry && (order > 1 || !isidentity(m) || islinear(c, arg)) && return lower!(s, c, arg, factor, bump(m, 2, order))
    order == 1 && isidentity(m) ||
        fail("unsupported term `$ex`: only a single first derivative in `$(c.coordinates[j])` is available; write second derivatives with Δ or div")
    component, scale = frame_entry(c.domain, Num.(c.coordinates), j)
    push!(s.pointwise, factor * scale * gradient_components(c, arg)[component])
    return s
end

function coordinate_derivative!(c, i, j)
    component, scale = frame_entry(c.domain, Num.(c.coordinates), j)
    return scale * field_gradient!(c, i, component)
end

# A multiplier in a pointwise term. The first derivative goes through the gradient, which has the lift.
function apply_walled!(c, m, source)
    source isa Int && m == unit(c, 2) && return coordinate_derivative!(c, source, c.symmetry)
    m[1] == 0 || fail("unsupported term: on a domain with walls a Laplacian must stand alone or times a coefficient, not inside a nonlinear function")
    source isa Int && !isfixed(c.walls, source) ||
        fail("unsupported term: a higher derivative in `$(c.coordinates[c.symmetry])` of a nonlinear expression, or of a field with a fixed non-zero wall value")
    return placeholder!(c, Primitive(:multiplier, m, 0, source))
end

# What the modes cannot take exactly.
function check_exact(c, m, name)
    m[1] <= 1 || fail("unsupported operator in the equation for `$name`: Δ(Δ(u)) needs a second condition on the wall")
    m[1] == 1 && m[2] > 0 && !homogeneous(c.walls) &&
        fail("unsupported operator in the equation for `$name`: a derivative of Δ with non-zero wall data")
    return nothing
end

# --- Data on the wall nodes

# `(params, t) -> (data of state 1, ...)`, each a NamedTuple by face, in arrays that are used again.
struct WallData{F<:Tuple}
    fields::F
end
(w::WallData)(q, t) = map(faces -> map(((kernel, out),) -> kernel(out, (), t, q), faces), w.fields)

wall_data(c, p) = c.geometry === :walled && !homogeneous(c.walls) ? WallData(c, p) : nothing
function WallData(c::Compiler, p)
    (; faces, data) = c.walls
    λ = laplacian_eigenvalues(p)
    entries = map(eachindex(faces)) do k
        arrays = iscartesian(c.domain, c.coordinates) ? cartesian_nodes(p, faces[k]) : wall_nodes(p, faces[k])
        symbols = [Pair{Num,Any}[Num(x) => a for (x, a) in zip(c.coordinates, arrays)]; parameter_symbols(c)]
        c.time === nothing || push!(symbols, Num(c.time) => Time())
        shape = Base.Broadcast.broadcast_shape(map(size, arrays)...)
        [iszero_symbolic(g) ? nothing : (Kernel(g, symbols), similar(λ, eltype(λ), shape)) for g in data[:, k]]
    end
    return WallData(Tuple(map(axes(data, 1)) do i
        present = [k for k in eachindex(faces) if entries[k][i] !== nothing]
        NamedTuple{Tuple(faces[present])}(Tuple(entries[k][i] for k in present))
    end))
end
