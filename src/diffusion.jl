# Second-order terms that are left to the explicit part: whether there are any, and how large they are
# next to the implicit part.

spatial_order(m::Monomial) = 2m[1] + sum(Base.tail(m))

# Order of each primitive as a derivative of the fields, counting what it is applied to.
function derivative_orders(c::Compiler)
    orders = Dict{Any,Int}()
    for (p, s) in c.primitives
        own = p.kind === :multiplier ? spatial_order(p.monomial) : p.kind === :surface_laplacian ? 2 : 1
        inner = (get(orders, v, 0) for ex in expressions(p.source) for v in Symbolics.get_variables(ex))
        orders[unwrap(s)] = own + maximum(inner; init = 0)
    end
    return orders
end

has_explicit_diffusion(c::Compiler) = any(>=(2), values(derivative_orders(c)))

# The explicit part of the diffusion coefficient of field `i` in its own equation, for each direction.
# `nothing` if there is none, or if it is not a function of position and parameters alone.
function explicit_diffusion(sys, i)
    c = sys.compiler
    haskey(sys.pointwise, i) && !haskey(c.velocity, i) || return nothing
    any(m -> spatial_order(m) > 2, keys(get(sys.exact, (i, i), Dict{Monomial,Any}()))) && return nothing
    slope(ex, s) = Num(Symbolics.expand_derivatives(Differential(unwrap(s))(Num(ex))))
    orders = derivative_orders(c)
    k = zeros(Num, c.geometry in (:torus, :walled) ? c.dimension : 1)
    for (p, s) in c.primitives
        orders[unwrap(s)] >= 2 || continue
        factor = slope(sys.pointwise[i], s)
        iszero_symbolic(factor) && continue
        orders[unwrap(s)] == 2 || return nothing
        if p.source isa Flux
            for (q, gradient) in c.primitives, (d, component) in enumerate(p.source.components)
                q.kind === :grad && q.source == i || continue
                part = slope(component, gradient)
                iszero_symbolic(part) && continue
                q.component == d || return nothing
                k[d] += factor * part
            end
            continue
        end
        if p.source isa Auxiliary
            field = findfirst(((q, _),) -> q.kind === :multiplier && isidentity(q.monomial) && q.source == i, c.primitives)
            field === nothing && continue
            factor *= slope(p.source.expression, c.primitives[field].second)
        elseif p.source != i
            continue
        end
        if p.kind === :surface_laplacian || p.kind === :multiplier && p.monomial[1] == 1
            k .+= factor
        elseif c.geometry === :torus && p.kind === :multiplier && 2 in p.monomial
            k[findfirst(==(2), p.monomial)-1] += factor
        else
            return nothing
        end
    end
    all(iszero_symbolic, k) && return nothing
    known = [c.coordinates; c.parameters]
    all(v -> any(x -> isequal(x, v), known), Iterators.flatten(Symbolics.get_variables.(k))) || return nothing
    return k
end

# The implicit part of the diffusion coefficient over the largest value of the whole, the least of all
# fields and directions; `nothing` where `explicit_diffusion` does not know the coefficient.
function implicit_fraction(prob)
    c, S = prob.template.system.compiler, prob.surface
    fractions = Float64[]
    for (i, kernels) in prob.template.diffusion, (d, kernel) in enumerate(kernels)
        operator = get(prob.exact, (i, i), Dict{Monomial,Float64}())
        implicit = get(operator, unit(c, 1), 0.0) + (c.geometry === :torus ? get(operator, bump(unit(c, 0), d + 1, 2), 0.0) : 0.0)
        whole = implicit .+ on_grid(prob.plan, kernel, prob.p)
        if S !== nothing
            # the core takes `reference_coefficient(S)` times the model Laplacian as the implicit part
            i11, i12, i22 = S.inverse_metric
            whole = whole .* ((i11 .+ i22) ./ 2 .+ sqrt.(((i11 .- i22) ./ 2) .^ 2 .+ i12 .^ 2))
            implicit *= reference_coefficient(S)
        end
        largest = maximum(whole)
        largest > 0 && push!(fractions, implicit / largest)
    end
    return isempty(fractions) ? nothing : minimum(fractions)
end
