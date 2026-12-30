# Coordinate-free operators. `Δ(a)` is the Laplace–Beltrami operator of the
# domain; `∇(a) ⋅ ∇(b)` and `div(c * ∇(a))` are rewritten to scalar terms.

@register_symbolic Δ(a)
@register_symbolic graddot(a, b)

struct Grad{C,A}
    coefficient::C
    argument::A
end

"`∇(a)`: only meaningful in `∇(a) ⋅ ∇(b)`, `c * ∇(a)` and `div` of these."
∇(a) = Grad(true, a)

LinearAlgebra.dot(a::Grad, b::Grad) = a.coefficient * b.coefficient * graddot(a.argument, b.argument)
Base.:*(c::Number, g::Grad) = Grad(c * g.coefficient, g.argument)
Base.:*(g::Grad, c::Number) = c * g
Base.:-(g::Grad) = -1 * g

# div(c ∇a) = c Δa + ∇c ⋅ ∇a
function Base.div(g::Grad)
    c, a = g.coefficient, g.argument
    c isa Num || return c * Δ(a)
    return c * Δ(a) + graddot(c, a)
end
