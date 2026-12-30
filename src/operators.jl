# Coordinate-free operators. `Δ(a)` is the Laplace–Beltrami operator of the
# domain; `∇(a) ⋅ ∇(b)` and `div(c * ∇(a))` become scalar terms.

@register_symbolic Δ(a)
@register_symbolic graddot(a, b)
@register_symbolic divgrad(c, a)       # div(c ∇a)

const OPERATORS = (Δ, graddot, divgrad)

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

Base.div(g::Grad) = g.coefficient isa Num ? divgrad(g.coefficient, g.argument) : g.coefficient * Δ(g.argument)
