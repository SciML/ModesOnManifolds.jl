# Closed domains a PDESystem binds coordinates to, as in `(x, y) ∈ Ω`.

abstract type ClosedDomain <: DomainSets.Domain{Vector{Float64}} end

"""
    FlatTorus(Lx[, Ly, ...])
    FlatTorus(lattice::Matrix)

Periodic box of any dimension (or, from a matrix of basis vectors in its columns, a skew torus).
The coordinates bound to it are Cartesian.
"""
struct FlatTorus <: ClosedDomain
    lattice::Matrix{Float64}
    FlatTorus(lattice::AbstractMatrix) = new(lattice)
end
FlatTorus(lengths::Real...) =
    FlatTorus([i == j ? Float64(lengths[i]) : 0.0 for i in eachindex(lengths), j in eachindex(lengths)])

"""
    RoundSphere(n = 2)

The unit sphere `S^n`. On the 2-sphere bind `(θ, φ)` (colatitude, longitude) or
`(x, y, z)`; in general the `n` angles `(θ1, ..., θ_{n-1}, φ)` or the `n + 1`
Cartesian coordinates `(x1, ..., x_{n+1})` of R^(n+1), with `x_{n+1} = cos θ1`
(no derivatives with respect to these).
"""
struct RoundSphere <: ClosedDomain
    n::Int
    function RoundSphere(n::Integer = 2)
        n >= 2 || throw(ArgumentError("the sphere dimension must be at least 2; S^1 is FlatTorus(2π)"))
        return new(n)
    end
end

"""
    CurvedSurface(embedding; model = RoundSphere())

The surface `embedding(plan) -> (X, Y, Z)`, a smooth image of `model` (the sphere
or a 2-torus) in R^3 sampled on the grid of `plan`, e.g.
`CurvedSurface(p -> radial_embedding(p, r))`. `Δ` and `∇` are those of the
surface metric. Bind `(θ, φ)` of the model or the ambient `(x, y, z)`.
"""
struct CurvedSurface{E,M<:Union{FlatTorus,RoundSphere}} <: ClosedDomain
    embedding::E
    model::M
end
function CurvedSurface(embedding; model = RoundSphere())
    model isa RoundSphere && model.n != 2 && throw(ArgumentError("a CurvedSurface is a surface: its model is the 2-sphere or a 2-torus"))
    return CurvedSurface(embedding, model)
end

model_of(domain) = domain
model_of(domain::CurvedSurface) = domain.model

# PDEBase reads the bounds of any domain that a single coordinate is paired with.
function period(d::FlatTorus)
    size(d.lattice) == (1, 1) || throw(ArgumentError("bind all coordinates of a torus in one pairing, e.g. (x, y) ∈ Ω"))
    return d.lattice[1]
end
DomainSets.infimum(d::FlatTorus) = (period(d); 0.0)
DomainSets.supremum(d::FlatTorus) = period(d)

Base.:(==)(a::FlatTorus, b::FlatTorus) = a.lattice == b.lattice
Base.hash(a::FlatTorus, h::UInt) = hash(a.lattice, hash(FlatTorus, h))
