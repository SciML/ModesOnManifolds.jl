# Domains a PDESystem binds coordinates to, as in `(x, y) ∈ Ω`.

abstract type SpatialDomain <: DomainSets.Domain{Vector{Float64}} end
abstract type ClosedDomain <: SpatialDomain end      # without a boundary
abstract type WalledDomain <: SpatialDomain end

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

# Walled domains. `coordinates` is `:auto` (recognise the variables by name), `:polar` or
# `:cartesian`: both tuples have the same length, so the wrong one would not show.

function check_choice(coordinates)
    coordinates in (:auto, :polar, :cartesian) ||
        throw(ArgumentError("coordinates must be :auto, :polar or :cartesian"))
    return coordinates
end

"""
    SolidBall(d = 3; coordinates = :auto)

The unit ball in `R^d`, `d >= 3`, with the face `:wall`. Bind `(θ, φ, r)`, for `d > 3`
`(θ1, ..., θ_{d-2}, φ, r)`, with the angles of `RoundSphere(d - 1)`, or the Cartesian
`(x, y, z)`, `(x1, ..., xd)`. Variables with other names need `coordinates = :polar` or
`:cartesian`.
"""
struct SolidBall <: WalledDomain
    d::Int
    coordinates::Symbol
end
function SolidBall(d::Integer = 3; coordinates = :auto)
    d >= 3 || throw(ArgumentError("the ball dimension must be at least 3"))
    return SolidBall(d, check_choice(coordinates))
end

"""
    SolidCylinder(radius, height; periodic = false, coordinates = :auto)

Solid cylinder `r <= radius`, `0 <= z <= height`, with the faces `:side`, `:base` (`z = 0`) and
`:top`. With `periodic = true` the ends are joined and only `:side` is left. Bind `(r, z, θ)` or
`(x, y, z)`; for `coordinates` see `SolidBall`.
"""
struct SolidCylinder <: WalledDomain
    radius::Float64
    height::Float64
    periodic::Bool
    coordinates::Symbol
end
function SolidCylinder(radius::Real, height::Real; periodic = false, coordinates = :auto)
    radius > 0 && height > 0 || throw(ArgumentError("radius and height must be positive"))
    return SolidCylinder(radius, height, periodic, check_choice(coordinates))
end

"""
    SolidTorus(major_radius, radius; coordinates = :auto)

Solid ring: a disc of `radius` whose centre runs round a circle of `major_radius` in the plane
`z = 0`. Its face is `:side`. Bind `(r, θ, φ)`, the minor radius, the poloidal angle from the
outward direction and the toroidal angle, or `(x, y, z)`; for `coordinates` see `SolidBall`.
"""
struct SolidTorus <: WalledDomain
    major_radius::Float64
    radius::Float64
    coordinates::Symbol
end
function SolidTorus(major_radius::Real, radius::Real; coordinates = :auto)
    0 < radius < major_radius || throw(ArgumentError("need 0 < radius < major_radius"))
    return SolidTorus(major_radius, radius, check_choice(coordinates))
end

"""
    Annulus(r1, r2; coordinates = :auto)

`r1 <= r <= r2` in the plane, with the faces `:inner` and `:outer`. Bind `(r, θ)` or `(x, y)`; for
`coordinates` see `SolidBall`.
"""
struct Annulus <: WalledDomain
    r1::Float64
    r2::Float64
    coordinates::Symbol
end
function Annulus(r1::Real, r2::Real; coordinates = :auto)
    0 < r1 < r2 || throw(ArgumentError("need 0 < r1 < r2"))
    return Annulus(r1, r2, check_choice(coordinates))
end

# The core domain, without walls set, and one at a token resolution to ask for its coordinates.
function core_domain(Ω::SolidBall, resolution; oversample = 1)
    (; L) = resolution
    degree = get(resolution, :degree, L)
    return Ω.d == 3 ? BallDomain(L; degree, oversample) : HyperballDomain(Ω.d, L; degree, oversample)
end
core_domain(Ω::SolidCylinder, (; M, N, J); oversample = 1) =
    CylinderDomain(M, N, J; Ω.radius, Ω.height, Ω.periodic, oversample)
core_domain(Ω::SolidTorus, (; N, K); oversample = 1) = SolidTorusDomain(N, K; Ω.major_radius, Ω.radius, oversample)
core_domain(Ω::Annulus, (; M, N); oversample = 1) = AnnulusDomain(M, N; Ω.r1, Ω.r2, oversample)
coarse(::SolidBall) = (; L = 2)
coarse(::SolidCylinder) = (; M = 1, N = 2, J = 2)
coarse(::SolidTorus) = (; N = 2, K = 1)
coarse(::Annulus) = (; M = 1, N = 2)

polar_names(Ω::WalledDomain) = keys(coordinates(core_domain(Ω, coarse(Ω))))
cartesian_names(Ω::SolidBall) = Ω.d == 3 ? (:x, :y, :z) : ntuple(j -> Symbol(:x, j), Ω.d)
cartesian_names(::Union{SolidCylinder,SolidTorus}) = (:x, :y, :z)
cartesian_names(::Annulus) = (:x, :y)

# `x[1]` counts as `x1`, `theta` as `θ`.
coordinate_name(x) = Symbol(replace(string(x), r"\[(\d+)\]" => s"\1", "theta" => "θ", "phi" => "φ"))

function iscartesian(Ω::WalledDomain, variables)
    polar, cartesian = polar_names(Ω), cartesian_names(Ω)
    options = "`($(join(polar, ", ")))` or `($(join(cartesian, ", ")))`"
    length(variables) == length(polar) || fail("bind $options to this $(nameof(typeof(Ω))), got $(length(variables)) coordinates")
    Ω.coordinates === :auto || return Ω.coordinates === :cartesian
    names = Tuple(map(coordinate_name, variables))
    names == polar && return false
    names == cartesian && return true
    fail("bind $options to this $(nameof(typeof(Ω))), in this order, got `($(join(variables, ", ")))`; for other names " *
        "say which is meant, e.g. $(nameof(typeof(Ω)))(...; coordinates = :polar)")
end

# (index of the coordinate, its value, face, sign of its axis along the outward normal)
wall_ends(Ω::SolidBall) = ((Ω.d, 1.0, :wall, 1),)
wall_ends(Ω::SolidCylinder) = Ω.periodic ? ((1, Ω.radius, :side, 1),) :
    ((1, Ω.radius, :side, 1), (2, 0.0, :base, -1), (2, Ω.height, :top, 1))
wall_ends(Ω::SolidTorus) = ((1, Ω.radius, :side, 1),)
wall_ends(Ω::Annulus) = ((1, Ω.r1, :inner, -1), (1, Ω.r2, :outer, 1))

face_names(Ω::WalledDomain) = map(e -> e[3], wall_ends(Ω))
PDEBase.boundarypieces(Ω::WalledDomain) = [BoundaryPiece(Ω, name) for name in face_names(Ω)]

# The coordinate whose derivative is diagonal in the modes.
symmetry_index(Ω::WalledDomain) = findfirst(==(Ω isa Union{SolidBall,SolidTorus} ? :φ : :θ), polar_names(Ω))

# `∂u/∂q_j` is `scale` times the entry `component` of the core's `gradient`.
function frame_entry(Ω::WalledDomain, q, j)
    component, scale = values(frame(core_domain(Ω, coarse(Ω))))[j]
    return component, Num(scale(q...))
end

# Keywords of the resolution, required and optional.
resolution_names(Ω) = model_of(Ω) isa RoundSphere ? ((:L,), ()) : ((:n,), ())
resolution_names(::SolidBall) = ((:L,), (:degree,))
resolution_names(::SolidCylinder) = ((:M, :N, :J), ())
resolution_names(::SolidTorus) = ((:N, :K), ())
resolution_names(::Annulus) = ((:M, :N), ())
