# What a domain tells about itself: its coordinates, the frame of its gradient, and its walls.
#
# Walls. A domain has faces, each with a coefficient h that is part of its basis, and data g:
#
#     ∂u/∂n + h u = g   for finite h,        u = g   for h = Inf.
#
# With 𝓛 the operator of the plan (`laplacian_eigenvalues`), the field and its coefficients obey
#
#     u = synthesize(p, a) + wall_lift(p, g),    analyze(p, 𝓛u) = λ a + wall_load(p, g).
#
# The lift is zero for finite h. For h = Inf it is the polynomial with trace g that is L²-orthogonal
# to all modes, so ∂t of it drops out of the equation for a: data that change in time enter through
# their values alone, and `analyze(p, u)` is the state of a field u that satisfies the condition.
# Load and lift are linear in g and add over the faces.

export coordinates, frame, operator_symbol
export wall_faces, with_walls, wall_nodes
export wall_load, wall_load!, wall_lift, wall_lift!, wall_lift_gradient, wall_lift_gradient!, wall_source

"""
    coordinates(domain) -> NamedTuple
    coordinates(plan)

Names of the coordinates in the order of `nodes` and of the grid dimensions, each with its kind:
`:periodic`, `:polar` (colatitude in `(0, π)`), `:radial` or `:interval`.
"""
function coordinates end
coordinates(p::AbstractSpectralPlan) = coordinates(p.domain)

"""
    frame(domain) -> NamedTuple
    frame(plan)

For every coordinate `q` a pair `(component, scale)` with `∂u/∂q = scale(coordinates...) *
gradient(p, a)[component]`. `scale` takes all coordinates in the order of `nodes`, as numbers or
symbolic variables.
"""
function frame end
frame(p::AbstractSpectralPlan) = frame(p.domain)

_unit_scale(_...) = 1

"""
    operator_symbol(p, powers::NamedTuple)

Multiplier, of size `coeffsize(p)`, of a product of commuting operators: `(; Δ = 1, φ = 2)` is
`Δ ∂φ²`. Coordinates whose derivative is not diagonal in the basis are an error; for those use
`gradient`. `Δ` is the operator of `laplacian_eigenvalues`.
"""
function operator_symbol(p::AbstractSpectralPlan, powers::NamedTuple)
    λ, symbols = laplacian_eigenvalues(p), derivative_symbols(p)
    out = copyto!(similar(λ, Complex{eltype(λ)}), complex.(λ) .^ get(powers, :Δ, 0))
    for (name, n) in pairs(powers)
        name === :Δ && continue
        haskey(symbols, Symbol(:∂, name)) || throw(ArgumentError("∂$name is not diagonal in this basis; diagonal are $(join(keys(symbols), ", "))"))
        n == 0 || (out .*= _derivative_power(p, name, n))
    end
    return out
end
_derivative_power(p, name, n) = derivative_symbols(p)[Symbol(:∂, name)] .^ n

"""
    wall_faces(domain) -> NamedTuple
    wall_faces(plan)

The faces of the domain and the coefficient `h` of each, in `∂u/∂n + h u = g` or, for `h = Inf`,
`u = g`. Empty for closed domains.
"""
wall_faces(::AbstractSpectralDomain) = (;)
wall_faces(p::AbstractSpectralPlan) = wall_faces(p.domain)

"""
    with_walls(domain; face = h, ...)

The same domain with other coefficients `h` on the given faces, as in `wall_faces`. `h` belongs to
the basis, so it needs a new plan. Everything else, the grid included, stays the same.
"""
function with_walls(d::AbstractSpectralDomain; faces...)
    _check_faces(d, values(faces))
    return _with_walls(d, map(_robin_coefficient, values(faces)))
end
_with_walls(d, ::NamedTuple{()}) = d

_check_faces(d, walls::NamedTuple) = foreach(face -> _check_face(d, face), keys(walls))
function _check_face(d, face)
    names = keys(wall_faces(d))
    face in names || throw(ArgumentError("no face :$face; " * (isempty(names) ? "the domain has no walls" : "faces are $(join(repr.(names), ", "))")))
    return nothing
end

_replace(d::D; fields...) where {D} = D(map(f -> get(fields, f, getfield(d, f)), fieldnames(D))...)

# α of ∂u/∂n + αu = 0, Inf for Dirichlet.
function _robin_coefficient(boundary)
    α = boundary === :dirichlet ? Inf : boundary === :neumann ? 0.0 :
        boundary isa Real ? Float64(boundary) : throw(ArgumentError("unknown boundary condition $boundary"))
    α >= 0 || throw(ArgumentError("the Robin coefficient must be non-negative"))
    return α
end

# A face is where one coordinate, whose number is also that of a grid dimension, is constant:
# `_wall_position(domain, face)` is `(dimension, value)`.
_without(x, dimension) = ntuple(i -> x[i < dimension ? i : i + 1], length(x) - 1)
function _wall_size(p, face)
    _check_face(p, face)
    return _without(gridsize(p), _wall_position(p.domain, face)[1])
end

"""
    wall_nodes(p, face)

Coordinates of the points of `face` at which wall data are given: all coordinates in the order of
`nodes`, the one that is constant on the face included. Each broadcasts to the size of the data,
the size of the grid without the dimension across the wall. `cartesian_nodes(p, face)` and
`quadrature_weights(p, face)`, the element of area, are for the same points.
"""
function wall_nodes(p::AbstractSpectralPlan, face::Symbol)
    _check_face(p, face)
    dimension, value = _wall_position(p.domain, face)
    return ntuple(length(gridsize(p))) do i
        x = nodes(p)[i]
        i == dimension ? fill!(similar(x, _without(map(one, size(x)), i)), value) : dropdims(x; dims = dimension)
    end
end
cartesian_nodes(p::AbstractSpectralPlan) = _to_cartesian(p.domain, nodes(p)...)
cartesian_nodes(p::AbstractSpectralPlan, face::Symbol) = _to_cartesian(p.domain, wall_nodes(p, face)...)

# Wall data on the backend, in the buffer of the face.
_check_face_data(p, face, g) = g isa Number || size(g) == _wall_size(p, face) ||
    throw(DimensionMismatch("data on the face :$face must be a number or have size $(_wall_size(p, face))"))
function _face_data!(buffer, p, face, g)
    _check_face_data(p, face, g)
    return g isa Number ? fill!(buffer, g) : copyto!(buffer, g)
end

# f(face, g) for the faces with data. A `map` over tuples, so that mixed types of data are inferred.
function _foreach_wall(f::F, walls::NamedTuple) where {F}
    map((face, g) -> (g === nothing || f(face, g); nothing), keys(walls), values(walls))
    return nothing
end

"""
    wall_load(p, walls::NamedTuple)
    wall_load!(b, p, walls)

Coefficients of the forcing by wall data: `∂t u = 𝓛u`, `𝓛` the operator of `laplacian_eigenvalues`,
is `∂t a = λ a + wall_load(p, walls)`, also for data that change in time. `walls` gives data by
face, `(; side = g, top = 0.3)`: a number or an array as in `wall_nodes`, that means `∂u/∂n + h u =
g` for finite `h` and `u = g` for `h = Inf`, see `wall_faces`. Faces left out have zero data.
"""
wall_load(p::AbstractSpectralPlan, walls::NamedTuple) = wall_load!(_coefficients(p), p, walls)
function wall_load!(b, p::AbstractSpectralPlan, walls::NamedTuple)
    size(b) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
    _check_faces(p, walls)
    _add_wall_loads!(fill!(b, 0), p, walls)
    return b
end
_add_wall_loads!(b, p, walls) = _foreach_wall((face, g) -> _add_wall_load!(b, p, face, g), walls)
_coefficients(p) = (λ = laplacian_eigenvalues(p); similar(λ, Complex{eltype(λ)}, coeffsize(p)))
_grid(p) = (λ = laplacian_eigenvalues(p); similar(λ, eltype(λ), gridsize(p)))

"""
    wall_source(p, walls::NamedTuple)

Grid field whose coefficients are `wall_load(p, walls)`, concentrated near the walls.
"""
wall_source(p::AbstractSpectralPlan, walls::NamedTuple) = synthesize(p, wall_load(p, walls))

"""
    wall_lift(p, walls::NamedTuple)
    wall_lift!(w, p, walls)
    wall_lift(p, walls, points::NamedTuple)

Grid values of the part of `u` that carries the data on faces with `h = Inf`, where all modes
vanish: `u = synthesize(p, a) + wall_lift(p, walls)`. Zero for finite `h`. It is orthogonal to all
modes and falls to zero within `O(1/N²)` of the wall, so only the sum with the modes means anything.
With `points` as in `evaluate`, values at any points of the domain, computed on the host.
"""
wall_lift(p::AbstractSpectralPlan, walls::NamedTuple) = wall_lift!(_grid(p), p, walls)
function wall_lift!(w, p::AbstractSpectralPlan, walls::NamedTuple)
    size(w) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    _check_faces(p, walls)
    return _any_fixed(p, walls) ? _wall_lift!(w, p, walls) : fill!(w, 0)
end

"""
    wall_lift_gradient(p, walls::NamedTuple)
    wall_lift_gradient!(v, p, walls)

Gradient of `wall_lift` on the grid, in the frame of `gradient(p, a)`. The gradient of the field is
the sum of the two.
"""
wall_lift_gradient(p::AbstractSpectralPlan, walls::NamedTuple) = wall_lift_gradient!(ntuple(_ -> _grid(p), length(gridsize(p))), p, walls)
function wall_lift_gradient!(v::Tuple, p::AbstractSpectralPlan, walls::NamedTuple)
    length(v) == length(gridsize(p)) && all(x -> size(x) == gridsize(p), v) || throw(DimensionMismatch("need $(length(gridsize(p))) arrays of size $(gridsize(p))"))
    _check_faces(p, walls)
    _any_fixed(p, walls) ? _wall_lift_gradient!(v, p, walls) : foreach(x -> fill!(x, 0), v)
    return v
end

# Faces with h = Inf are the ones with a lift.
_is_fixed(p, face) = isinf(wall_faces(p)[face])
_any_fixed(p, walls) = any(map((face, g) -> g !== nothing && _is_fixed(p, face), keys(walls), values(walls)))
_foreach_fixed_wall(f::F, p, walls) where {F} = _foreach_wall((face, g) -> (_is_fixed(p, face) && f(face, g); nothing), walls)

"""
    evaluate(p, a, points::NamedTuple, walls::NamedTuple = (;))

Values at arbitrary points of the closed domain, on the host, of the field with coefficients `a`
and wall data `walls`: `wall_lift` is included. The names in `points` say which coordinates they
are: those of `coordinates(p)`, or Cartesian `(; x, y, z)`, from four dimensions on `(; x1, x2, ...)`.
"""
function evaluate(p::AbstractSpectralPlan, a, points::NamedTuple, walls::NamedTuple = (;))
    u = evaluate(p, a, _cartesian_points(p, points)...)
    _check_faces(p, walls)
    return _any_fixed(p, walls) ? u .+ wall_lift(p, walls, points) : u
end
function wall_lift(p::AbstractSpectralPlan, walls::NamedTuple, points::NamedTuple)
    x = _cartesian_points(p, points)
    _check_faces(p, walls)
    return _any_fixed(p, walls) ? _evaluate_lift(p, walls, x) : fill!(similar(x[1], eltype(laplacian_eigenvalues(p))), 0)
end

function _cartesian_points(p, points)
    own, given = keys(coordinates(p)), keys(points)
    named(names) = length(names) == length(given) && all(in(given), names)
    named(own) && return _to_cartesian(p.domain, points[own]...)
    ambient = _cartesian_names(length(_to_cartesian(p.domain, map(_ -> 0.5, own)...)))
    named(ambient) && return values(points[ambient])
    throw(ArgumentError("points must be named $(join(own, ", ")) or $(join(ambient, ", "))"))
end
_cartesian_names(n) = n <= 3 ? (:x, :y, :z)[1:n] : ntuple(i -> Symbol(:x, i), n)

"""
    solve_poisson(p, f, walls::NamedTuple; shift = 0)

Solution of `𝓛u - shift u = f` with wall data as in `wall_load`, `𝓛` the operator of
`laplacian_eigenvalues`: the Laplacian, or `(k_r Δ_disc + k_z ∂zz)/c` for conduction in a cylinder or
a solid torus. If every face has `h = 0` and there is no shift the solution has zero mean and exists
only if source and wall flux balance; a mismatch is dropped with a warning.
"""
function solve_poisson(p::AbstractSpectralPlan, f, walls::NamedTuple; shift = 0)
    λ, a = laplacian_eigenvalues(p), analyze(p, f)
    a .-= wall_load(p, walls)
    if shift == 0 && all(iszero, wall_faces(p))
        excess, total = sqrt(sum(iszero.(λ) .* abs2.(a))), sqrt(sum(abs2, a))
        excess > sqrt(eps(eltype(λ))) * total &&
            @warn "solve_poisson: source and wall flux do not balance; the mean is ignored" excess
    end
    _divide_shifted!(a, λ, shift)
    u = synthesize(p, a)
    _any_fixed(p, walls) && (u .+= wall_lift(p, walls))
    return u
end
