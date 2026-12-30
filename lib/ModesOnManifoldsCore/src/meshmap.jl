# Genus-0 triangle mesh -> unit sphere, and resampling onto a spherical grid.
#
# The conformal parameterisation is FLASH: P. T. Choi, K. C. Lam, L. M. Lui,
# "FLASH: Fast Landmark Aligned Spherical Harmonic Parameterization for Genus-0
# Closed Brain Surfaces", SIAM J. Imaging Sci. 8 (2015), followed by Möbius
# centring as in A. Baden, K. Crane, M. Kazhdan, "Möbius Registration" (2018).
# Both charts are solved with the cotangent stiffness matrix of the input mesh.
# Everything here is CPU code; X, Y, Z are plain `Array`s.

using LinearAlgebra: cross, dot, norm, cholesky, Symmetric
using SparseArrays: sparse

export SphereMap, sphere_map, spherical_parameterisation, radial_parameterisation
export mobius_balance, parameterisation_quality, mesh_to_grid, grid_to_mesh

"""
    SphereMap

- `vertices` (3 x nv), `triangles` (3 x nt): the input mesh.
- `vertex_points` (3 x nv): position of every vertex on the unit sphere.
- `X, Y, Z` (`gridsize(p)`): surface position at each grid node.
- `location`, `weights` (3 x nlat x nlon): triangle containing each node and its
  barycentric weights.
- `quality`: see `parameterisation_quality`.
- `smoothing`: `nothing`, or `(max, rms)` distance between the band-limited
  surface at `vertex_points` and the mesh vertices (an upper bound on the
  distance from the vertices to the surface).
"""
struct SphereMap{Q, S}
    vertices::Matrix{Float64}
    triangles::Matrix{Int}
    vertex_points::Matrix{Float64}
    X::Matrix{Float64}
    Y::Matrix{Float64}
    Z::Matrix{Float64}
    location::Matrix{Int}
    weights::Array{Float64, 3}
    quality::Q
    smoothing::S
end

# A 3 x n matrix from an n x 3 or 3 x n matrix, or a vector of triples.
function _triples(::Type{T}, a::AbstractMatrix) where {T}
    size(a, 1) == 3 && return Matrix{T}(a)
    size(a, 2) == 3 && return Matrix{T}(transpose(a))
    throw(DimensionMismatch("expected a 3 x n or n x 3 matrix, got $(size(a))"))
end
_triples(::Type{T}, a::AbstractVector) where {T} = T[a[j][i] for i in 1:3, j in eachindex(a)]

_column(V, i) = (V[1, i], V[2, i], V[3, i])
_corners(V, F, t) = (_column(V, F[1, t]), _column(V, F[2, t]), _column(V, F[3, t]))
_sub(a, b) = (a[1] - b[1], a[2] - b[2], a[3] - b[3])

function _check_topology(nv, F)
    edges = Set{Tuple{Int, Int}}()
    for t in axes(F, 2), k in 1:3
        e = (F[k, t], F[mod1(k + 1, 3), t])
        e in edges && throw(ArgumentError("mesh is non-manifold or inconsistently oriented at edge $e"))
        push!(edges, e)
    end
    all(((a, b),) -> (b, a) in edges, edges) || throw(ArgumentError("mesh is not closed"))
    used = falses(nv)
    used[F] .= true
    all(used) || throw(ArgumentError("mesh has unreferenced vertices"))
    euler = nv - length(edges) ÷ 2 + size(F, 2)
    euler == 2 || throw(ArgumentError("mesh is not genus 0 (Euler characteristic $euler)"))
end

_angle(a, b, c) = (u = _sub(b, a); v = _sub(c, a); atan(norm(cross(collect(u), collect(v))), dot(u, v)))
_angles((a, b, c)) = (_angle(a, b, c), _angle(b, c, a), _angle(c, a, b))

function _area((a, b, c))
    u, v = _sub(b, a), _sub(c, a)
    return hypot(u[2] * v[3] - u[3] * v[2], u[3] * v[1] - u[1] * v[3], u[1] * v[2] - u[2] * v[1]) / 2
end

function _cotan_matrix(V, F)
    I, J, W = Int[], Int[], Float64[]
    for t in axes(F, 2)
        corners = _corners(V, F, t)
        doublearea = 2 * _area(corners)
        doublearea > 0 || throw(ArgumentError("triangle $t is degenerate"))
        for k in 1:3
            i, j = mod1(k + 1, 3), mod1(k + 2, 3)
            w = dot(_sub(corners[i], corners[k]), _sub(corners[j], corners[k])) / (2 * doublearea)
            a, b = F[i, t], F[j, t]
            append!(I, (a, b, a, b))
            append!(J, (b, a, a, b))
            append!(W, (-w, -w, w, w))
        end
    end
    nv = size(V, 2)
    return sparse(I, J, W, nv, nv)
end

# Discrete harmonic map to the plane with the vertices `fixed` held at `values`.
# `values` is (length(fixed), 2). The stiffness matrix is positive definite on
# the free vertices even with obtuse triangles.
function _harmonic(A, fixed, values)
    free = setdiff(1:size(A, 1), fixed)
    z = zeros(size(A, 1), 2)
    z[fixed, :] = values
    z[free, :] = cholesky(Symmetric(A[free, free])) \ -(A[free, fixed] * values)
    return z
end

# Inverse stereographic projection; `pole = 1` puts infinity at the north pole.
function _to_sphere(z, pole)
    S = zeros(3, size(z, 1))
    for i in axes(z, 1)
        x, y = z[i, 1], z[i, 2]
        r2 = x^2 + y^2
        S[:, i] .= (2x, 2y, pole * (r2 - 1)) ./ (1 + r2)
    end
    return S
end

# Signed six-fold volume of the tetrahedron (origin, triangle); positive when the
# spherical triangle keeps the mesh orientation.
_orientation((a, b, c)) =
    a[1] * (b[2] * c[3] - b[3] * c[2]) + a[2] * (b[3] * c[1] - b[1] * c[3]) +
    a[3] * (b[1] * c[2] - b[2] * c[1])

function _orient!(S, F)
    count(t -> _orientation(_corners(S, F, t)) < 0, axes(F, 2)) > size(F, 2) ÷ 2 && (S[1, :] .*= -1)
    return S
end

function _vertex_masses(V, F)
    mass = zeros(size(V, 2))
    for t in axes(F, 2)
        a = _area(_corners(V, F, t))
        for k in 1:3
            mass[F[k, t]] += a / 3
        end
    end
    return mass ./ sum(mass)
end

function _moved(S, c)
    r = 1 - sum(abs2, c)
    out = similar(S)
    for i in axes(S, 2)
        d = (S[1, i] + c[1], S[2, i] + c[2], S[3, i] + c[3])
        k = r / sum(abs2, d)
        for j in 1:3
            out[j, i] = k * d[j] + c[j]
        end
        n = hypot(out[1, i], out[2, i], out[3, i])
        for j in 1:3
            out[j, i] /= n
        end
    end
    return out
end

"""
    mobius_balance(vertices, triangles, points; tol = 1e-10, maxiter = 200)

Möbius transformation of the spherical `points` that puts the mesh-area-weighted
centroid at the origin. Angles are preserved in the smooth limit.
"""
function mobius_balance(vertices, triangles, points; tol = 1e-10, maxiter = 200)
    mass = _vertex_masses(_triples(Float64, vertices), _triples(Int, triangles))
    S = copy(points)
    centroid = S * mass
    for _ in 1:maxiter
        norm(centroid) < tol && return S
        J = [2 * ((i == j) - sum(mass[k] * S[i, k] * S[j, k] for k in eachindex(mass))) for i in 1:3, j in 1:3]
        step = -(J \ centroid)
        step .*= min(1, 0.5 / norm(step))
        while true
            trial = _moved(S, step)
            next = trial * mass
            if norm(next) < norm(centroid)
                S, centroid = trial, next
                break
            end
            step ./= 2
            norm(step) < 1e-14 && return S
        end
    end
    @warn "Möbius balancing did not converge" residual = norm(centroid)
    return S
end

"""
    spherical_parameterisation(vertices, triangles; balance = true, second_pass = true, fraction = 0.1)

Unit-sphere position (3 x nv) for every vertex of a closed genus-0 mesh, as close
to conformal as the discrete harmonic maps allow. `vertices` is n x 3, 3 x n or a
vector of triples; `triangles` likewise, 1-based and consistently oriented.
"""
function spherical_parameterisation(vertices, triangles; balance = true, second_pass = true, fraction = 0.1)
    V, F = _triples(Float64, vertices), _triples(Int, triangles)
    _check_topology(size(V, 2), F)
    A = _cotan_matrix(V, F)

    # North-pole chart: pin the most regular triangle to a similar planar one.
    north = argmin(t -> sum(x -> abs(x - π / 3), _angles(_corners(V, F, t))), axes(F, 2))
    α, β, _ = _angles(_corners(V, F, north))
    a, b, c = _corners(V, F, north)
    apex = norm(_sub(c, a)) / norm(_sub(b, a))
    triangle = [0.0 0.0; 1.0 0.0; apex*cos(α) apex*sin(α)]
    triangle .-= sum(triangle; dims = 1) ./ 3
    z = _harmonic(A, F[:, north], triangle)
    radii = sort!(vec(hypot.(z[:, 1], z[:, 2])))
    z ./= radii[(end + 1) ÷ 2]
    S = _orient!(_to_sphere(z, 1), F)
    balance && (S = mobius_balance(V, F, S))

    # South-pole chart: the far field is accurate, so hold it and re-solve the
    # neighbourhood of the north pole, where the pinned triangle distorted the map.
    if second_pass
        w = [S[j, i] / (1 + S[3, i]) for i in axes(S, 2), j in 1:2]
        nfixed = max(3, round(Int, fraction * size(V, 2)))
        fixed = partialsortperm(S[3, :], 1:nfixed)
        S = _orient!(_to_sphere(_harmonic(A, fixed, w[fixed, :]), -1), F)
        balance && (S = mobius_balance(V, F, S))
    end
    return S
end

"""
    radial_parameterisation(vertices, triangles; center = nothing)

Project every vertex radially from `center` (default: volume centroid) onto the
unit sphere. Not conformal; bijective only for surfaces star-shaped about `center`.
"""
function radial_parameterisation(vertices, triangles; center = nothing)
    V, F = _triples(Float64, vertices), _triples(Int, triangles)
    _check_topology(size(V, 2), F)
    if center === nothing
        volumes = [_orientation(_corners(V, F, t)) for t in axes(F, 2)]
        center = sum(volumes[t] .* (V[:, F[1, t]] .+ V[:, F[2, t]] .+ V[:, F[3, t]]) ./ 4
                     for t in axes(F, 2)) ./ sum(volumes)
    end
    S = V .- collect(center)
    foreach(s -> s ./= norm(s), eachcol(S))
    return S
end

"""
    parameterisation_quality(vertices, triangles, points)

Compares each mesh triangle with the flat triangle through its three sphere
points:

- `angle_mean`, `angle_max`: absolute corner-angle differences, degrees.
- `angles`: all `3nt` differences. `area_ratios`: per triangle, mesh area over
  sphere area, each normalised by its total.
- `area_contrast = max/min` of the ratios, `area_percentiles` at 1% and 99%.
- `flipped`: number of triangles with reversed orientation.
- `bijective`: nothing flipped and the spherical triangles cover the sphere once.
"""
function parameterisation_quality(vertices, triangles, points)
    V, F = _triples(Float64, vertices), _triples(Int, triangles)
    nt = size(F, 2)
    angles = zeros(3, nt)
    mesh_area, sphere_area = zeros(nt), zeros(nt)
    flipped, solid = 0, 0.0
    for t in 1:nt
        m, s = _corners(V, F, t), _corners(points, F, t)
        angles[:, t] .= rad2deg.(abs.(_angles(m) .- _angles(s)))
        mesh_area[t], sphere_area[t] = _area(m), _area(s)
        o = _orientation(s)
        flipped += o <= 0
        solid += 2 * atan(o, 1 + dot(s[1], s[2]) + dot(s[2], s[3]) + dot(s[3], s[1]))
    end
    ratios = (mesh_area ./ sum(mesh_area)) ./ (sphere_area ./ sum(sphere_area))
    sorted = sort(ratios)
    percentile(q) = sorted[clamp(round(Int, q * nt), 1, nt)]
    return (;
        angle_mean = sum(angles) / length(angles), angle_max = maximum(angles),
        area_contrast = sorted[end] / sorted[1], area_percentiles = (percentile(0.01), percentile(0.99)),
        flipped, bijective = flipped == 0 && isapprox(solid, 4π; atol = 1e-6),
        angles = vec(angles), area_ratios = ratios,
    )
end

# Unnormalised barycentric weights of direction `q`; continuous across edges.
_weights(q, (a, b, c)) = (_orientation((q, b, c)), _orientation((a, q, c)), _orientation((a, b, q)))

# Normalised weights and their minimum, or -Inf for the antipodal side.
function _barycentric(q, corners)
    w = _weights(q, corners)
    total = w[1] + w[2] + w[3]
    total > 0 || return (w, -Inf)
    w = w ./ total
    return w, min(w...)
end

# Voxel grid over [-1, 1]^3; each cell lists the triangles whose bounding box,
# padded for the bulge of the spherical triangle, touches it.
function _buckets(S, F)
    nt = size(F, 2)
    n = clamp(round(Int, sqrt(nt) / 2), 1, 128)
    cell(x) = clamp(floor(Int, (x + 1) * n / 2) + 1, 1, n)
    boxes = map(1:nt) do t
        a, b, c = _corners(S, F, t)
        pad = max(sum(abs2, _sub(a, b)), sum(abs2, _sub(b, c)), sum(abs2, _sub(c, a))) / 2
        ntuple(k -> cell(min(a[k], b[k], c[k]) - pad):cell(max(a[k], b[k], c[k]) + pad), 3)
    end
    cells = [Int[] for _ in 1:n, _ in 1:n, _ in 1:n]
    for (t, box) in enumerate(boxes), I in CartesianIndices(box)
        push!(cells[I], t)
    end
    return cells, cell
end

function _best_triangle(q, S, F, candidates)
    best, bestw, bestmin = 0, (0.0, 0.0, 0.0), -Inf
    for t in candidates
        w, least = _barycentric(q, _corners(S, F, t))
        if least > bestmin
            best, bestw, bestmin = t, w, least
            least >= 0 && break
        end
    end
    return best, bestw, bestmin
end

# Triangle and barycentric weights for every direction in `x, y, z`.
function _locate(S, F, x, y, z)
    cells, cell = _buckets(S, F)
    location = zeros(Int, size(x))
    weights = zeros(3, size(x)...)
    Threads.@threads for I in CartesianIndices(x)
        q = (x[I], y[I], z[I])
        t, w, least = _best_triangle(q, S, F, cells[cell(q[1]), cell(q[2]), cell(q[3])])
        if least < -1e-9
            t, w, least = _best_triangle(q, S, F, axes(F, 2))
        end
        least < -1e-9 && error("no spherical triangle contains $q; is the map bijective?")
        location[I] = t
        weights[:, I] .= w
    end
    return location, weights
end

function _interpolate(F, location, weights, f::AbstractVector)
    out = zeros(size(location))
    for I in CartesianIndices(location)
        t = location[I]
        out[I] = weights[1, I] * f[F[1, t]] + weights[2, I] * f[F[2, t]] + weights[3, I] * f[F[3, t]]
    end
    return out
end

"`mesh_to_grid(m, f)`: piecewise-linear vertex data `f` (length nv) at the grid nodes."
function mesh_to_grid(m::SphereMap, f::AbstractVector)
    length(f) == size(m.vertices, 2) || throw(DimensionMismatch("one value per vertex is required"))
    return _interpolate(m.triangles, m.location, m.weights, f)
end

"`grid_to_mesh(p, m, a)`: the spectral field with coefficients `a` at the mesh vertices."
grid_to_mesh(p::SpherePlan, m::SphereMap, a) =
    evaluate(p, a, m.vertex_points[1, :], m.vertex_points[2, :], m.vertex_points[3, :])

# Low-pass the embedding with an exponential filter that vanishes above `lb`.
function _bandlimit(p, V, S, grids, lb)
    0 < lb <= p.domain.L || throw(ArgumentError("bandlimit must be in 1:$(p.domain.L)"))
    degrees = 0:p.domain.L
    filter = @. ifelse(degrees <= lb, exp(-36 * (degrees / (lb + 1))^8), 0.0)
    backend = laplacian_eigenvalues(p)
    σ = copyto!(similar(backend, length(filter)), filter)
    coefficients = map(u -> σ .* analyze(p, copyto!(similar(backend, size(u)), u)), grids)
    smooth = map(a -> Array{Float64}(synthesize(p, a)), coefficients)
    at_vertices = map(a -> Array(evaluate(p, a, S[1, :], S[2, :], S[3, :])), coefficients)
    distance = [norm([at_vertices[k][i] - V[k, i] for k in 1:3]) for i in axes(V, 2)]
    return smooth, (max = maximum(distance), rms = sqrt(sum(abs2, distance) / length(distance)))
end

"""
    sphere_map(p::SpherePlan, vertices, triangles; method = :conformal, bandlimit = nothing, points = nothing, kwargs...) -> SphereMap

Parameterise the mesh (`method = :conformal` or `:radial`, extra keywords are
passed to the parameterisation; or give the sphere `points` directly) and sample
the surface position at the grid nodes of `p`. With `bandlimit = lb` the
embedding is smoothed to degree `lb`, removing the derivative jumps of the
piecewise-linear surface.
"""
function sphere_map(
        p::SpherePlan, vertices, triangles; method::Symbol = :conformal,
        bandlimit = nothing, points = nothing, kwargs...,
    )
    V, F = _triples(Float64, vertices), _triples(Int, triangles)
    S = if points !== nothing
        _triples(Float64, points)
    elseif method === :conformal
        spherical_parameterisation(V, F; kwargs...)
    elseif method === :radial
        radial_parameterisation(V, F; kwargs...)
    else
        throw(ArgumentError("method must be :conformal or :radial"))
    end
    quality = parameterisation_quality(V, F, S)
    quality.bijective ||
        error("spherical map is not bijective ($(quality.flipped) flipped triangles)")
    x, y, z = map(a -> Array{Float64}(a), cartesian_nodes(p))
    location, weights = _locate(S, F, x, y, z)
    grids = ntuple(k -> _interpolate(F, location, weights, V[k, :]), 3)
    smoothing = nothing
    if bandlimit !== nothing
        grids, smoothing = _bandlimit(p, V, S, grids, bandlimit)
    end
    return SphereMap(V, F, S, grids..., location, weights, quality, smoothing)
end
