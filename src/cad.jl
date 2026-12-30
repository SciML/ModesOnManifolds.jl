# CAD models as domains: a closed triangle mesh in, a `ParametricSurface` or a
# `MappedBall` out, with a report on how well the smooth surface matches the mesh.
# docs/CAD_PIPELINE.md has the method and its limits.

include("meshio.jl")
include("parameterize.jl")
include("progressive.jl")

export MeshEmbedding, mesh_embedding, surface_from_mesh

"""
    MeshEmbedding

A smooth closed surface through the vertices of a mesh, as harmonics on the unit sphere.
`embedding(p)` samples it on a sphere plan. `vertices`, `triangles` and `points` (3 x nv,
on the sphere) are the mesh that was fitted, in the coordinates of the input; `report` is
described in `mesh_embedding`.
"""
struct MeshEmbedding{R}
    vertices::Matrix{Float64}
    triangles::Matrix{Int}
    points::Matrix{Float64}
    coefficients::Matrix{Float64}   # ordered as in `_harmonic_rows`, one column per coordinate
    degree::Int
    report::R
end

"`(e::MeshEmbedding)(p::SpherePlan)`: grid arrays `(X, Y, Z)`; degrees above that of `p` are dropped."
function (e::MeshEmbedding)(p::SpherePlan)
    backend = laplacian_eigenvalues(p)
    return ntuple(3) do k
        a = _coefficient_array(e.coefficients[:, k], e.degree, p.domain.L)
        synthesize(p, copyto!(similar(backend, Complex{eltype(backend)}, size(a)), a))
    end
end

_load_mesh(path::AbstractString) = read_mesh(path)
_load_mesh((vertices, triangles)::Tuple) = (vertices, triangles)
_load_mesh(mesh) = (mesh.vertices, mesh.triangles)

function _facet_normal(V, F, t)
    a, b, c = _corners(V, F, t)
    return normalize(cross(collect(_sub(b, a)), collect(_sub(c, a))))
end

# Largest and root-mean-square distance between facets and the curved surface they stand
# for: the sagitta of an arc over each edge that turns by the dihedral angle there. Edges that
# turn by more than `crease` are taken as real edges of the part.
function _facet_error(V, F, crease)
    normals = [_facet_normal(V, F, t) for t in axes(F, 2)]
    sagittas, creases = Float64[], 0
    for ((a, b), (s, t)) in _edge_triangles(F)
        angle = 2 * asin(clamp(norm(normals[s] - normals[t]) / 2, 0, 1))
        if angle > crease
            creases += 1
        else
            # The turn is spread over the heights of the two facets, not over the edge.
            height = 2 * (_area(_corners(V, F, s)) + _area(_corners(V, F, t))) / norm(_sub(_column(V, a), _column(V, b)))
            push!(sagittas, height * angle / 8)
        end
    end
    return (max = maximum(sagittas; init = 0.0), rms = sqrt(sum(abs2, sagittas) / max(length(sagittas), 1)), creases)
end

_largest_gap(S, F) = maximum(norm(_sub(S[:, F[k, t]], S[:, F[mod1(k + 1, 3), t]])) for t in axes(F, 2), k in 1:3)

# Root-mean-square distance, along the normal, of the fitted surface from the midpoints of
# the mesh edges. For a surface that is smooth between the vertices this is the sagitta
# again. Much more means that the vertices alone do not describe the part: those of a capped
# cylinder all lie on an ellipsoid.
function _facet_deviation(V, F, S, fit)
    l = argmin(fit.loo)
    x = _fitted(fit, l)
    edges = collect(_edge_triangles(F))
    middles(Q) = reduce(hcat, [(Q[:, a] .+ Q[:, b]) ./ 2 for ((a, b), _) in edges])
    M = middles(V)
    square = 0.0
    points = _normalised(middles(S))
    for chunk in Iterators.partition(axes(M, 2), 2048)
        offset = x' * _harmonic_rows(points[:, chunk], l) .- M[:, chunk]
        for (k, i) in enumerate(chunk)
            square += dot(view(offset, :, k), normalize(sum(t -> _facet_normal(V, F, t), edges[i][2])))^2
        end
    end
    return sqrt(square / size(M, 2))
end

# Highest degree that the vertices determine: two per coefficient, and no gap wider than
# half the shortest wavelength.
_supported_degree(S, F, maxdegree) =
    clamp(min(floor(Int, sqrt(size(S, 2) / 2)) - 1, floor(Int, π / _largest_gap(S, F))), 2, maxdegree)

# Sphere points for the mesh `V` with affine image `W`, and their fits, or `nothing`. Radial
# projection is a closed form and comes first. Of the general maps, `progressive` (computed
# by the caller) copes with limbs and slivers, the conformal one is smoother on round shapes.
function _sphere_points(V, W, F, progressive, tol, maxdegree, optimise)
    fits(S) = _fit_embedding(S, V, F, _supported_degree(S, F, maxdegree))
    found = Tuple{Symbol, Matrix{Float64}, EmbeddingFit}[]
    center = _star_center(W, F)
    if center !== nothing
        S = radial_parameterisation(W, F; center)
        push!(found, (:radial, S, fits(S)))
    end
    if isempty(found) || minimum(found[1][3].loo) > tol
        for (name, S) in ((:progressive, progressive()), (:conformal, spherical_parameterisation(W, F)))
            S === nothing || _flips(S, F) > 0 || push!(found, (name, S, fits(S)))
        end
    end
    isempty(found) && return nothing
    best(candidates) = argmin(c -> minimum(c[3].loo), candidates)
    optimise || return best(found)
    # Which start and which of two schedules does better depends on the shape. The second first
    # evens out the area, for regions crushed on the sphere.
    improved = map(found) do (name, S, fit)
        minimum(best(found)[3].loo) <= tol && return (name, S, fit)
        return (name, _improve(S, fit, V, F, tol, fits, ((16, 8, 0.0), (16, 12, 0.0), (24, 16, 0.0), (32, 16, 0.0)))...)
    end
    winner = argmin(k -> minimum(improved[k][3].loo), eachindex(improved))
    minimum(improved[winner][3].loo) <= tol && return improved[winner]
    name, S, fit = found[winner]
    other = (name, _improve(S, fit, V, F, tol, fits,
        ((16, 6, 10.0), (16, 8, 1.0), (16, 8, 0.1), (16, 8, 0.0), (16, 12, 0.0), (24, 16, 0.0), (32, 16, 0.0)))...)
    # Among fits that are about as good, the least distorted map is the easiest to solve on.
    push!(improved, other)
    least = minimum(c -> minimum(c[3].loo), improved)
    close = filter(c -> minimum(c[3].loo) <= 1.2 * least, improved)
    length(close) == 1 && return close[1]
    return argmin(close) do (_, S, fit)
        l = argmin(fit.loo)
        _map_quality(MeshEmbedding(V, F, S, _fitted(fit, l), l, nothing))[2]
    end
end

# Run a schedule of (degree, degree of the displacement, balance) and keep the best points seen.
function _improve(S, fit, V, F, tol, fits, schedule)
    trial, reach = S, fit.degree
    for (L, Lu, balance) in schedule
        minimum(fit.loo) <= tol && break
        L = min(L, reach)
        L >= 8 || break
        trial, _ = _correct_points(_shorten_spectrum(trial, V, F, L, min(Lu, L ÷ 2 + 4); balance), V, F, L)
        next = fits(trial)
        reach = next.degree
        minimum(next.loo) < minimum(fit.loo) && ((S, fit) = (trial, next))
    end
    return S, fit
end

"""
    mesh_embedding(mesh; tol = 1e-7, maxdegree = 48, optimise = true, refine = true,
                   crease = 30, weld = nothing) -> MeshEmbedding

Fit a smooth surface through the vertices of a closed mesh without holes. `mesh` is the
path of an STL or OBJ file, a tuple `(vertices, triangles)` or anything with those fields.

The mesh is cleaned (`clean_mesh`), mapped to the sphere, and the map is improved (unless
`optimise = false`) until the fit misses the vertices by less than `tol` times the size
of the part. Sparse tessellations are filled in with points on their facets (unless
`refine = false`), which are off the true surface by the chordal error.

Fields of `report`, with lengths relative to the radius of the ball of equal volume:

- `geometry_error`: root-mean-square estimate, from `misfit` (leave-one-out error of the
  fit at the vertices) and, if `refined`, the chordal error `facet_error` of the mesh. It is
  not a bound: eigenvalues were off by up to 8 times as much. Above 0.005 a warning advises
  finite elements.
- `sharp_edges`: mesh edges that turn by more than `crease` degrees. Unless the mesh is just
  coarse (small `misfit`), expect algebraic instead of spectral convergence.
- `degree`: degree of the embedding. `recommended_degree`: a starting value of `L`, twice
  `degree` or, for elongated shapes, up to four times `stretch`. Vary it to see convergence.
- `area_contrast`: largest over smallest area factor. `stretch`: largest ratio of the two
  principal stretches of the map; the conjugate gradient count grows in proportion.
- `genus`, `method`, `vertices` (in the file, after cleaning), `points` (fitted), `warnings`.
"""
function mesh_embedding(mesh; tol = 1e-7, maxdegree = 48, optimise = true, refine = true, crease = 30, weld = nothing)
    V, F = clean_mesh(_load_mesh(mesh)...; weld)
    genus = mesh_genus(F)
    genus == 0 || throw(ArgumentError("the surface has $genus through-hole(s); only surfaces without holes can be mapped to the sphere"))
    nv = size(V, 2)
    volume, origin, _ = _solid_moments(V, F)
    size_ = cbrt(3volume / 4π)
    V = (V .- origin) ./ size_
    facets = _facet_error(V, F, deg2rad(crease))
    W, A, shift = _whitened(V, F)

    # First through the vertices alone, which lie on the true surface.
    attempt, faithful, start = nothing, false, nothing
    progressive() = start = _progressive_parameterisation(W, F)
    if nv >= 50
        attempt = _sphere_points(V, W, F, progressive, tol, maxdegree, optimise)
        faithful = attempt !== nothing && _facet_deviation(V, F, attempt[2], attempt[3]) <= 5 * facets.rms + tol
    end
    refined = false
    if refine && (!faithful || (minimum(attempt[3].loo) > max(tol, facets.rms) && attempt[3].degree < maxdegree))
        start === nothing && progressive()
        fineW, fineF, fineS = start === nothing ? (refine_mesh(W, F, 0.7π / maxdegree)..., nothing) :
            _refined_with_points(W, F, start, maxdegree)
        fineV = A * fineW .+ shift
        second = _sphere_points(fineV, fineW, fineF, () -> fineS, max(tol, facets.rms / 10), maxdegree, optimise)
        if second !== nothing && (!faithful || hypot(minimum(second[3].loo), facets.rms) < minimum(attempt[3].loo))
            attempt, V, F, refined, faithful = second, fineV, fineF, true, true
        end
    end
    faithful || attempt !== nothing || throw(ArgumentError("no fold-free map of this mesh to the sphere was found"))
    faithful || throw(ArgumentError("the $nv vertices do not describe the surface between them; allow `refine`"))
    method, S, fit = attempt

    degree = findfirst(<=(max(tol, 1.2 * minimum(fit.loo))), fit.loo)
    x = _fitted(fit, degree)
    misfit = fit.loo[degree]
    geometry_error = refined ? hypot(misfit, facets.rms) : misfit
    e = MeshEmbedding(V, F, S, x, degree, nothing)
    area_contrast, stretch = _map_quality(e)

    warnings = String[]
    facets.creases > 0 && misfit > 1e-4 && push!(warnings, "$(facets.creases) sharp mesh edges: they are rounded off, and convergence is algebraic near them")
    geometry_error > 1e-3 && push!(warnings, "the smooth surface is off by about $(round(geometry_error; sigdigits = 2)) of the part's size")
    geometry_error > 5e-3 && push!(warnings, "solutions can be off by several times that, so by percents: raise `maxdegree` if it was lowered, otherwise use finite elements for this part")
    refined && facets.rms > 1e-4 && push!(warnings, "facets are coarse; export the mesh with a finer tolerance")
    area_contrast > 100 && push!(warnings, "area contrast $(round(Int, area_contrast)): some regions get little resolution")
    report = (; genus, method, vertices = nv, points = size(V, 2), refined, geometry_error, misfit, facet_error = facets.rms,
        sharp_edges = facets.creases, degree, 
        recommended_degree = max(16, 2 * degree, min(ceil(Int, 4 * stretch), 48)), area_contrast, stretch, warnings)

    x = size_ .* x
    x[1, :] .+= sqrt(4π) .* origin
    return MeshEmbedding(size_ .* V .+ origin, F, S, x, degree, report)
end

function _map_quality(e)
    p = plan(SphereDomain(max(e.degree, 8); oversample = 2))
    S = ParametricSurface(p, e(p)...; conformal_tol = -1)
    ρ, (i11, i12, i22) = S.area_factor, S.inverse_metric
    half_trace = ρ .* (i11 .+ i22) ./ 2                    # ρ G^-1 has determinant 1
    return maximum(ρ) / minimum(ρ), maximum(@. half_trace + sqrt(max(half_trace^2 - 1, 0)))
end

"""
    surface_from_mesh(mesh; L = nothing, oversample = 2, ArrayType = Array, T = Float64, kwargs...)
        -> (; surface, report, embedding)

A `ParametricSurface` from a CAD mesh, ready for `surface_poisson`, `surface_imex` and
`surface_second_order`. `L` is the degree of the solution space, by default the recommended
one. `mesh`, the other keywords and `report` are as for `mesh_embedding`; an existing
`MeshEmbedding` can be passed instead of a mesh to change the resolution.
"""
function surface_from_mesh(mesh; L = nothing, oversample = 2, ArrayType = Array, T = Float64, kwargs...)
    embedding = mesh isa MeshEmbedding ? mesh : mesh_embedding(mesh; kwargs...)
    foreach(w -> @warn("surface_from_mesh: $w"), mesh isa MeshEmbedding ? String[] : embedding.report.warnings)
    p = plan(SphereDomain(something(L, embedding.report.recommended_degree); oversample), ArrayType, T)
    return (; surface = ParametricSurface(p, embedding(p)...), embedding.report, embedding)
end

include("solidmap.jl")
