# Closed-surface triangle meshes for the tests, benchmarks and examples, in plain Julia so
# that both the FEM and the spectral side can use them. A mesh is a NamedTuple with `vertices`, `triangles`
# (counter-clockwise seen from outside) and `project(p)`, which maps a point near
# the surface onto the exact smooth surface.

using LinearAlgebra, Random

const Point3 = NTuple{3, Float64}

function _icosahedron()
    g = (1 + sqrt(5)) / 2
    v = Point3[
        (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0),
        (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
        (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1),
    ]
    t = NTuple{3, Int}[
        (1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12),
        (2, 6, 10), (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9),
        (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10),
        (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2),
    ]
    return [p ./ norm(p) for p in v], t
end

"""
    edge_midpoints(vertices, triangles, project) -> (vertices, midnodes)

Append one `project`ed midpoint per edge. `midnodes[i]` holds the new indices on
edges (1,2), (2,3), (3,1) of triangle `i`.
"""
function edge_midpoints(vertices, triangles, project)
    v = copy(vertices)
    index = Dict{Tuple{Int, Int}, Int}()
    mid(a, b) = get!(index, minmax(a, b)) do
        push!(v, project((v[a] .+ v[b]) ./ 2))
        length(v)
    end
    midnodes = [(mid(a, b), mid(b, c), mid(c, a)) for (a, b, c) in triangles]
    return v, midnodes
end

_unit(p) = p ./ norm(p)

"Unit sphere from an icosahedron subdivided `nsub` times (10*4^nsub + 2 vertices)."
function icosphere(nsub)
    v, t = _icosahedron()
    for _ in 1:nsub
        v, m = edge_midpoints(v, t, _unit)
        t = reduce(vcat, [[(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
                          for ((a, b, c), (ab, bc, ca)) in zip(t, m)])
    end
    return (vertices = v, triangles = t, project = _unit)
end

function ellipsoid(nsub; a = 1.0, b = 0.8, c = 0.6)
    s = icosphere(nsub)
    project(p) = p ./ norm(p ./ (a, b, c))
    return (vertices = [p .* (a, b, c) for p in s.vertices], triangles = s.triangles, project = project)
end

# Real spherical harmonics of degree 2 to 4, unnormalised, on a unit vector.
# Fixed coefficients: the shape must not depend on a random number generator.
_blob_radius((x, y, z)) = 1 +
    0.12 * x * y + 0.08 * (x^2 - y^2) - 0.06 * (3z^2 - 1) / 2 + 0.09 * y * z +
    0.35 * x * y * z + 0.10 * (x^3 - 3x * y^2) + 0.07 * z * (5z^2 - 3) / 2 - 0.08 * y * (5z^2 - 1) / 4 +
    0.12 * (x^4 - 6x^2 * y^2 + y^4) + 0.10 * x * z * (7z^2 - 3) / 4

"""
    bumpy_blob(nsub; amplitude = 1.0)

Star-shaped genus-0 surface `r(θ, φ)` with no symmetry. `radial(θ, φ)` gives the
exact radius; `amplitude` scales the departure from the unit sphere.
"""
function bumpy_blob(nsub; amplitude = 1.0)
    r(d) = 1 + amplitude * (_blob_radius(d) - 1)
    project(p) = (d = _unit(p); r(d) .* d)
    radial(θ, φ) = r((sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ)))
    s = icosphere(nsub)
    return (vertices = [project(p) for p in s.vertices], triangles = s.triangles,
        project = project, radial = radial)
end

"Torus about the z axis with `n1` points around the hole and `n2` around the tube."
function torus_mesh(n1, n2; R = 1.0, r = 0.4)
    v = Point3[((R + r * cos(b)) * cos(a), (R + r * cos(b)) * sin(a), r * sin(b))
               for b in 2π .* (0:(n2 - 1)) ./ n2 for a in 2π .* (0:(n1 - 1)) ./ n1]
    id(i, j) = mod(i, n1) + 1 + n1 * mod(j, n2)
    t = NTuple{3, Int}[]
    for j in 0:(n2 - 1), i in 0:(n1 - 1)
        push!(t, (id(i, j), id(i + 1, j), id(i + 1, j + 1)), (id(i, j), id(i + 1, j + 1), id(i, j + 1)))
    end
    function project(p)
        c = (R .* (p[1], p[2]) ./ hypot(p[1], p[2])..., 0.0)
        return c .+ r .* _unit(p .- c)
    end
    return (vertices = v, triangles = t, project = project)
end

function triangle_areas(mesh)
    v = mesh.vertices
    return [norm(collect(v[b] .- v[a]) × collect(v[c] .- v[a])) / 2 for (a, b, c) in mesh.triangles]
end

total_area(mesh) = sum(triangle_areas(mesh))

"One third of the area of the incident triangles, per vertex."
function vertex_areas(mesh)
    A = zeros(length(mesh.vertices))
    for (t, a) in zip(mesh.triangles, triangle_areas(mesh)), i in t
        A[i] += a / 3
    end
    return A
end

"The vertices of `mesh`, displaced by up to `amount` mean edge lengths and projected back."
jitter(mesh, amount, seed) = let rng = MersenneTwister(seed),
        h = sqrt(total_area(mesh) / length(mesh.triangles) * 4 / sqrt(3))
    [mesh.project(v .+ amount * h * rand(rng) .* Tuple(normalize(randn(rng, 3)))) for v in mesh.vertices]
end

"""
    check_mesh(mesh; genus = 0)

Throw unless the mesh is closed, consistently oriented, outward (positive signed
volume) and has Euler characteristic `2 - 2genus`.
"""
function check_mesh(mesh; genus = 0)
    (; vertices, triangles) = mesh
    directed = [e for (a, b, c) in triangles for e in ((a, b), (b, c), (c, a))]
    edges = Set(directed)
    closed = length(edges) == length(directed) && all((b, a) in edges for (a, b) in edges)
    euler = length(vertices) - length(edges) ÷ 2 + length(triangles)
    volume = sum(dot(collect(vertices[a]), collect(vertices[b]) × collect(vertices[c])) for (a, b, c) in triangles) / 6
    closed || error("mesh is not closed and consistently oriented")
    euler == 2 - 2genus || error("Euler characteristic $euler, expected $(2 - 2genus)")
    volume > 0 || error("mesh is oriented inward")
    return (; closed, euler, volume, area = total_area(mesh))
end
