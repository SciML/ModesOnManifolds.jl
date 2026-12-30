# Surface FEM with Ferrite: embedded triangles (3D nodes, 2D reference shape).
# Ferrite computes shape gradients with the pseudo-inverse of the 3x2 Jacobian,
# which makes `∇N_i ⋅ ∇N_j` the Laplace–Beltrami form.
#
# Every nodal vector returned here is in NODE order: entry i belongs to
# `fem.coords[i]`, and the first `fem.nvertices` entries are the mesh vertices in
# mesh order (P2 edge midpoints follow).

using Ferrite, SparseArrays, LinearAlgebra
# names that SciML or Makie also export
using Ferrite: reinit!, Vec, Triangle, QuadraticTriangle, Grid, Node
include(joinpath(@__DIR__, "..", "meshes.jl"))

struct SurfaceFEM{IP, P}
    M::SparseMatrixCSC{Float64, Int}
    K::SparseMatrixCSC{Float64, Int}
    coords::Vector{Point3}
    cells::Vector{Vector{Int}}
    ip::IP
    project::P
    order::Int
    nvertices::Int
    assembly_time::Float64
end

ndofs_fem(fem::SurfaceFEM) = length(fem.coords)
vertex_values(fem::SurfaceFEM, u) = u[1:fem.nvertices]
nodal(fem::SurfaceFEM, f::Function) = [float(f(p)) for p in fem.coords]
nodal(::SurfaceFEM, u::AbstractVector) = collect(float.(u))

_vec(p) = Vec{3, Float64}(p)

function _assemble(mesh, order, curved)
    project = curved ? mesh.project : identity
    if order == 1
        coords = mesh.vertices
        cells = [Triangle(t) for t in mesh.triangles]
    else
        coords, mids = edge_midpoints(mesh.vertices, mesh.triangles, project)
        cells = [QuadraticTriangle((t..., m...)) for (t, m) in zip(mesh.triangles, mids)]
    end
    grid = Grid(cells, [Node(_vec(p)) for p in coords])
    ip = Lagrange{RefTriangle, order}()
    cv = CellValues(QuadratureRule{RefTriangle}(2order + 1), ip, ip^3)
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
    M, K = allocate_matrix(dh), allocate_matrix(dh)
    am, ak = start_assemble(M), start_assemble(K)
    n = getnbasefunctions(cv)
    Me, Ke = zeros(n, n), zeros(n, n)
    dofofnode = zeros(Int, length(coords))
    for cell in CellIterator(dh)
        reinit!(cv, cell)
        fill!(Me, 0)
        fill!(Ke, 0)
        for q in 1:getnquadpoints(cv)
            dΓ = getdetJdV(cv, q)
            for i in 1:n, j in 1:n
                Me[i, j] += shape_value(cv, q, i) * shape_value(cv, q, j) * dΓ
                Ke[i, j] += shape_gradient(cv, q, i) ⋅ shape_gradient(cv, q, j) * dΓ
            end
        end
        assemble!(am, celldofs(cell), Me)
        assemble!(ak, celldofs(cell), Ke)
        # local node order equals local dof order for Lagrange P1 and P2 triangles
        dofofnode[collect(getnodes(cell))] .= celldofs(cell)
    end
    nodes = [collect(c.nodes) for c in cells]
    return M[dofofnode, dofofnode], K[dofofnode, dofofnode], coords, nodes, ip
end

"""
    assemble_surface(mesh; order = 1, curved = true) -> SurfaceFEM

Mass matrix `M`, stiffness matrix `K` (of `-Δ_s`) and node coordinates. With
`order = 2` and `curved = true` the edge midpoints lie on the exact surface
(isoparametric quadratic triangles); with `curved = false` the triangles stay
flat and accuracy is limited to second order by the geometry.
"""
function assemble_surface(mesh; order = 1, curved = true)
    order in (1, 2) || throw(ArgumentError("order must be 1 or 2"))
    # compile, including the specialisation on `mesh.project`
    one = mesh.vertices[collect(mesh.triangles[1])]
    _assemble((vertices = one, triangles = [(1, 2, 3)], project = mesh.project), order, curved)
    t = @elapsed M, K, coords, cells, ip = _assemble(mesh, order, curved)
    return SurfaceFEM(M, K, coords, cells, ip, mesh.project, order, length(mesh.vertices), t)
end

"""
    l2_error(fem, u, exact; relative = true)

L² norm over the discrete surface of `u_h - exact(project(x))`, by quadrature of
degree higher than the assembly rule.
"""
function l2_error(fem::SurfaceFEM, u, exact; relative = true)
    cv = CellValues(QuadratureRule{RefTriangle}(2fem.order + 4), fem.ip, fem.ip^3)
    err = ref = 0.0
    for nodes in fem.cells
        x = [_vec(fem.coords[i]) for i in nodes]
        reinit!(cv, x)
        ue = u[nodes]
        for q in 1:getnquadpoints(cv)
            exact_q = exact(fem.project(Tuple(spatial_coordinate(cv, q, x))))
            err += abs2(function_value(cv, q, ue) - exact_q) * getdetJdV(cv, q)
            ref += abs2(exact_q) * getdetJdV(cv, q)
        end
    end
    return relative ? sqrt(err / ref) : sqrt(err)
end

# closest point of one (possibly curved) element to `p` by Gauss–Newton
function _locate(ip, x, p)
    ξ = Vec{2, Float64}((1 / 3, 1 / 3))
    for _ in 1:8
        J, y = Ferrite.calculate_jacobian_and_spatial_coordinate(ip, ξ, x)
        a, b = ξ + Ferrite.calculate_Jinv(J) ⋅ (p - y)
        c = max(1 - a - b, 0.0)
        a, b = max(a, 0.0), max(b, 0.0)
        ξ = Vec{2, Float64}((a, b)) / (a + b + c)
    end
    _, y = Ferrite.calculate_jacobian_and_spatial_coordinate(ip, ξ, x)
    return ξ, norm(p - y)
end

"""
    sampler(fem, points) -> S::SparseMatrixCSC

Interpolation matrix from nodal values to arbitrary points on (or near) the
surface: `S * u` evaluates the FEM solution at each point's closest point on the
discrete surface.
"""
function sampler(fem::SurfaceFEM, points)
    tree = Ferrite.KDTree([_vec(p) for p in fem.coords[1:fem.nvertices]])
    cells_of = [Int[] for _ in 1:fem.nvertices]
    for (c, nodes) in enumerate(fem.cells), i in 1:3
        push!(cells_of[nodes[i]], c)
    end
    I, J, V = Int[], Int[], Float64[]
    for (row, point) in enumerate(points)
        p = _vec(point)
        near, _ = Ferrite.knn(tree, p, 3)
        best = (Inf, 0, zero(Vec{2, Float64}))
        for c in unique(reduce(vcat, cells_of[near]))
            ξ, d = _locate(fem.ip, [_vec(fem.coords[i]) for i in fem.cells[c]], p)
            d < best[1] && (best = (d, c, ξ))
        end
        _, c, ξ = best
        for (j, node) in enumerate(fem.cells[c])
            push!(I, row)
            push!(J, node)
            push!(V, Ferrite.reference_shape_value(fem.ip, ξ, j))
        end
    end
    return sparse(I, J, V, length(points), ndofs_fem(fem))
end
