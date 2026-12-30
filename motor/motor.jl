# A permanent-magnet machine in two dimensions with Ferrite: rotor and stator meshes, iron
# with a saturation curve, and three ways to join them across the air gap. Unknown: axial
# vector potential A, B = (∂A/∂y, -∂A/∂x). SI units, per metre of axial length.

using Ferrite, LinearAlgebra, SparseArrays, ModesOnManifoldsCore, Printf, Statistics
using ModesOnManifoldsCore: AirGap, airgap_matrix, airgap_torque, airgap_field, airgap_energy

const μ0 = 4π * 1.0e-7
const ν0 = 1 / μ0
const IRON, AIR, NORTH, SOUTH, BLANK, SLOT = 1, 2, 3, 4, 5, 10   # BLANK: unmagnetised magnet; slot k: SLOT + k

# Marrocco's reluctivity ν/ν0 = ε + (1-ε) b^(2a) / (b^(2a) + τ), b in tesla. The constants are
# ours and invented: about 1 kA/m at 1.4 T and 12 kA/m at 1.8 T, as for a lamination steel.
const εsat, asat, τsat = 2.0e-4, 5, 4.32e4
function saturating(b2)
    s = b2^asat
    return ν0 * (εsat + (1 - εsat) * s / (s + τsat)), ν0 * (1 - εsat) * asat * b2^(asat - 1) * τsat / (s + τsat)^2
end
linear_iron(b2) = (ν0 / 1000, 0.0)

Base.@kwdef struct Machine
    pairs::Int = 2
    slots::Int = 12
    r_shaft::Float64 = 0.010     # free boundary, H_θ = 0: the shaft acts as ideal iron
    r_core::Float64 = 0.020      # magnets sit on this radius
    r_magnet::Float64 = 0.024
    r_bore::Float64 = 0.025
    r_tip::Float64 = 0.027       # bottom of the slot opening
    r_slot::Float64 = 0.040
    r_outer::Float64 = 0.048
    magnet_arc::Float64 = 0.75   # of a pole pitch
    opening::Float64 = 6 * π / 180
    slot_width::Float64 = 15 * π / 180
    remanence::Float64 = 1.2     # radial magnetisation
    μ_magnet::Float64 = 1.05
end

slot_angle(m::Machine, k) = 2π * (k - 1 / 2) / m.slots
function rotor_material(m::Machine, r, θ)
    r < m.r_core && return IRON
    r > m.r_magnet && return AIR
    pole = round(Int, θ * m.pairs / π)
    abs(θ - pole * π / m.pairs) < m.magnet_arc * π / (2m.pairs) || return AIR
    return iseven(pole) ? NORTH : SOUTH
end
function stator_material(m::Machine, r, θ)
    r < m.r_bore && return AIR
    r > m.r_slot && return IRON
    k = mod1(ceil(Int, θ * m.slots / 2π), m.slots)
    distance = abs(θ - slot_angle(m, k))
    r < m.r_tip && return distance < m.opening / 2 ? AIR : IRON
    return distance < m.slot_width / 2 ? SLOT + k : IRON
end

# Ring of `count` elements in θ between consecutive radii, with nodes on the true circles.
function ring_mesh(radii, count, degree, material, offset)
    lattice = degree == 1 ? radii : sort([radii; (radii[1:(end - 1)] .+ radii[2:end]) ./ 2])
    n = degree * count
    points = [Ferrite.Node(Vec(r * cos(t), r * sin(t))) for r in lattice for t in 2π .* (0:(n - 1)) ./ n]
    id(i, j) = offset + (i - 1) * n + mod1(j, n)
    cells, materials = Ferrite.AbstractCell[], Int[]
    for a in 1:(length(radii) - 1), e in 1:count
        i, j = degree * (a - 1) + 1, degree * (e - 1) + 1
        push!(
            cells, degree == 1 ? Quadrilateral((id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))) :
                QuadraticQuadrilateral(
                    (
                        id(i, j), id(i + 2, j), id(i + 2, j + 2), id(i, j + 2),
                        id(i + 1, j), id(i + 2, j + 1), id(i + 1, j + 2), id(i, j + 1), id(i + 1, j + 1),
                    )
                )
        )
        push!(materials, material((radii[a] + radii[a + 1]) / 2, 2π * (e - 1 / 2) / count))
    end
    circle(i) = [id(i, j) for j in 1:n]
    return points, cells, materials, circle(1), circle(length(lattice))
end

subdivide(corners, counts) = unique(reduce(vcat, [collect(range(corners[i], corners[i + 1]; length = counts[i] + 1)) for i in eachindex(counts)]))

# The two finite element bodies in one system of equations, without the gap r1 < r < r2.
struct Model{DH, C, CH, F}
    machine::Machine
    degree::Int
    dh::DH
    cv::C
    ch::CH
    materials::Vector{Int}
    rotor::Vector{Int}        # dofs on the inner circle, by angle in the rotor frame
    stator::Vector{Int}       # dofs on the outer circle
    r1::Float64
    r2::Float64
    iron::F
    node_dof::Vector{Int}     # rotor nodes first, rings from the inside out, by angle
end

function Model(m::Machine, rotor_radii, stator_radii, n_rotor, n_stator; degree = 1, iron = linear_iron, materials = (rotor_material, stator_material), fixed_outer = true)
    pr, cr, mr, _, ring1 = ring_mesh(rotor_radii, n_rotor, degree, (r, θ) -> materials[1](m, r, θ), 0)
    ps, cs, ms, ring2, wall = ring_mesh(stator_radii, n_stator, degree, (r, θ) -> materials[2](m, r, θ), length(pr))
    grid = Grid(identity.([cr; cs]), [pr; ps])
    fixed_outer && addnodeset!(grid, "wall", Set(wall))
    ip = Lagrange{RefQuadrilateral, degree}()
    dh = DofHandler(grid)
    add!(dh, :A, ip)
    close!(dh)
    cv = CellValues(QuadratureRule{RefQuadrilateral}(degree + 1), ip, ip)
    dof = zeros(Int, getnnodes(grid))          # same Lagrange nodes for geometry and field
    for cell in CellIterator(dh)
        dof[getnodes(cell)] .= celldofs(cell)
    end
    ch = ConstraintHandler(dh)
    fixed_outer && add!(ch, Dirichlet(:A, getnodeset(grid, "wall"), (x, t) -> 0.0))
    close!(ch)
    Ferrite.update!(ch, 0.0)
    return Model(m, degree, dh, cv, ch, [mr; ms], dof[ring1], dof[ring2], rotor_radii[end], stator_radii[1], iron, dof)
end

# `refine` scales every count. `gap_layers` element layers stay in the finite element meshes
# on each side; with 0 the circles are the magnet surface and the bore.
function motor_model(m::Machine = Machine(); refine = 1, n_rotor = 160 * refine, n_stator = 240 * refine, gap_layers = 1, options...)
    third = (m.r_bore - m.r_magnet) / 3
    r1, r2 = gap_layers == 0 ? (m.r_magnet, m.r_bore) : (m.r_magnet + third, m.r_bore - third)
    rotor = subdivide([m.r_shaft, m.r_core, m.r_magnet], [4refine, 3refine])
    stator = subdivide([m.r_bore, m.r_tip, m.r_slot, m.r_outer], [2refine, 5refine, 3refine])
    if gap_layers > 0
        rotor = [rotor; range(m.r_magnet, r1; length = gap_layers + 1)[2:end]]
        stator = [range(r2, m.r_bore; length = gap_layers + 1)[1:(end - 1)]; stator]
    end
    return Model(m, rotor, stator, n_rotor, n_stator; options...)
end

Ferrite.ndofs(model::Model) = ndofs(model.dh)
circle_dofs(model) = [model.rotor; model.stator]
circle_angles(n) = 2π .* (0:(n - 1)) ./ n
quadratic_elements(n) = mod1.(permutedims([1:2:(n - 1) 3:2:(n + 1) 2:2:n]), n)

"""
Tangent `K` and residual `g = ∫ H·B(v) - ∫ J v` of the finite element bodies at `u`, with the
axial current density `currents[k]` in slot k and the remanence scaled by `magnets`.
"""
function assemble_bodies!(K, g, model, u, currents; magnets = 1.0)
    (; cv, dh, materials, machine) = model
    n = getnbasefunctions(cv)
    Ke, ge = zeros(n, n), zeros(n)
    assembler = start_assemble(K, g)
    for cell in CellIterator(dh)
        material = materials[cellid(cell)]
        reinit!(cv, cell)
        fill!(Ke, 0)
        fill!(ge, 0)
        ue = @view u[celldofs(cell)]
        J = material > SLOT ? currents[material - SLOT] : 0.0
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            ∇A = function_gradient(cv, q, ue)
            ν, dν = material == IRON ? model.iron(∇A ⋅ ∇A) :
                material in (NORTH, SOUTH, BLANK) ? (ν0 / machine.μ_magnet, 0.0) : (ν0, 0.0)
            source = zero(∇A)            # gradient with the flux density of the remanence
            if material in (NORTH, SOUTH)
                x = spatial_coordinate(cv, q, getcoordinates(cell))
                b = x / norm(x) * (material == NORTH ? 1 : -1) * machine.remanence * magnets
                source = Vec(-b[2], b[1])
            end
            for i in 1:n
                ∇v = shape_gradient(cv, q, i)
                ge[i] += (ν * ((∇A - source) ⋅ ∇v) - J * shape_value(cv, q, i)) * dΩ
                for j in 1:n
                    ∇w = shape_gradient(cv, q, j)
                    Ke[i, j] += (ν * (∇v ⋅ ∇w) + 2dν * (∇A ⋅ ∇v) * (∇A ⋅ ∇w)) * dΩ
                end
            end
        end
        assemble!(assembler, celldofs(cell), Ke, ge)
    end
    apply_zero!(K, g, model.ch)
    return K, g
end

# Method 1: the spectral block, assembled as a dense block on the circle dofs.

struct SpectralGap{G <: AirGap}
    gap::G
    dofs::Vector{Int}
    pattern::SparseMatrixCSC{Float64, Int}
    from_bodies::Vector{Int}        # positions of the finite element entries in `pattern`
    from_gap::Matrix{Int}
end

function SpectralGap(model::Model, orders)
    nr, ns = length(model.rotor), length(model.stator)
    elements = model.degree == 1 ? (nothing, nothing) : (quadratic_elements(nr), quadratic_elements(ns))
    gap = AirGap(circle_angles(nr), circle_angles(ns), model.r1, model.r2; orders, rotor_elements = elements[1], stator_elements = elements[2])
    dofs = circle_dofs(model)
    K = allocate_matrix(model.dh, model.ch)
    K.nzval .= 1                    # sparse addition drops stored zeros
    rows, cols = repeat(dofs, length(dofs)), repeat(dofs; inner = length(dofs))
    pattern = K + sparse(rows, cols, ones(length(rows)), size(K)...)
    position(i, j) = pattern.colptr[j] - 1 + searchsortedfirst(view(pattern.rowval, nzrange(pattern, j)), i)
    I, J, _ = findnz(K)
    pattern = SparseMatrixCSC(size(K)..., pattern.colptr, pattern.rowval, zeros(nnz(pattern)))
    return SpectralGap(gap, dofs, pattern, position.(I, J), [position(i, j) for i in dofs, j in dofs])
end

gap_operator(s::SpectralGap, α) = airgap_matrix(s.gap, α)
function add_gap!(s::SpectralGap, Kgap, K, g, u)
    A = s.pattern
    fill!(A.nzval, 0)
    A.nzval[s.from_bodies] .= K.nzval
    A.nzval[s.from_gap] .+= Kgap
    g[s.dofs] .+= Kgap * u[s.dofs]
    return A
end
split_circles(s, u) = (u[s.dofs[1:size(s.gap.rotor, 2)]], u[s.dofs[(size(s.gap.rotor, 2) + 1):end]])
torque(s::SpectralGap, u, α) = airgap_torque(s.gap, split_circles(s, u)..., α)
radial_flux_density(s::SpectralGap, u, α, r, θ) = airgap_field(s.gap, split_circles(s, u)..., α, r, θ).Br

# Method 2: a moving band, one layer of linear triangles meshed anew at each angle.

struct MovingBand{M <: Model}
    model::M
end
struct SlidingBand{M <: Model}      # see method 3
    model::M
end

# Walks around the gap and closes each quadrilateral with its shorter diagonal.
function band_triangles(model, α)
    nr, ns = length(model.rotor), length(model.stator)
    δr, δs = 2π / nr, 2π / ns
    point(r, t) = (r * cos(t), r * sin(t))
    inner(i) = point(model.r1, α + i * δr)
    start = round(Int, α / δs)
    outer(j) = point(model.r2, (start + j) * δs)
    distance(p, q) = hypot(p[1] - q[1], p[2] - q[2])
    triangles = Tuple{NTuple{3, Int}, NTuple{3, NTuple{2, Float64}}}[]
    rotor(i) = model.rotor[mod1(i + 1, nr)]
    stator(j) = model.stator[mod1(start + j + 1, ns)]
    i = j = 0
    while i < nr || j < ns
        if j == ns || (i < nr && distance(inner(i + 1), outer(j)) <= distance(inner(i), outer(j + 1)))
            push!(triangles, ((rotor(i), stator(j), rotor(i + 1)), (inner(i), outer(j), inner(i + 1))))
            i += 1
        else
            push!(triangles, ((rotor(i), stator(j), stator(j + 1)), (inner(i), outer(j), outer(j + 1))))
            j += 1
        end
    end
    return triangles
end

# Area and the constant gradients of the three hat functions.
function triangle_gradients(((x1, y1), (x2, y2), (x3, y3)))
    double = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    return abs(double) / 2, ((y2 - y3, x3 - x2) ./ double, (y3 - y1, x1 - x3) ./ double, (y1 - y2, x2 - x1) ./ double)
end

function gap_operator(b::MovingBand, α)
    I, J, V = Int[], Int[], Float64[]
    for (dofs, corners) in band_triangles(b.model, α)
        area, ∇ = triangle_gradients(corners)
        for a in 1:3, c in 1:3
            push!(I, dofs[a]); push!(J, dofs[c])
            push!(V, ν0 * area * (∇[a][1] * ∇[c][1] + ∇[a][2] * ∇[c][2]))
        end
    end
    n = ndofs(b.model)
    return sparse(I, J, V, n, n)
end
function add_gap!(::Union{MovingBand, SlidingBand}, Kgap, K, g, u)
    mul!(g, Kgap, u, 1, 1)
    return K + Kgap
end

band_gradient(u, dofs, ∇) = (sum(u[dofs[a]] * ∇[a][1] for a in 1:3), sum(u[dofs[a]] * ∇[a][2] for a in 1:3))

# Arkkio's formula: the Maxwell stress averaged over the band. B is constant on a triangle and
# r B_r B_θ is integrated with the three edge midpoints.
function torque(b::MovingBand, u, α)
    total = 0.0
    for (dofs, corners) in band_triangles(b.model, α)
        area, ∇ = triangle_gradients(corners)
        gx, gy = band_gradient(u, dofs, ∇)
        for (p, q) in ((1, 2), (2, 3), (3, 1))
            x, y = (corners[p] .+ corners[q]) ./ 2
            r = hypot(x, y)
            total += area / 3 * r * (gy * x - gx * y) * (-gy * y - gx * x) / r^2     # r B_r B_θ
        end
    end
    return ν0 * total / (b.model.r2 - b.model.r1)
end

function radial_flux_density(b::MovingBand, u, α, r, θ)
    triangles = band_triangles(b.model, α)
    return map(θ) do t
        x, y = r * cos(t), r * sin(t)
        for (dofs, corners) in triangles
            _, ∇ = triangle_gradients(corners)
            barycentric(a) = 1 / 3 + ∇[a][1] * (x - sum(first, corners) / 3) + ∇[a][2] * (y - sum(last, corners) / 3)
            all(a -> barycentric(a) >= -1.0e-9, 1:3) || continue
            gx, gy = band_gradient(u, dofs, ∇)
            return (gy * x - gx * y) / r
        end
        error("point outside the band")
    end
end

# Method 3: the sliding band of FEMM (Meeker, femm.info/wiki/SlidingBand). A fixed ring of
# quadrilaterals fills the gap; its nodal values are interpolated from the evenly spaced nodes
# of either circle by cubic Hermite splines with centred differences, so the matrix is once
# continuously differentiable in α. Bilinear elements in (ln r, θ), one per stator edge.

# Weights and their derivatives in t of the values at -1, 0, 1, 2 for a point t in [0, 1].
hermite(t) = ((-t^3 + 2t^2 - t) / 2, (3t^3 - 5t^2 + 2) / 2, (-3t^3 + 4t^2 + t) / 2, (t^3 - t^2) / 2)
dhermite(t) = ((-3t^2 + 4t - 1) / 2, (9t^2 - 10t) / 2, (-9t^2 + 8t + 1) / 2, (3t^2 - 2t) / 2)

# Values at the band's nodes from all dofs: inner ring, then outer ring. With `derivative` in α.
function band_interpolation(b::SlidingBand, α; derivative = false)
    (; rotor, stator) = b.model
    n, nr = length(stator), length(rotor)
    I, J, V = Int[], Int[], Float64[]
    for k in 1:n
        position = ((k - 1) * 2π / n - α) / (2π / nr)
        cell = floor(Int, position)
        weights = derivative ? dhermite(position - cell) .* (-nr / 2π) : hermite(position - cell)
        for (a, w) in enumerate(weights)
            push!(I, k); push!(J, rotor[mod1(cell + a - 1, nr)]); push!(V, w)
        end
        derivative || (push!(I, n + k); push!(J, stator[k]); push!(V, 1.0))
    end
    return sparse(I, J, V, 2n, ndofs(b.model))
end

function band_stiffness(b::SlidingBand)
    n, δs = length(b.model.stator), log(b.model.r2 / b.model.r1)
    stiffness(h) = [1 -1; -1 1] ./ h
    mass(h) = [2 1; 1 2] .* (h / 6)
    Ke = ν0 .* (kron(stiffness(δs), mass(2π / n)) .+ kron(mass(δs), stiffness(2π / n)))
    I, J, V = Int[], Int[], Float64[]
    for k in 1:n
        nodes_k = (k, mod1(k + 1, n), n + k, n + mod1(k + 1, n))
        for a in 1:4, c in 1:4
            push!(I, nodes_k[a]); push!(J, nodes_k[c]); push!(V, Ke[a, c])
        end
    end
    return sparse(I, J, V, 2n, 2n)
end

function gap_operator(b::SlidingBand, α)
    P = band_interpolation(b, α)
    K = P' * band_stiffness(b) * P
    return (K + K') / 2
end
# Virtual work: the exact derivative of the band's energy.
torque(b::SlidingBand, u, α) =
    -dot(band_interpolation(b, α; derivative = true) * u, band_stiffness(b) * (band_interpolation(b, α) * u))

function radial_flux_density(b::SlidingBand, u, α, r, θ)
    n = length(b.model.stator)
    v = band_interpolation(b, α) * u
    outer = log(r / b.model.r1) / log(b.model.r2 / b.model.r1)
    A(k) = (1 - outer) * v[mod1(k, n)] + outer * v[n + mod1(k, n)]
    return map(t -> (k = floor(Int, mod(t, 2π) / 2π * n) + 1; (A(k + 1) - A(k)) / (r * 2π / n)), θ)
end

"""
Balanced sinusoidal three-phase currents in a winding with one slot per pole and phase, in phase
with the magnets, so that the torque on the rotor is positive.
"""
slot_currents(m::Machine, amplitude, α) = [-amplitude * cos(m.pairs * (slot_angle(m, k) - α)) for k in 1:m.slots]

"Buffers that are kept from one rotor position to the next, and seconds spent per phase."
mutable struct Workspace
    K::SparseMatrixCSC{Float64, Int}
    factor::Any
    assembly::Float64
    gap::Float64
    linear_solve::Float64
end
Workspace(model::Model) = Workspace(allocate_matrix(model.dh, model.ch), nothing, 0.0, 0.0, 0.0)

"""
Potential at one rotor angle by Newton iterations with step halving, from the initial guess
`u`. The block has a fixed sparsity pattern, so its symbolic factorisation is done once; the
band has a new pattern at each angle.
"""
function solve_position(
        model::Model, method, α; currents = zeros(model.machine.slots), magnets = 1.0, u = zeros(ndofs(model)),
        workspace = Workspace(model), tolerance = 1.0e-10 * ν0, maxiter = 60, pin = 0,
    )
    g = zeros(ndofs(model))
    workspace.gap += @elapsed Kgap = gap_operator(method, α)
    function evaluate!(v)
        workspace.assembly += @elapsed assemble_bodies!(workspace.K, g, model, v, currents; magnets)
        workspace.gap += @elapsed A = add_gap!(method, Kgap, workspace.K, g, v)
        return A
    end
    u = copy(u)
    A = evaluate!(u)
    residual, fresh = norm(g), true
    for iteration in 0:maxiter
        residual <= tolerance && return (; u, iterations = iteration)
        pin > 0 && (A[pin, pin] *= 2)       # fixes the constant if nothing else does
        workspace.linear_solve += @elapsed begin
            if workspace.factor !== nothing && (method isa SpectralGap || !fresh)
                cholesky!(workspace.factor, Symmetric(A))
            else
                workspace.factor = cholesky(Symmetric(A))
            end
            step = workspace.factor \ g
        end
        fresh, damping = false, 1.0
        while true
            trial = u .- damping .* step
            A = evaluate!(trial)
            if norm(g) < (1 - damping / 10) * residual || damping < 1.0e-3
                u, residual = trial, norm(g)
                break
            end
            damping /= 2
        end
    end
    error("no convergence at α = $α, residual $residual")
end

"Torque at each angle, warm-started from the previous one. `currents(α)` gives the slot currents."
function torque_curve(model, method, angles; currents = α -> zeros(model.machine.slots))
    workspace, u = Workspace(model), zeros(ndofs(model))
    solve_position(model, method, angles[1]; currents = currents(angles[1]), workspace)     # compiles
    workspace = Workspace(model)
    torques, iterations, seconds = Float64[], Int[], Float64[]
    for α in angles
        elapsed = @elapsed begin
            s = solve_position(model, method, α; currents = currents(α), u, workspace)
            u = s.u
            push!(torques, torque(method, u, α))
        end
        push!(iterations, s.iterations)
        push!(seconds, elapsed)
    end
    phases = (; workspace.assembly, workspace.gap, workspace.linear_solve)
    return (; torques, iterations, seconds, phases = map(t -> t / length(angles), phases), u)
end

# Linear iron: the bodies are condensed once to the dofs on the two circles, and a rotor angle
# then costs one dense solve of that size. This works for any gap operator.

struct Condensed
    model::Model
    stiffness::Matrix{Float64}
    loads::Matrix{Float64}      # one column per load case
end

"`cases`: vector of `(currents, magnets)`."
function condense(model::Model, cases)
    n = ndofs(model)
    K = allocate_matrix(model.dh, model.ch)
    G = zeros(n, length(cases))
    for (k, (currents, magnets)) in enumerate(cases)
        g = zeros(n)
        assemble_bodies!(K, g, model, zeros(n), currents; magnets)
        G[:, k] .= .-g
    end
    B = circle_dofs(model)
    I = setdiff(1:n, B)
    F = cholesky(Symmetric(K[I, I]))
    KIB = K[I, B]
    X = F \ [Matrix(KIB) G[I, :]]
    reduced = [Matrix(K[B, B]) G[B, :]] .- KIB' * X
    return Condensed(model, Symmetric(reduced[:, 1:length(B)]), reduced[:, (length(B) + 1):end])
end

gap_matrix(s::SpectralGap, α) = gap_operator(s, α)
gap_matrix(b::Union{MovingBand, SlidingBand}, α) = Matrix(gap_operator(b, α)[circle_dofs(b.model), circle_dofs(b.model)])

"Potentials on all dofs, zero away from the circles: enough for torque and gap field."
function solve_position(c::Condensed, method, α, weights)
    u = zeros(ndofs(c.model))
    u[circle_dofs(c.model)] = cholesky!(Symmetric(c.stiffness .+ gap_matrix(method, α))) \ (c.loads * weights)
    return u
end

# The linear system with explicit modal unknowns instead of a dense gap block, in two forms.

"`[u; q; h]` with amplitudes and their fluxes: `K u + B'h = load`, `B u - q = 0`, `G(α) q - h = 0`."
function amplitude_flux_system(s::SpectralGap, K, α)
    p = airgap_ports(s.gap)
    M, n = length(p.orders), size(K, 1)
    B = [modal_trace(p.B_rotor, s.dofs[1:size(p.B_rotor, 2)], n); modal_trace(p.B_stator, s.dofs[(size(p.B_rotor, 2) + 1):end], n)]
    unit = sparse(1.0I, 4M, 4M)
    return [K spzeros(n, 4M) B'; B -unit spzeros(4M, 4M); spzeros(4M, n) turned_pairs(p.g_self, p.g_mutual, p.orders, α) -unit]
end

"`[u; h]` with the fluxes only, symmetric: `K u + B'h = load`, `B u - G(α)⁻¹ h = 0`."
function flux_system(s::SpectralGap, K, α)
    p = airgap_ports(s.gap)
    M, n = length(p.orders), size(K, 1)
    Br = modal_trace(p.B_rotor, s.dofs[1:size(p.B_rotor, 2)], n)
    Bs = modal_trace(p.B_stator, s.dofs[(size(p.B_rotor, 2) + 1):end], n)
    keep = findall(>(0), p.orders)
    m, rows = p.orders[keep], [keep; M .+ keep]
    scale = (p.reluctivity .* m) .^ 2
    B, H = [Br[rows, :]; Bs[rows, :]], turned_pairs(p.g_self[keep] ./ scale, -p.g_mutual[keep] ./ scale, m, α)
    if first(p.orders) == 0     # G is singular for m = 0: one flux, from rotor to stator
        B, H = [B; Br[1:1, :] - Bs[1:1, :]], blockdiag(H, sparse([1], [1], [1 / p.g_self[1]]))
    end
    return [K B'; B -H]
end

function modal_trace(B, dofs, n)
    out = spzeros(size(B, 1), n)
    out[:, dofs] = B
    return out
end
function turned_pairs(own, mutual, m, α)
    c, z = spdiagm(mutual .* cos.(m .* α)), spdiagm(mutual .* sin.(m .* α))
    turn, own = [c -z; z c], spdiagm([own; own])
    return [own turn'; turn own]
end

"Largest flux density in the iron at the quadrature points."
function peak_iron_flux_density(model, u)
    peak = 0.0
    for cell in CellIterator(model.dh)
        model.materials[cellid(cell)] == IRON || continue
        reinit!(model.cv, cell)
        for q in 1:getnquadpoints(model.cv)
            peak = max(peak, norm(function_gradient(model.cv, q, u[celldofs(cell)])))
        end
    end
    return peak
end
