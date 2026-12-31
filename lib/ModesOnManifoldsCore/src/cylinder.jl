# Finite solid cylinder {r <= R, 0 <= z <= H} with anisotropic conduction
#
#     c ∂t T = k_r (T_rr + T_r/r + T_θθ/r²) + k_z T_zz + q,    k n·∇T + h_f (T - g_f) = 0,
#
# with a different constant h_f in [0, Inf] on the side, the base and the top.
#
#     T = Σ a[n, j, m+1] R_mn(r) Z_j(z) e^{imθ}/√(2π)
#
# As in ball.jl this is a Galerkin method on polynomials, here of total degree <= N in
# (x, y) times degree <= J in z, whose operator is diagonalised once. Each h_f is
# constant on its face, so the weak form is a Kronecker sum,
#
#     K_disc(m) ⊗ M_slab + M_disc(m) ⊗ K_slab,
#
# where the side term belongs to K_disc and the two end terms to K_slab. Diagonalising
# a small disc problem per order m and one slab problem gives eigenvalues
# -(k_r λ_mn + k_z μ_j)/c and an L²-orthonormal basis.
#
# Both one-dimensional spaces consist of wall functions, one per wall and equal to 1
# there, and bubbles that vanish on the walls:
#
#     disc:  r^m;  (1 - r²) Q_n,  Q_n = r^m P_n^{(1, m)}(2r² - 1),
#            -Δ((1 - r²) Q_n e^{imθ}) = 4(n+1)(n+m+1) Q_n e^{imθ};
#     slab:  1 - ζ, ζ;  integrated Legendre polynomials.
#
# Stiffness is diagonal on the bubbles, and Robin terms touch only wall functions.
#
# Wall data. For finite h they are the load h/c ∮ g φ of the weak form. For h = Inf the
# wall function is dropped from the modes and T = modes + ℓ g, where ℓ is the
# polynomial with trace 1 that is L²-orthogonal to all modes. Then ∂t(ℓ g) drops out of
# the Galerkin equations: the data enter through -∫∇ℓ·∇φ alone and ∂g/∂t is never needed.
#
# Solid torus. With a periodic axis the slab factor is replaced by the circle of length H,
# whose modes 1, √2 cos(2πkζ), √2 sin(2πkζ) are known. They are kept real, so that all else
# is the same code: the ends are faces without nodes, and their loads and lifts are zero.

using FastGaussQuadrature: gausslobatto, gaussradau
using LinearAlgebra: Diagonal, Symmetric, diag, eigen, I, mul!

export CylinderDomain, cylinder_problem, cylinder_imex
export modal_system, pack_state, unpack_state, face_nodes, wall_operator, source_operator, source_load
export heat_operator, face_flow, temperature_operator, face_temperature_operator, flux_operator
export wall_feedthrough, flux_feedthrough, discarded_orders
export CylinderBasis, cylinder_ports, sample_operator, truncation_bound

struct CylinderDomain <: AbstractSpectralDomain
    M::Int
    N::Int
    J::Int
    nr::Int
    nz::Int
    nθ::Int
    radius::Float64
    height::Float64
    k_r::Float64
    k_z::Float64
    heat_capacity::Float64
    h_side::Float64
    h_base::Float64
    h_top::Float64
    periodic::Bool
end

"""
    CylinderDomain(M, N, J; radius = 1, height = 1, k_r = 1, k_z = k_r, heat_capacity = 1,
                   h_side = 0, h_base = 0, h_top = 0, periodic = false, oversample = 1)

Solid cylinder with angular orders up to `M`, polynomials of total degree `N >= M` in
`(x, y)` and of degree `J` in `z`. `h_*` are the heat transfer coefficients of `k n·∇T +
h (T - g) = 0`: 0 is insulated and `Inf` a fixed temperature. `heat_capacity` is per
volume. `oversample = (p+1)/2` dealiases a degree-`p` polynomial nonlinearity.

Grid arrays are `(nr, nz, nθ)` and contain all walls: the side is `u[end, :, :]`, the
base `u[:, 1, :]` and the top `u[:, end, :]`. No node is on the axis.

`periodic = true` joins the ends to the flat solid torus, disc × circle of length `height`.
`J` is then the highest wavenumber in `z`, the axial modes are `1, cos(2πz/H), sin(2πz/H),
cos(4πz/H), ...` in this order, the `nz` nodes are equispaced from `z = 0`, and `:side` is
the only face. The axial modes are applied as a matrix, without an FFT in `z`, and
`derivative_symbols` has no `∂z`: advection along `z` belongs in the nonlinear part. This is
not the ring in space, whose metric depends on the distance from its axis: see
`SolidTorusDomain`.
"""
function CylinderDomain(
        M::Integer, N::Integer, J::Integer; radius::Real = 1, height::Real = 1, k_r::Real = 1, k_z::Real = k_r,
        heat_capacity::Real = 1, h_side::Real = 0, h_base::Real = 0, h_top::Real = 0, periodic::Bool = false,
        oversample::Real = 1,
    )
    0 <= M <= N && N >= 2 || throw(ArgumentError("need 0 <= M <= N and N >= 2"))
    J >= (periodic ? 1 : 2) || throw(ArgumentError("need J >= 2, or J >= 1 with a periodic axis"))
    min(radius, height, k_r, k_z, heat_capacity) > 0 ||
        throw(ArgumentError("sizes, conductivities and heat capacity must be positive"))
    min(h_side, h_base, h_top) >= 0 || throw(ArgumentError("heat transfer coefficients must be non-negative"))
    periodic && !(h_base == h_top == 0) && throw(ArgumentError("a periodic axis has no base and no top"))
    oversample >= 1 || throw(ArgumentError("oversample must be >= 1"))
    nr = cld(ceil(Int, oversample * N), 2) + 1
    nz = periodic ? ceil(Int, 2 * oversample * J) + 1 : ceil(Int, oversample * J) + 2
    nθ = 2 * nextprod((2, 3, 5), cld(ceil(Int, 2 * oversample * M) + 1, 2))
    return CylinderDomain(M, N, J, nr, nz, nθ, radius, height, k_r, k_z, heat_capacity, h_side, h_base, h_top, periodic)
end

# Values and derivatives at ρ in [0, 1], one column per function: ρ^m, then the bubbles.
_cylinder_disc_functions(m, N, ρ) = _radial_polynomials(2, m, N, ρ)

_cylinder_disc_stiffness(m, N) = Matrix(Diagonal(Float64[m; [4 * (n + 1) * (n + m + 1) for n in 0:((N - m) ÷ 2 - 1)]]))

# The same at ζ in [0, 1]: 1 - ζ, ζ, then (P_k - P_{k-2}) / (2√(2k-1)), k = 2:J.
function _cylinder_slab_functions(J, ζ)
    legendre = ones(length(ζ), J + 1)
    x = 2 .* ζ .- 1
    legendre[:, 2] .= x
    for k in 2:J
        @views legendre[:, k + 1] .= ((2k - 1) .* x .* legendre[:, k] .- (k - 1) .* legendre[:, k - 1]) ./ k
    end
    P, dP = zeros(length(ζ), J + 1), zeros(length(ζ), J + 1)
    P[:, 1] .= 1 .- ζ
    P[:, 2] .= ζ
    dP[:, 1] .= -1
    dP[:, 2] .= 1
    for k in 2:J
        @views P[:, k + 1] .= (legendre[:, k + 1] .- legendre[:, k - 1]) ./ (2 * sqrt(2k - 1))
        @views dP[:, k + 1] .= sqrt(2k - 1) .* legendre[:, k]
    end
    return P, dP
end

function _cylinder_slab_stiffness(J)
    K = Matrix{Float64}(I, J + 1, J + 1)
    K[1, 2] = K[2, 1] = -1
    return K
end

# The same for the modes on the circle.
function _cylinder_circle_functions(J, ζ)
    P, dP = ones(length(ζ), 2J + 1), zeros(length(ζ), 2J + 1)
    for k in 1:J
        P[:, 2k], P[:, 2k + 1] = sqrt(2) .* cospi.(2k .* ζ), sqrt(2) .* sinpi.(2k .* ζ)
        dP[:, 2k], dP[:, 2k + 1] = -2π * k .* P[:, 2k + 1], 2π * k .* P[:, 2k]
    end
    return P, dP
end

_cylinder_axial_functions(d, ζ) = d.periodic ? _cylinder_circle_functions(d.J, ζ) : _cylinder_slab_functions(d.J, ζ)
_cylinder_axial_rule(d) = d.periodic ? ((0:(d.nz - 1)) ./ d.nz, fill(1 / d.nz, d.nz)) : _cylinder_slab_rule(d.nz)

# A diagonalised one-dimensional problem. Rows of X and lift are the polynomial basis,
# columns of load and lift the walls.
struct CylinderModes
    λ::Vector{Float64}
    X::Matrix{Float64}
    load::Matrix{Float64}         # right-hand side of each mode for unit data
    lift::Matrix{Float64}         # ℓ of the header; zero for finite Biot number
    projection::Matrix{Float64}   # L² projection of adjacent wall data, see below
    mean::Vector{Float64}         # ∫ mode
end

# `P` are values at quadrature nodes with weights `w`, `K` the stiffness without walls.
# Solves (K + walls) x = λ M x, λ ascending from >= 0.
function _cylinder_modes(P, w, stiffness, biot; conserved)
    M = P' * (w .* P)
    walls = eachindex(biot)
    finite = [isfinite(b) ? b : 0.0 for b in biot]
    K = copy(stiffness)
    for i in walls
        K[i, i] += finite[i]
    end
    free = [isfinite.(biot); trues(size(M, 1) - length(biot))]
    X = zeros(size(M, 1), count(free))
    # As M x = μ (K + M) x, which keeps the low modes accurate and is regular at λ = 0.
    A, B = M[free, free], K[free, free] .+ M[free, free]
    scale = 1 ./ sqrt.(diag(B))
    any(free) &&
        (X[free, :] = scale .* eigen(Symmetric(scale .* A .* scale'), Symmetric(scale .* B .* scale')).vectors[:, end:-1:1])
    X ./= sqrt.(sum(X .* (M * X); dims = 1))
    X = X * (3I - X' * M * X) / 2
    one_ = [ones(length(biot)); zeros(size(M, 1) - length(biot))]
    conserved && (X[:, 1] = one_ ./ sqrt(one_' * M * one_))
    # Sums of squares, so that λ has full relative accuracy for small Biot numbers too.
    λ = vec(sum(X .* (stiffness * X); dims = 1) .+ sum(finite .* X[walls, :] .^ 2; dims = 1))
    conserved && (λ[1] = 0)

    load, lift = zeros(length(λ), length(biot)), zeros(size(M, 1), length(biot))
    for i in walls
        if isfinite(biot[i])
            load[:, i] = biot[i] .* X[i, :]
        else
            overlap = X' * M[:, i]
            lift[:, i] = -X * overlap
            lift[i, i] += 1
            load[:, i] = λ .* overlap .- X' * K[:, i]
        end
    end
    # Data on a wall adjacent to these: modes, plus ℓ where the adjacent wall has fixed
    # temperature too. The rim value then comes from both faces, half from each.
    L = lift[:, isinf.(biot)]
    projection = X * X' .+ (isempty(L) ? 0 : L * ((L' * M * L) \ L') ./ 2)
    # λ ∫mode = Σ loads (test with 1): exact for all but the constant mode, and without the
    # round-off of ∫mode that λ would amplify in the energy balance.
    mean = vec(sum(load; dims = 2)) ./ λ
    conserved && (mean[1] = X[:, 1]' * M * one_)
    return CylinderModes(λ, X, load, lift, projection, mean)
end

function _cylinder_axial_modes(d)
    if d.periodic
        n = 2 * d.J + 1
        identity_, walls = Matrix{Float64}(I, n, n), zeros(n, 2)
        return CylinderModes([(2π * (j ÷ 2))^2 for j in 1:n], identity_, walls, walls, identity_, identity_[:, 1])
    end
    ζ, wζ = _cylinder_slab_rule(d.nz)
    biot_ends = [d.h_base, d.h_top] .* (d.height / d.k_z)
    P, _ = _cylinder_slab_functions(d.J, ζ)
    return _cylinder_modes(P, wζ, _cylinder_slab_stiffness(d.J), biot_ends; conserved = biot_ends == [0, 0])
end

"""
    CylinderBasis(d::CylinderDomain)

The diagonalised factors of the cylinder: `disc[m+1]` on the unit disc for angular order `m`
and `slab` on the unit interval, or circle. All that the semi-discretisation export needs, on the
host and without an FFT.
"""
struct CylinderBasis
    domain::CylinderDomain
    disc::Vector{CylinderModes}
    slab::CylinderModes
end

function CylinderBasis(d::CylinderDomain)
    ρ, wρ = _cylinder_disc_rule(d.nr)
    biot_side = d.h_side * d.radius / d.k_r
    disc = map(0:d.M) do m
        P, _ = _cylinder_disc_functions(m, d.N, ρ)
        _cylinder_modes(P, wρ, _cylinder_disc_stiffness(m, d.N), [biot_side]; conserved = m == 0 && biot_side == 0)
    end
    return CylinderBasis(d, disc, _cylinder_axial_modes(d))
end

# Gauss–Radau in ρ² for ρ dρ on [0, 1] with a node at 1, and Gauss–Lobatto on [0, 1].
function _cylinder_disc_rule(nr)
    x, w = gaussradau(nr)
    ρ = sqrt.((1 .- reverse(x)) ./ 2)
    ρ[end] = 1
    return ρ, reverse(w) ./ 4
end
function _cylinder_slab_rule(nz)
    x, w = gausslobatto(nz)
    return (x .+ 1) ./ 2, w ./ 2
end
_cylinder_angles(d) = 2π .* (0:(d.nθ - 1)) ./ d.nθ

struct CylinderPlan{T, A3, A2, C3, FP, BP, W} <: AbstractSpectralPlan
    domain::CylinderDomain
    disc::Vector{CylinderModes}   # as in CylinderBasis
    slab::CylinderModes
    radial::A3                    # (nr, n, M+1): R_mn(r)
    dradial::A3
    radial_adjoint::A3            # (n, nr, M+1), with weights
    axial::A2                     # (nz, j): Z_j(z)
    daxial::A2
    axial_adjoint::A2             # (nz, j), with weights
    angular_adjoint::A2           # (nθ, 2(M+1)): real parts of all orders, then imaginary
    side_load::A3                 # (n, 1, M+1)
    base_load::A2                 # (1, j)
    top_load::A2
    eigenvalues::A3
    dθ::C3
    r::A3
    z::A3
    θ::A3
    quadrature::A3
    rfft::FP
    brfft::BP
    grid::A3                      # scratch from here on
    fourier::C3
    slabs::A3                     # (nr, 2nz, M+1)
    mixed::A2                     # (n, 2nz)
    packed::A2                    # (n, 2j)
    dradial_adjoint::A3
    daxial_adjoint::A2
    walls::W                      # see _cylinder_wall_tables
end

coordinates(d::CylinderDomain) = (r = :radial, z = d.periodic ? :periodic : :interval, θ = :periodic)
frame(::CylinderDomain) = (r = (1, _unit_scale), z = (3, _unit_scale), θ = (2, (r, z, θ) -> r))
_to_cartesian(::CylinderDomain, r, z, θ) = (r .* cos.(θ) .* one.(z), r .* sin.(θ) .* one.(z), z .* one.(r) .* one.(θ))
function wall_faces(d::CylinderDomain)
    side = (; side = d.h_side / d.k_r)
    return d.periodic ? side : (; side..., base = d.h_base / d.k_z, top = d.h_top / d.k_z)
end
_with_walls(d::CylinderDomain, h) = _replace(d; (Symbol(:h_, face) => h[face] * (face === :side ? d.k_r : d.k_z) for face in keys(h))...)
_wall_position(d::CylinderDomain, face) = face === :side ? (1, d.radius) : (2, face === :base ? 0.0 : d.height)
function quadrature_weights(p::CylinderPlan{T}, face::Symbol) where {T}
    d = p.domain
    shape = _wall_size(p, face)
    w = face === :side ? _cylinder_axial_rule(d)[2] .* (d.height * d.radius) : _cylinder_disc_rule(d.nr)[2] .* d.radius^2
    return copyto!(similar(p.grid, shape), T.(w .* fill(2π / d.nθ, 1, d.nθ)))
end

# Tables of the uniform wall interface of walls.jl, whose data are k_n g for the heat flow. The lift
# of the side is radial(r) (axial_map g)(z), that of an end (radial_map g)(r) axial(z).
function _cylinder_wall_tables(d, disc, slab, backend)
    (; M, N, nr, nz, nθ, radius, height, k_r, k_z, heat_capacity) = d
    ρ, wρ = _cylinder_disc_rule(nr)
    ζ, wζ = _cylinder_axial_rule(d)
    P, dP = _cylinder_axial_functions(d, ζ)
    side, ends = isinf(d.h_side), isinf(d.h_base) || isinf(d.h_top)
    n = maximum(q -> length(q.λ), disc)
    side_load = zeros(n, 1, M + 1)
    end_loads = map((d.h_base, d.h_top), 1:2) do h, i
        (isinf(h) ? slab.load[:, i]' ./ height : slab.X[i, :]') .* (k_z / (heat_capacity * sqrt(height)))
    end
    radial, dradial = zeros(nr, 1, side * (M + 1)), zeros(nr, 1, side * (M + 1))
    radial_map, dradial_map = zeros(nr, nr, ends * (M + 1)), zeros(nr, nr, ends * (M + 1))
    for m in 0:M
        q = disc[m + 1]
        side_load[eachindex(q.λ), 1, m + 1] = (side ? q.load[:, 1] ./ radius : q.X[1, :]) .* (k_r / heat_capacity)
        V, dV = _cylinder_disc_functions(m, N, ρ)
        side && (radial[:, 1, m + 1] = V * q.lift; dradial[:, 1, m + 1] = dV * q.lift ./ radius)
        projection = q.projection * (V .* wρ)'
        ends && (radial_map[:, :, m + 1] = V * projection; dradial_map[:, :, m + 1] = dV * projection ./ radius)
    end
    projection = slab.projection * (P .* wζ)'
    K = 2(M + 1)
    scratch(rows) = (; grid = backend(zeros(rows, nθ)), data = backend(zeros(rows, K)), mapped = backend(zeros(rows, K)))
    return (;
        side_load = backend(side_load), base_load = backend(end_loads[1]), top_load = backend(end_loads[2]),
        radial = backend(radial), dradial = backend(dradial), axial_map = backend(P * projection), daxial_map = backend(dP * projection ./ height),
        radial_map = backend(radial_map), dradial_map = backend(dradial_map),
        axial = backend(P * slab.lift), daxial = backend(dP * slab.lift ./ height), side = scratch(nz), ends = scratch(nr),
        side_modal = backend(zeros(length(slab.λ), K)), end_modal = backend(zeros(n, 2)),
    )
end

gridsize(p::CylinderPlan) = size(p.grid)
coeffsize(p::CylinderPlan) = size(p.eigenvalues)
"`laplacian_eigenvalues(p::CylinderPlan)`: eigenvalues of the conduction operator `(k_r Δ_disc + k_z ∂zz)/c`."
laplacian_eigenvalues(p::CylinderPlan) = p.eigenvalues
derivative_symbols(p::CylinderPlan) = (; ∂θ = p.dθ)
"`nodes(p::CylinderPlan)`: `(r, z, θ)`, in the order of the grid dimensions."
nodes(p::CylinderPlan) = (p.r, p.z, p.θ)
quadrature_weights(p::CylinderPlan) = p.quadrature

function cartesian_nodes(p::CylinderPlan)
    return _to_cartesian(p.domain, nodes(p)...)
end

"""
    plan(d::CylinderDomain, ArrayType = Array, T = Float64; fft = FFTL)

Coefficients have size `(n, j, M+1)`: radial mode, axial mode, angular order. Disc and
slab modes are each in order of increasing decay rate. A plan owns scratch buffers and
must not be used from two tasks at once. `fft` is the FFT module, as for `SphereDomain`.
"""
function plan(
        d::CylinderDomain, ::Type{ArrayType} = Array, ::Type{T} = Float64; fft = FFTL,
    ) where {ArrayType <: AbstractArray, T <: AbstractFloat}
    (; M, N, nr, nz, nθ, radius, height, k_r, k_z, heat_capacity) = d
    (; disc, slab) = CylinderBasis(d)
    ρ, wρ = _cylinder_disc_rule(nr)
    ζ, wζ = _cylinder_axial_rule(d)
    P, dP = _cylinder_axial_functions(d, ζ)

    n, nj = maximum(q -> length(q.λ), disc), length(slab.λ)
    V, dV, load = zeros(nr, n, M + 1), zeros(nr, n, M + 1), zeros(n, 1, M + 1)
    λ, dθ = zeros(n, nj, M + 1), zeros(ComplexF64, n, nj, M + 1)
    for m in 0:M
        q = disc[m + 1]
        k = eachindex(q.λ)
        P_, dP_ = _cylinder_disc_functions(m, N, ρ)
        V[:, k, m + 1] = P_ * q.X ./ radius
        dV[:, k, m + 1] = dP_ * q.X ./ radius^2
        load[k, 1, m + 1] = q.load .* k_r / (heat_capacity * radius)
        λ[k, :, m + 1] = .-(k_r / radius^2 .* q.λ .+ k_z / height^2 .* slab.λ') ./ heat_capacity
        dθ[k, :, m + 1] .= im * m
    end
    Z, dZ = P * slab.X ./ sqrt(height), dP * slab.X ./ (height * sqrt(height))
    end_load(i) = reshape(slab.load[:, i], 1, :) .* (k_z / (heat_capacity * height * sqrt(height)))

    backend(x) = _table(ArrayType, T, x)
    θ = _cylinder_angles(d)
    angular = [cos.(θ .* (0:M)') -sin.(θ .* (0:M)')] .* (sqrt(2π) / nθ)
    grid = ArrayType(zeros(T, nr, nz, nθ))
    fourier = ArrayType(zeros(Complex{T}, nr, nz, nθ ÷ 2 + 1))
    rfft, brfft = _cylinder_fft_plans(grid, fourier; fft)
    fields = (
        d, disc, slab, backend(V), backend(dV), backend(permutedims(V .* (wρ .* radius^2), (2, 1, 3))),
        backend(Z), backend(dZ), backend(Z .* (wζ .* height)), backend(angular), backend(load),
        backend(end_load(1)), backend(end_load(2)), backend(λ), ArrayType(Complex{T}.(dθ)),
        backend(reshape(radius .* ρ, :, 1, 1)), backend(reshape(height .* ζ, 1, :, 1)), backend(reshape(θ, 1, 1, :)),
        backend((wρ .* radius^2) .* reshape(wζ .* height, 1, :, 1) .* (2π / nθ)), rfft, brfft, grid, fourier,
        backend(zeros(nr, 2nz, M + 1)), backend(zeros(n, 2nz)), backend(zeros(n, 2nj)),
        backend(permutedims(dV .* (wρ .* radius^2), (2, 1, 3))), backend(dZ .* (wζ .* height)), _cylinder_wall_tables(d, disc, slab, backend),
    )
    return CylinderPlan{T, typeof(fields[4]), typeof(fields[7]), typeof(fourier), typeof(rfft), typeof(brfft), typeof(fields[end])}(fields...)
end

_cylinder_fft_plans(grid, fourier; fft = FFTL) = real_plans(fft, grid, fourier, 3)

# The real and the imaginary half of a scratch array, along `dim`.
_cylinder_halves(x, n) = (view(x, :, 1:n), view(x, :, (n + 1):(2n)))

function analyze!(a, p::CylinderPlan, u)
    _check_sizes(p, u, a)
    return _cylinder_analyze!(a, p, u, p.radial_adjoint, p.axial_adjoint)
end
function _cylinder_analyze!(a, p::CylinderPlan{T}, u, radial_adjoint, axial_adjoint) where {T}
    _, nz, nθ = gridsize(p)
    _, nj, orders = coeffsize(p)
    p.grid .= u
    mul!(p.fourier, p.rfft, p.grid)
    spectrum = view(p.fourier, :, :, 1:orders)
    scale = T(sqrt(2π) / nθ)
    view(p.slabs, :, 1:nz, :) .= scale .* real.(spectrum)
    view(p.slabs, :, (nz + 1):(2nz), :) .= scale .* imag.(spectrum)
    mixed, packed = _cylinder_halves(p.mixed, nz), _cylinder_halves(p.packed, nj)
    for i in 1:orders
        mul!(p.mixed, view(radial_adjoint, :, :, i), view(p.slabs, :, :, i))
        mul!(packed[1], mixed[1], axial_adjoint)
        mul!(packed[2], mixed[2], axial_adjoint)
        view(a, :, :, i) .= complex.(packed[1], packed[2])
    end
    return a
end

function _cylinder_synthesize!(u, p::CylinderPlan{T}, a, radial, axial) where {T}
    _, nz, _ = gridsize(p)
    _, nj, orders = coeffsize(p)
    mixed, packed = _cylinder_halves(p.mixed, nz), _cylinder_halves(p.packed, nj)
    for i in 1:orders
        packed[1] .= real.(view(a, :, :, i))
        packed[2] .= imag.(view(a, :, :, i))
        mul!(mixed[1], packed[1], transpose(axial))
        mul!(mixed[2], packed[2], transpose(axial))
        mul!(view(p.slabs, :, :, i), view(radial, :, :, i), p.mixed)
    end
    return _cylinder_to_grid!(u, p)
end

# Grid values of the angular coefficients in `p.slabs`.
function _cylinder_to_grid!(u, p::CylinderPlan{T}) where {T}
    _, nz, _ = gridsize(p)
    orders = coeffsize(p)[3]
    fill!(p.fourier, 0)
    scale = T(1 / sqrt(2π))
    view(p.fourier, :, :, 1:orders) .= scale .* complex.(view(p.slabs, :, 1:nz, :), view(p.slabs, :, (nz + 1):(2nz), :))
    mul!(p.grid, p.brfft, p.fourier)
    u .= p.grid
    return u
end

function synthesize!(u, p::CylinderPlan, a)
    _check_sizes(p, u, a)
    return _cylinder_synthesize!(u, p, a, p.radial, p.axial)
end

"`analyze(p::CylinderPlan, u)`: L² projection of `u` onto the modes, which vanish on faces with `h = Inf`."
analyze(p::CylinderPlan, u)

"`gradient(p::CylinderPlan, a)`: grid components `(∂r, ∂θ/r, ∂z)`, in the order `(e_r, e_θ, e_z)`."
function gradient(p::CylinderPlan{T}, a) where {T}
    grid() = similar(a, T, gridsize(p))
    vθ = _cylinder_synthesize!(grid(), p, p.dθ .* a, p.radial, p.axial)
    vθ ./= p.r
    return _cylinder_synthesize!(grid(), p, a, p.dradial, p.axial), vθ, _cylinder_synthesize!(grid(), p, a, p.radial, p.daxial)
end

"""
    divergence(p::CylinderPlan, v; noflux = false)

Coefficients of the projection of `div v`, for `v` on the grid in the frame of `gradient`, in the
weak form of `divergence(p::BallPlan, v)`.
"""
function divergence(p::CylinderPlan{T}, (vr, vθ, vz)::NTuple{3, AbstractArray}; noflux::Bool = false) where {T}
    d, component = p.domain, similar(p.dθ)
    out = p.dθ .* _cylinder_analyze!(component, p, vθ ./ p.r, p.radial_adjoint, p.axial_adjoint)
    out .-= _cylinder_analyze!(component, p, vr, p.dradial_adjoint, p.axial_adjoint)
    out .-= _cylinder_analyze!(component, p, vz, p.radial_adjoint, p.daxial_adjoint)
    noflux && return out
    # Modes vanish on faces with h = Inf.
    for (face, h) in pairs(wall_faces(d))
        isfinite(h) || continue
        outward = face === :side ? view(vr, d.nr, :, :) : view(vz, :, face === :base ? 1 : d.nz, :)
        k = T(d.heat_capacity / (face === :side ? d.k_r : face === :base ? -d.k_z : d.k_z))
        _add_wall_load!(out, p, face, k .* outward)
    end
    return out
end

# Angular coefficients (points, 2(M+1)) of the data on a face, multiplied by im m if `turn`.
function _cylinder_wall_data!(p, face, g, turn = false)
    scratch, K = face === :side ? p.walls.side : p.walls.ends, p.domain.M + 1
    mul!(scratch.data, _face_data!(scratch.grid, p, face, g), p.angular_adjoint)
    turn || return scratch
    for i in 1:K
        m, re, im_, re_ = eltype(p.r)(i - 1), view(scratch.data, :, i), view(scratch.data, :, K + i), view(scratch.mapped, :, i)
        re_ .= re
        re .= .-m .* im_
        im_ .= m .* re_
    end
    return scratch
end

function _add_wall_load!(b, p::CylinderPlan, face, g)
    (; data) = _cylinder_wall_data!(p, face, g)
    (; side_modal, end_modal, side_load) = p.walls
    orders = coeffsize(p)[3]
    if face === :side
        mul!(side_modal, transpose(p.axial_adjoint), data)
        for i in 1:orders
            view(b, :, :, i) .+= view(side_load, :, :, i) .*
                complex.(transpose(view(side_modal, :, i)), transpose(view(side_modal, :, orders + i)))
        end
    else
        load = face === :base ? p.walls.base_load : p.walls.top_load
        re, im_ = view(end_modal, :, 1:1), view(end_modal, :, 2:2)
        for i in 1:orders
            adjoint = view(p.radial_adjoint, :, :, i)
            mul!(re, adjoint, view(data, :, i:i))
            mul!(im_, adjoint, view(data, :, (orders + i):(orders + i)))
            view(b, :, :, i) .+= complex.(re, im_) .* load
        end
    end
    return b
end

function _cylinder_lift!(u, p, walls; ∂r = false, ∂z = false, ∂θ = false)
    tables = p.walls
    nz, orders = gridsize(p)[2], coeffsize(p)[3]
    fill!(p.slabs, 0)
    _foreach_fixed_wall(p, walls) do face, g
        (; data, mapped) = _cylinder_wall_data!(p, face, g, ∂θ)
        face === :side && mul!(mapped, ∂z ? tables.daxial_map : tables.axial_map, data)
        for i in 1:(2orders)
            m = mod1(i, orders)
            out = view(p.slabs, :, i > orders ? ((nz + 1):(2nz)) : (1:nz), m)
            if face === :side
                out .+= view(∂r ? tables.dradial : tables.radial, :, :, m) .* transpose(view(mapped, :, i))
            else
                mul!(view(mapped, :, i), view(∂r ? tables.dradial_map : tables.radial_map, :, :, m), view(data, :, i))
                out .+= transpose(view(∂z ? tables.daxial : tables.axial, :, face === :base ? 1 : 2)) .* view(mapped, :, i)
            end
        end
    end
    return _cylinder_to_grid!(u, p)
end
_wall_lift!(w, p::CylinderPlan, walls) = _cylinder_lift!(w, p, walls)
function _wall_lift_gradient!((vr, vθ, vz), p::CylinderPlan, walls)
    _cylinder_lift!(vr, p, walls; ∂r = true)
    _cylinder_lift!(vθ, p, walls; ∂θ = true)
    vθ ./= p.r
    _cylinder_lift!(vz, p, walls; ∂z = true)
    return nothing
end

function _evaluate_lift(p::CylinderPlan{T}, walls, (x, y, z)) where {T}
    d = p.domain
    K = d.M + 1
    X, Y, ζ = vec(Float64.(Array(x))), vec(Float64.(Array(y))), vec(Float64.(Array(z))) ./ d.height
    ρ, θ = hypot.(X, Y) ./ d.radius, atan.(Y, X)
    axial = _cylinder_axial_functions(d, ζ)[1]
    ρ_nodes, wρ = _cylinder_disc_rule(d.nr)
    ζ_nodes, wζ = _cylinder_axial_rule(d)
    total = zeros(length(ρ))
    _foreach_fixed_wall(p, walls) do face, g
        G = Float64.(Array(_cylinder_wall_data!(p, face, g).data))
        for m in 0:d.M
            q, c = p.disc[m + 1], complex.(G[:, m + 1], G[:, K + m + 1])
            radial = _cylinder_disc_functions(m, d.N, ρ)[1]
            values = if face === :side
                (radial * q.lift[:, 1]) .* (axial * (p.slab.projection * (_cylinder_axial_functions(d, ζ_nodes)[1]' * (wζ .* c))))
            else
                (axial * p.slab.lift[:, face === :base ? 1 : 2]) .*
                    (radial * (q.projection * (_cylinder_disc_functions(m, d.N, ρ_nodes)[1]' * (wρ .* c))))
            end
            total .+= (m == 0 ? 1 : 2) / sqrt(2π) .* real.(values .* cis.(m .* θ))
        end
    end
    return reshape(T.(total), size(x))
end

"""
    evaluate(p::CylinderPlan, a, x, y, z)

Values of the modes with coefficients `a` at points of the closed cylinder, axis
included, on the host. Faces with `h = Inf` need `wall_feedthrough` in addition.
"""
function evaluate(p::CylinderPlan{T}, a, x::AbstractArray, y::AbstractArray, z::AbstractArray) where {T}
    (; M, N, radius, height) = p.domain
    a = Array(a)
    x, y, ζ = vec(Float64.(x)), vec(Float64.(y)), vec(Float64.(z)) ./ height
    ρ, θ = hypot.(x, y) ./ radius, atan.(y, x)
    axial = _cylinder_axial_functions(p.domain, ζ)[1] * p.slab.X
    total = zeros(length(ρ))
    for m in 0:M
        X = p.disc[m + 1].X
        radial = _cylinder_disc_functions(m, N, ρ)[1] * X
        c = vec(sum((radial * a[axes(X, 2), :, m + 1]) .* axial; dims = 2))
        total .+= (m == 0 ? 1 : 2) .* real.(c .* cis.(m .* θ))
    end
    return reshape(T.(total ./ (radius * sqrt(2π * height))), size(z))
end

# Wall data: `nothing`, a number, or an array over the face nodes.

_cylinder_data(p, g::Number, dims) = fill!(similar(p.grid, dims), g)
function _cylinder_data(p, g::AbstractMatrix, dims)
    size(g) == dims || throw(DimensionMismatch("wall data must have size $dims"))
    return g
end
_wall_data(g, t) = g isa Function ? g(t) : g

"""
    wall_load(p::CylinderPlan; side = nothing, base = nothing, top = nothing)

Coefficients of the forcing by wall data: `∂t a = λ a + wall_load`. Unlike in the method with a
`NamedTuple`, data are the far-side temperature `g` (the temperature itself where `h = Inf`), a number or an array of
size `(nz, nθ)` on the side and `(nr, nθ)` on the ends.
"""
function wall_load(p::CylinderPlan{T}; side = nothing, base = nothing, top = nothing) where {T}
    nr, nz, nθ = gridsize(p)
    _, nj, orders = coeffsize(p)
    p.domain.periodic && !(base === top === nothing) && throw(ArgumentError("a periodic axis has no base and no top"))
    b = fill!(similar(p.fourier, coeffsize(p)), 0)
    if side !== nothing
        G = reshape(transpose(p.axial_adjoint) * (_cylinder_data(p, side, (nz, nθ)) * p.angular_adjoint), 1, nj, orders, 2)
        b .+= p.side_load .* complex.(view(G, :, :, :, 1), view(G, :, :, :, 2))
    end
    for (g, load) in ((base, p.base_load), (top, p.top_load))
        g === nothing && continue
        G = _cylinder_data(p, g, (nr, nθ)) * p.angular_adjoint
        for i in 1:orders
            adjoint = view(p.radial_adjoint, :, :, i)
            re, im_ = adjoint * view(G, :, i:i), adjoint * view(G, :, (orders + i):(orders + i))
            view(b, :, :, i) .+= complex.(re, im_) .* load
        end
    end
    return b
end

"`wall_source(p::CylinderPlan; side, base, top)`: grid field whose coefficients are `wall_load`, for use in `nonlinear!`."
wall_source(p::CylinderPlan; walls...) = synthesize(p, wall_load(p; walls...))

_cylinder_fixed(d) = (; side = isinf(d.h_side), base = isinf(d.h_base), top = isinf(d.h_top))

"""
    wall_lift(p::CylinderPlan; side = nothing, base = nothing, top = nothing)

Grid values of the part of `T` that carries the data on faces with `h = Inf`: `T =
synthesize(p, a) + wall_lift(p; ...)`. Zero for finite `h`. Computed on the host.
"""
function wall_lift(p::CylinderPlan{T}; side = nothing, base = nothing, top = nothing) where {T}
    (; M, N, radius, height) = p.domain
    nr, nz, nθ = gridsize(p)
    p.domain.periodic && !(base === top === nothing) && throw(ArgumentError("a periodic axis has no base and no top"))
    fixed = _cylinder_fixed(p.domain)
    u = zeros(nr * nz, nθ)
    ρ, ζ, θ = vec(Array(p.r)) ./ radius, vec(Array(p.z)) ./ height, vec(Array(p.θ))
    w = Array(p.quadrature)[:, :, 1]
    wζ, wρ = vec(sum(w; dims = 1)), vec(sum(w; dims = 2))
    wζ, wρ = wζ ./ sum(wζ), wρ ./ (2 * sum(wρ))
    Pz = _cylinder_axial_functions(p.domain, ζ)[1]
    data(g, n) = Float64.(Array(_cylinder_data(p, g, (n, nθ))))
    for m in 0:M, wave in (m == 0 ? (one.(θ),) : (cos.(m .* θ), sin.(m .* θ)))
        q, P = p.disc[m + 1], _cylinder_disc_functions(m, N, ρ)[1]
        part = zeros(nr, nz)
        project(g, n) = data(g, n) * wave .* ((m == 0 ? 1 : 2) / nθ)
        if fixed.side && side !== nothing
            part .+= (P * q.lift) * (Pz * (p.slab.projection * (Pz' * (wζ .* project(side, nz)))))'
        end
        for (i, on, g) in ((1, fixed.base, base), (2, fixed.top, top))
            on && g !== nothing || continue
            part .+= (P * (q.projection * (P' * (wρ .* project(g, nr))))) * (Pz * p.slab.lift[:, i])'
        end
        u .+= vec(part) .* wave'
    end
    return copyto!(similar(p.grid), T.(reshape(u, nr, nz, nθ)))
end

"""
    solve_poisson(p::CylinderPlan, f; side = nothing, base = nothing, top = nothing, shift = 0)

Solution of `𝓛T - shift T = f` with `𝓛 = (k_r Δ_disc + k_z ∂zz)/c` and wall data as in
`wall_load`. The steady temperature for a heat source `q` is `solve_poisson(p, -q ./ c)`.
With all faces insulated and no shift the solution has zero mean, and a mean of `f` is
dropped with a warning.
"""
function solve_poisson(p::CylinderPlan{T}, f; shift = 0, walls...) where {T}
    λ = laplacian_eigenvalues(p)
    d = p.domain
    a = analyze(p, f)
    isempty(walls) || (a .-= wall_load(p; walls...))
    if d.h_side == d.h_base == d.h_top == 0 && shift == 0
        _warn_mean("solve_poisson: right-hand side", integrate(p, f) / T(π * d.radius^2 * d.height), f)
    end
    _divide_shifted!(a, λ, shift)
    u = synthesize(p, a)
    any(_cylinder_fixed(d)) && !isempty(walls) && (u .+= wall_lift(p; walls...))
    return u
end

"""
    cylinder_problem(p; source! = nothing, side = nothing, base = nothing, top = nothing, params = nothing)

`SpectralProblem` for `c ∂t T = k_r Δ_disc T + k_z T_zz + q` with wall data. `side`, `base`
and `top` are as in `wall_load` or functions of time that return that. `source!(q, T, ctx,
params, t)` writes the heat source per volume, given the temperature on the grid.

The state is the L² projection of `T` onto the modes. On faces with `h = Inf` those
vanish: add `wall_lift` at the final time to the fields that `solve` returns.

The default scheme of `solve` has changed from `SpectralETDRK4` to `SpectralETDRK4K`, which matters
if `source!` depends on `T`; `alg = SpectralETDRK4()` reproduces the earlier results bit for bit.
"""
function cylinder_problem(p::CylinderPlan; source! = nothing, side = nothing, base = nothing, top = nothing, params = nothing)
    walls(t) = (; side = _wall_data(side, t), base = _wall_data(base, t), top = _wall_data(top, t))
    driven = !(side === base === top === nothing)
    return _conduction_problem(p, walls, source!, params; driven, lifted = driven && any(_cylinder_fixed(p.domain)))
end

# `walls(t)` are the keyword arguments of `wall_load` at time t,
# `lifted` says that the temperature is the sum of the modes and `wall_lift`.
function _conduction_problem(p, walls, source!, params; driven, lifted)
    c = eltype(p.eigenvalues)(p.domain.heat_capacity)
    function nonlinear!(dU, U, ctx, params, t)
        if source! !== nothing
            source!(dU[1], lifted ? U[1] .+ wall_lift(p; walls(t)...) : U[1], ctx, params, t)
            dU[1] ./= c
        end
        driven && (dU[1] .+= wall_source(p; walls(t)...))
        return nothing
    end
    return SpectralProblem(p, 1; symbol = (λ, ds, _) -> (λ,), nonlinear! = driven || source! !== nothing ? nonlinear! : nothing, params)
end

"""
    cylinder_imex(p, T0, tspan; dt, order = 4, source! = nothing, side, base, top, params = nothing)

Temperature at `tspan[2]` by semi-implicit BDF of the given `order` (1 to 4), arguments
as in `cylinder_problem`. Conduction and wall data are implicit, which is a division per
mode, and the source is extrapolated. The first `order - 1` steps are `SpectralETDRK4`.
"""
function cylinder_imex(
        p::CylinderPlan{T}, T0, tspan; dt, order::Integer = 4, source! = nothing,
        side = nothing, base = nothing, top = nothing, params = nothing,
    ) where {T}
    1 <= order <= 4 || throw(ArgumentError("order must be 1, 2, 3 or 4"))
    t0, tf = float.(tspan)
    steps = _step_count(t0, tf, dt)
    h = (tf - t0) / steps
    walls(t) = (; side = _wall_data(side, t), base = _wall_data(base, t), top = _wall_data(top, t))
    lifted = any(_cylinder_fixed(p.domain))
    temperature(a, t) = lifted ? synthesize(p, a) .+ wall_lift(p; walls(t)...) : synthesize(p, a)
    function source(a, t)
        source! === nothing && return zero(a)
        q = fill!(similar(p.grid), 0)
        source!(q, temperature(a, t), (; plan = p, a = (a,)), params, t)
        return analyze(p, q ./ T(p.domain.heat_capacity))
    end
    combine(weights, xs) = sum(T(w) .* x for (w, x) in zip(weights, xs))

    α, γ = _SBDF[order]
    starter = order == 1 ? nothing : ETDStepper(cylinder_problem(p; source!, side, base, top, params), h; alg = SpectralETDRK4())
    history = [analyze(p, T0)]                 # newest first
    sources = [source(history[1], t0)]
    for k in 1:steps
        t = t0 + k * h
        if k < order
            state = reshape(copy(history[1]), coeffsize(p)..., 1)
            step!(starter, state, t - h)
            a = reshape(state, coeffsize(p))
        else
            a = T(h) .* (wall_load(p; walls(t)...) .+ combine(γ, sources)) .- combine(α[2:end], history)
            a ./= T(α[1]) .- T(h) .* p.eigenvalues
        end
        pushfirst!(history, a)
        pushfirst!(sources, source(a, t))
        length(history) > order && (pop!(history); pop!(sources))
    end
    return temperature(history[1], tf)
end

# Semi-discretisation export. The real basis is the one of `evaluate` with the pair m > 0
# written as √2 cos(mθ), -√2 sin(mθ), so it is orthonormal in L² and |x|² = ∫T².

"""
    modal_system(p::CylinderPlan; orders = M) -> CylinderSystem
    modal_system(d::CylinderDomain; orders = d.M) -> CylinderSystem

The semi-discretisation as a real linear system, on the host in `Float64`. From a domain it
needs no FFT; `unpack_state` and `source_load`, which use grid fields, then do not apply.

    dx/dt = D x + B_side g_side + B_base g_base + B_top g_top + S q,

with the vector `sys.D <= 0`, `B_f = wall_operator(sys, f)` and `S = source_operator(sys)`.
Read-outs are `temperature_operator`, `face_temperature_operator`, `flux_operator`,
`face_flow` and `heat_operator`. Faces are `:side`, `:base`, `:top`. Points are tuples of
vectors, `(r, z, θ)` in the volume and `(s, θ)` on a face, where `s` is `z` on the side and
`r` on the ends. `sys.modes[k] = (; m, n, j, part)` describes state `k`.

`orders < M` keeps the angular orders `0:orders`, which are the leading block of the full
state. Different orders do not couple, so the kept ones are the same as in the full system,
and all that depends on order 0 alone (axis temperature, total heat, total face flows) has no
truncation error. Elsewhere the error is the part of the solution driven by the orders left
out of the data; by the maximum principle it is at most the largest `|g - (kept orders of
g)|` on the walls, plus the same for the initial state, plus `t/c` times the same for the source.
`discarded_orders` computes that part.

On faces with `h = Inf` the state is the projection of `T` onto modes that vanish there, and
the read-outs need `wall_feedthrough` and `flux_feedthrough` in addition.
"""
struct CylinderSystem{P <: Union{CylinderPlan, CylinderBasis}}
    plan::P
    orders::Int
    modes::Vector{@NamedTuple{m::Int, n::Int, j::Int, part::Int}}   # part 1 cos, 2 -sin
    D::Vector{Float64}
end

_cylinder_harmonics(orders) = [(m, part) for m in 0:orders for part in 1:(m == 0 ? 1 : 2)]

modal_system(d::CylinderDomain; kw...) = modal_system(CylinderBasis(d); kw...)
function modal_system(p::Union{CylinderPlan, CylinderBasis}; orders::Integer = p.domain.M)
    0 <= orders <= p.domain.M || throw(ArgumentError("orders must be between 0 and $(p.domain.M)"))
    modes = [(; m, n, j, part) for (m, part) in _cylinder_harmonics(orders) for j in eachindex(p.slab.λ) for n in eachindex(p.disc[m + 1].λ)]
    (; radius, height, k_r, k_z, heat_capacity) = p.domain
    D = [-(k_r / radius^2 * p.disc[q.m + 1].λ[q.n] + k_z / height^2 * p.slab.λ[q.j]) / heat_capacity for q in modes]
    return CylinderSystem(p, Int(orders), modes, D)
end

Base.length(sys::CylinderSystem) = length(sys.D)

"`pack_state(sys, a)`: real state vector of the plan's coefficients `a`."
function pack_state(sys::CylinderSystem, a)
    a = Array(a)
    return [(q.m == 0 ? 1.0 : sqrt(2.0)) * (q.part == 1 ? real : imag)(a[q.n, q.j, q.m + 1]) for q in sys.modes]
end

"`unpack_state(sys, x)`: coefficients of the plan, on its backend, for the state vector `x`."
function unpack_state(sys::CylinderSystem, x)
    a = zeros(ComplexF64, coeffsize(sys.plan))
    for (q, value) in zip(sys.modes, x)
        a[q.n, q.j, q.m + 1] += (q.m == 0 ? 1.0 : 1 / sqrt(2.0)) * (q.part == 1 ? value : im * value)
    end
    return copyto!(similar(sys.plan.fourier, coeffsize(sys.plan)), a)
end

# One row per point, one column per state: radial(m)[i, n] axial[i, j] times the angular
# function at θ[i]. The factors may have a single row that serves all points.
function _cylinder_rows(sys, radial, axial, θ)
    C = zeros(length(θ), length(sys))
    offset = 0
    for (m, part) in _cylinder_harmonics(sys.orders)
        wave = (m == 0 ? 1 : sqrt(2)) / sqrt(2π) .* (part == 1 ? cos.(m .* θ) : .-sin.(m .* θ))
        R = radial(m)
        count = size(R, 2) * size(axial, 2)
        C[:, offset .+ (1:count)] = reshape(wave .* reshape(R, size(R, 1), :, 1) .* reshape(axial, size(axial, 1), 1, :), length(θ), :)
        offset += count
    end
    return C
end

_cylinder_face(face) = face in (:side, :base, :top) ? face : throw(ArgumentError("face must be :side, :base or :top"))
_cylinder_h(d, face) = getfield(d, Symbol(:h_, _cylinder_face(face)))
_cylinder_points(d, face, (s, θ)) = _cylinder_face(face) === :side ? (fill(d.radius, length(s)), s, θ) :
    (s, fill(face === :base ? 0.0 : d.height, length(s)), θ)

_cylinder_disc_values(p, m, r; derivative = false) =
    _cylinder_disc_functions(m, p.domain.N, r ./ p.domain.radius)[1 + derivative] ./ p.domain.radius^derivative
_cylinder_slab_values(p, z; derivative = false) =
    _cylinder_axial_functions(p.domain, z ./ p.domain.height)[1 + derivative] ./ p.domain.height^derivative

"`temperature_operator(sys, (r, z, θ))`: matrix from the state to temperatures at points, the axis `r = 0` included."
temperature_operator(sys::CylinderSystem, points) = _cylinder_temperature(sys, points)

function _cylinder_temperature(sys, (r, z, θ); ∂r = false, ∂z = false)
    p = sys.plan
    radial(m) = _cylinder_disc_values(p, m, r; derivative = ∂r) * p.disc[m + 1].X ./ p.domain.radius
    axial = _cylinder_slab_values(p, z; derivative = ∂z) * p.slab.X ./ sqrt(p.domain.height)
    return _cylinder_rows(sys, radial, axial, θ)
end

"`face_temperature_operator(sys, face, (s, θ))`: matrix from the state to temperatures on a face."
face_temperature_operator(sys::CylinderSystem, face, points) =
    temperature_operator(sys, _cylinder_points(sys.plan.domain, face, points))

"`face_nodes(p, face)`: `(s, θ, w)` of the grid nodes on a face, `w` the area weights, in the order of `vec` of the face array. `p` is a plan, a basis or a domain. With a periodic axis `:base` and `:top` have none."
face_nodes(p::Union{CylinderPlan, CylinderBasis}, face) = face_nodes(p.domain, face)
function face_nodes(d::CylinderDomain, face)
    side = _cylinder_face(face) === :side
    d.periodic && !side && return Float64[], Float64[], Float64[]
    x, w = side ? _cylinder_axial_rule(d) : _cylinder_disc_rule(d.nr)
    s, line = x .* (side ? d.height : d.radius), w .* (d.radius * (side ? d.height : d.radius) * 2π / d.nθ)
    θ = _cylinder_angles(d)
    return repeat(s, length(θ)), repeat(θ; inner = length(s)), repeat(line, length(θ))
end

"""
    wall_operator(sys, face, (s, θ, w) = face_nodes(sys.plan, face))

Matrix `B_face` from wall data at the points `(s, θ)` of a face to the forcing of the state.
`w` are the area weights of a quadrature rule on the face with those points.

The rule must integrate the products of the data with all modes kept, up to degree `N` in
`(x, y)` or `J` in `z`. Cell centres with cell areas do so only if the cells are much finer
than the modes; the energy balance of `face_flow` closes regardless and does not reveal the
error. On a coarse mesh interpolate the data to `face_nodes` instead.
"""
wall_operator(sys::CylinderSystem, face) = wall_operator(sys, face, face_nodes(sys.plan, face))
function wall_operator(sys::CylinderSystem, face, (s, θ, w))
    p = sys.plan
    (; radius, height, k_r, k_z, heat_capacity) = p.domain
    if _cylinder_face(face) === :side
        radial = m -> p.disc[m + 1].load' .* (k_r / (heat_capacity * radius^2))
        axial = _cylinder_slab_values(p, s) * p.slab.X ./ sqrt(height)
    else
        radial = m -> _cylinder_disc_values(p, m, s) * p.disc[m + 1].X ./ radius
        axial = p.slab.load[:, face === :base ? 1 : 2]' .* (k_z / (heat_capacity * height * sqrt(height)))
    end
    return permutedims(_cylinder_rows(sys, radial, axial, θ) .* w)
end

"""
    source_operator(sys)
    source_operator(sys, (r, z, θ, w))

`S` for the heat source per volume: a vector for a uniform source, or the matrix for a
source given at points with the volume weights `w` of a quadrature rule. See `source_load`
for a source on the grid of the plan, without a matrix.
"""
source_operator(sys::CylinderSystem) = heat_operator(sys) ./ sys.plan.domain.heat_capacity^2
source_operator(sys::CylinderSystem, (r, z, θ, w)) =
    permutedims(temperature_operator(sys, (r, z, θ)) .* w) ./ sys.plan.domain.heat_capacity

"`source_load(sys, q)`: forcing of the state by the grid field `q`, a heat source per volume."
source_load(sys::CylinderSystem, q) = pack_state(sys, analyze(sys.plan, q)) ./ sys.plan.domain.heat_capacity

# ∫ over the cylinder or a face of a product: only m = 0 contributes.
_cylinder_integral(sys, disc, slab) =
    2π .* vec(_cylinder_rows(sys, m -> m == 0 ? disc' : zeros(1, length(sys.plan.disc[m + 1].λ)), slab', [0.0]))

"`heat_operator(sys)`: vector `e` with `e'x` the heat content `∫ c T`, without the lift of faces with `h = Inf`."
function heat_operator(sys::CylinderSystem)
    p = sys.plan
    (; radius, height, heat_capacity) = p.domain
    return heat_capacity .* _cylinder_integral(sys, radius .* p.disc[1].mean, sqrt(height) .* p.slab.mean)
end

"""
    face_flow(sys, face; side, base, top) -> (; state, side, base, top, source)

Heat flow out through `face`,

    Q = state'x + side'g_side + base'g_base + top'g_top + source * q,

for wall data at the points `(s, θ, w)` given for each face (default `face_nodes`) and a
uniform heat source `q` per volume. For finite `h` this is `∮ h (T - g)`, with `T`
integrated exactly and `g` by the given weights. If all `h` are finite, `source` and the
data of the other faces contribute nothing. The flows satisfy

    d/dt (e'x) = q V - Σ_faces Q,    e = heat_operator(sys),

to round-off, whatever the points. If faces have `h = Inf`, the side, or else the top, or
else the base, has the flow that closes this balance, and the other ones `∮ -k ∂T/∂n`. The
closing flow is off by the rate of change of the heat in the lifts, which `e'x` leaves out:
a fraction `O(N^-2)` or `O(J^-2)` of `c V ∂g/∂t`, and nothing in a steady state.
"""
function face_flow(
        sys::CylinderSystem, face; side = face_nodes(sys.plan, :side),
        base = face_nodes(sys.plan, :base), top = face_nodes(sys.plan, :top),
    )
    data = (; side, base, top)
    d = sys.plan.domain
    fixed = filter(f -> isinf(_cylinder_h(d, f)), (:base, :top, :side))
    (isempty(fixed) || _cylinder_face(face) !== fixed[end]) && return _cylinder_flow(sys, face, data)

    others = [_cylinder_flow(sys, f, data) for f in keys(data) if f !== face]
    e = heat_operator(sys)
    rest(key) = sum(flow[key] for flow in others)
    rows = map(f -> -(wall_operator(sys, f, data[f])' * e) .- rest(f), (; side = :side, base = :base, top = :top))
    source = π * d.radius^2 * d.height - e' * source_operator(sys)
    return (; state = .-e .* sys.D .- rest(:state), rows..., source)
end

function _cylinder_flow(sys, face, data)
    d = sys.plan.domain
    h = _cylinder_h(d, face)
    s, θ, w = face_nodes(sys.plan, face)
    through(source, points) = isinf(h) ? flux_feedthrough(sys, face, source, points, (s, θ)) :
        h .* wall_feedthrough(sys, source, points, _cylinder_points(d, face, (s, θ)))
    rows = map(source -> through(source, data[source])' * w, (; side = :side, base = :base, top = :top))
    isfinite(h) && (rows[face] .-= h .* data[face][3])
    return (; state = flux_operator(sys, face, (s, θ))' * w, rows..., source = 0.0)
end

"""
    flux_operator(sys, face, (s, θ))

Matrix `F` for the outward heat flux at points of a face: `F x - h g` for finite `h`, where
`g` are the wall data at the same points, and `F x + flux_feedthrough` for `h = Inf`. If
another face has `h = Inf`, a face with finite `h` also needs `h` times `wall_feedthrough`.
"""
function flux_operator(sys::CylinderSystem, face, points)
    d = sys.plan.domain
    h = _cylinder_h(d, face)
    isfinite(h) && return h .* face_temperature_operator(sys, face, points)
    side = face === :side
    normal = _cylinder_temperature(sys, _cylinder_points(d, face, points); ∂r = side, ∂z = !side)
    return (side ? -d.k_r : face === :base ? d.k_z : -d.k_z) .* normal
end

"""
    wall_feedthrough(sys, face, (s, θ, w), (r, z, θ))

Matrix `F` from wall data on a face to temperatures at points: `T = temperature_operator x +
Σ_faces F g`. Zero unless `h = Inf` on that face.
"""
wall_feedthrough(sys::CylinderSystem, face, data, points) = _cylinder_feedthrough(sys, face, data, points)

"`flux_feedthrough(sys, face, source, (s, θ, w), (s, θ))`: the same for the outward flux on a `face` with `h = Inf` and data on the face `source`."
function flux_feedthrough(sys::CylinderSystem, face, source, data, points)
    d = sys.plan.domain
    isinf(_cylinder_h(d, face)) || throw(ArgumentError("the flux on a face with finite h is h (T - g)"))
    side = face === :side
    normal = _cylinder_feedthrough(sys, source, data, _cylinder_points(d, face, points); ∂r = side, ∂z = !side)
    return (side ? -d.k_r : face === :base ? d.k_z : -d.k_z) .* normal
end

function _cylinder_feedthrough(sys, face, (s, φ, w), (r, z, θ); ∂r = false, ∂z = false)
    p = sys.plan
    (; radius, height) = p.domain
    F = zeros(length(r), length(s))
    isinf(_cylinder_h(p.domain, face)) || return F
    axial = _cylinder_slab_values(p, z; derivative = ∂z)
    for m in 0:sys.orders
        q = p.disc[m + 1]
        radial = _cylinder_disc_values(p, m, r; derivative = ∂r)
        wave = (m == 0 ? 1 : 2) / 2π .* cos.(m .* (θ .- φ'))
        if face === :side
            F .+= wave .* (radial * q.lift) .* (axial * p.slab.projection * _cylinder_slab_values(p, s)') .* w' ./ (radius * height)
        else
            lift = axial * p.slab.lift[:, face === :base ? 1 : 2]
            F .+= wave .* lift .* (radial * q.projection * _cylinder_disc_values(p, m, s)') .* w' ./ radius^2
        end
    end
    return F
end

"`discarded_orders(sys, g)`: the part of an array over face or volume nodes, `θ` last, in angular orders that `sys` does not keep."
function discarded_orders(sys::CylinderSystem, g)
    θ = _cylinder_angles(sys.plan.domain)
    G = reshape(Float64.(Array(g)), :, length(θ))
    kernel = sum((m == 0 ? 1 : 2) .* cos.(m .* (θ .- θ')) for m in 0:sys.orders) ./ length(θ)
    return reshape(G .- G * kernel, size(g))
end

# Port export: heat flows in, temperatures out.

"""
    cylinder_ports(d::CylinderDomain, x, y, W; orders = d.M, states = nothing) -> CylinderPorts

The cylinder as a linear block that a solver couples through ports on its base:

    da/dt = D .* a + B j + s Q + b T_air,
    u     = C a + S j + S_Q Q + S_T T_air.

`d` needs ends, `h_base = 0` and finite `h_side`, `h_top`. The caller gives quadrature points
`(x, y)` on the base, from the axis, covering any part of it, and `W[q, i]` = weight of point `q` times
port function `N_i` there; the area of port `i` is `A_i = Σ_q W[q, i]`.

- `j[i]`: heat flow INTO the cylinder (W), spread with the density `j_i N_i / A_i`.
- `u[i]`: average of `T` with the weight `N_i / A_i`.
- `Q`: heat released uniformly in the cylinder (W). `T_air`: ambient of side and top.
- `a`: modes with root mean square 1, so in kelvin, the mass matrix is the identity, and
  `C = heat_capacity * volume * B'` exactly.
- `heat` (J/K): heat content `heat'a`. `loss = (; C, S, S_Q, S_T)`: heat flow to the
  ambient, `loss.C'a + loss.S'j + loss.S_Q * Q + loss.S_T * T_air`. To round-off
  `d/dt (heat'a) = Q + sum(j) - loss`.

- `uniform`: the state of `T = 1` everywhere. With `Q = 0`, `j = 0`, `T_air = T0` the state
  `T0 .* uniform` is steady and every read-out is `T0`.

If `heat_capacity` is multiplied by `f`, then `D`, `B`, `s`, `b` and `bound.slowest` are
divided by `f`, `heat` and `bound.ramp` are multiplied by it, and nothing else changes.

Dropped modes: only angular orders up to `orders` are kept as states, and of those at most
`states` modes, the slowest ones, never half of a cos/sin pair. All others up to `d.M` follow
the inputs without delay through `S`, `S_Q` and `S_T`, which are zero if nothing is dropped.
Steady states are those of the full system. `heat'a` leaves out the heat of these modes.

`bound = (; slowest, jump, ramp)` bounds the error in `u` this causes, for inputs `v = [j; Q;
T_air]` given as functions of time and a start from a steady state. A jump `Δv` causes at
most `exp(slowest * t) .* (jump * abs.(Δv))` at the time `t` after it, and changes at rates
`|dv/dt| <= r` at most `ramp * r`; the errors of several add. The bound is relative to the
system with all modes of `d`. It does not cover the error of the polynomials of `d`
themselves, that of the quadrature, or the feedback if `j` is computed from the inexact `u`.
It allows every port to change on its own with the worst sign, and is far too large for
smooth flow patterns: see `truncation_bound`.

The rule must integrate port functions times modes of degree `N`, or high modes are driven
by its error, which the energy balance does not reveal. About `2N` points across the disc
gave errors of 1e-5, `1.6N` points 1e-3.

A contact law with any coefficient on any part of the base stays with the caller, `j = -h A
(u - u_other)` per port. It adds a symmetric matrix to `Diagonal(D)` of rank at most the
number of ports, and that sum is no longer diagonal.
"""
struct CylinderPorts
    D::Vector{Float64}
    B::Matrix{Float64}
    s::Vector{Float64}
    b::Vector{Float64}
    C::Matrix{Float64}
    S::Matrix{Float64}
    S_Q::Vector{Float64}
    S_T::Vector{Float64}
    heat::Vector{Float64}
    loss::@NamedTuple{C::Vector{Float64}, S::Vector{Float64}, S_Q::Float64, S_T::Float64}
    area::Vector{Float64}
    uniform::Vector{Float64}
    bound::@NamedTuple{slowest::Float64, jump::Matrix{Float64}, ramp::Matrix{Float64}}
    system::CylinderSystem{CylinderBasis}   # all modes
    kept::Vector{Int}
    dropped::Vector{Int}
    response::Matrix{Float64}               # steady dropped modes per unit of (j, Q, T_air)
end

function cylinder_ports(d::CylinderDomain, x, y, W::AbstractMatrix; orders::Integer = d.M, states = nothing)
    d.periodic && throw(ArgumentError("a periodic axis has no base for ports"))
    d.h_base == 0 || throw(ArgumentError("ports prescribe the flux through the base: h_base must be 0"))
    isfinite(d.h_side) && isfinite(d.h_top) || throw(ArgumentError("h_side and h_top must be finite"))
    size(W, 1) == length(x) == length(y) || throw(DimensionMismatch("W must have one row per point"))
    area = vec(sum(W; dims = 1))
    all(>(0), area) || throw(ArgumentError("every port needs a positive area"))
    0 <= orders <= d.M || throw(ArgumentError("orders must be between 0 and $(d.M)"))
    sys = modal_system(d)
    volume = π * d.radius^2 * d.height
    capacity, scale = d.heat_capacity * volume, sqrt(volume)

    r, θ = hypot.(x, y), atan.(y, x)
    C = zeros(length(area), length(sys))
    for q in Iterators.partition(eachindex(r), 256)
        mul!(C, transpose(W[q, :]), face_temperature_operator(sys, :base, (r[q], θ[q])), scale, 1)
    end
    C ./= area
    heat = scale .* heat_operator(sys)
    inputs = [permutedims(C) ./ capacity heat ./ capacity^2 -sys.D .* heat ./ capacity]    # B, s, b
    loss = -heat .* sys.D                                                  # Σ h ∮T of each mode

    slowest = filter(k -> sys.modes[k].m <= orders, sortperm(sys.D; rev = true))
    keep = states === nothing ? length(slowest) : clamp(Int(states), 1, length(slowest))
    if keep < length(slowest)
        last_, next = sys.modes[slowest[keep]], sys.modes[slowest[keep + 1]]
        (last_.m, last_.n, last_.j) == (next.m, next.n, next.j) && (keep -= 1)
    end
    kept = sort(slowest[1:keep])
    dropped = setdiff(1:length(sys), kept)
    response = -inputs[dropped, :] ./ sys.D[dropped]
    S, static_loss = _cylinder_static(C[:, dropped] * response), vec(loss[dropped]' * response)
    ports = length(area)
    ambient = d.h_side * 2π * d.radius * d.height + d.h_top * π * d.radius^2
    return CylinderPorts(
        sys.D[kept], inputs[kept, 1:ports], inputs[kept, ports + 1], inputs[kept, ports + 2], C[:, kept], S...,
        heat[kept], (; C = loss[kept], S = static_loss[1:ports], S_Q = static_loss[ports + 1], S_T = static_loss[ports + 2] - ambient),
        area, heat[kept] ./ capacity, _cylinder_bound(C[:, dropped], response, sys.D[dropped]), sys, kept, dropped, response,
    )
end

# The lag e of a dropped mode behind its steady value response * v obeys e' = D e - response * v'.
_cylinder_bound(C, response, D) = (;
    slowest = maximum(D; init = -Inf), jump = abs.(C) * abs.(response), ramp = abs.(C) * (abs.(response) ./ abs.(D)),
)

# Columns for (j, Q, T_air).
_cylinder_static(M) = M[:, 1:(end - 2)], M[:, end - 1], M[:, end]

"""
    sample_operator(ports, x, y, z) -> (; C, S, S_Q, S_T, bound)

Temperatures at points of the closed cylinder, `C a + S j + S_Q Q + S_T T_air`, with `(x, y)`
from the axis and `z` from the base. `bound` is as in `cylinder_ports`, for these points.
"""
function sample_operator(ports::CylinderPorts, x, y, z)
    d = ports.system.plan.domain
    rows = sqrt(π * d.radius^2 * d.height) .* temperature_operator(ports.system, (hypot.(x, y), z, atan.(y, x)))
    dropped = rows[:, ports.dropped]
    S, S_Q, S_T = _cylinder_static(dropped * ports.response)
    return (; C = rows[:, ports.kept], S, S_Q, S_T, bound = _cylinder_bound(dropped, ports.response, ports.system.D[ports.dropped]))
end

"""
    truncation_bound(ports, v) -> (; slowest, jump, ramp)

As `ports.bound`, for inputs that keep the pattern `v = [j; Q; T_air]` and change only in size,
`g(t) v`. A jump of `g` by 1 causes an error in `u` of at most `exp(slowest * t) .* jump`, and
`|dg/dt| <= r` at most `r .* ramp`. Compare values of `states` with it.
"""
function truncation_bound(ports::CylinderPorts, v)
    d, D = ports.system.plan.domain, ports.system.D[ports.dropped]
    capacity = d.heat_capacity * π * d.radius^2 * d.height
    C = permutedims(capacity .* abs.(D) .* ports.response[:, 1:(end - 2)])
    (; slowest, jump, ramp) = _cylinder_bound(C, ports.response * v, D)
    return (; slowest, jump = vec(jump), ramp = vec(ramp))
end
