# Annulus {r1 <= r <= r2}, in two forms.
#
# 1. The air gap of a rotating machine as a block between two finite element models. The
# axial vector potential A satisfies Laplace's equation there. With s = ln(r) and L =
# ln(r2/r1), a harmonic of order m with values (q1, q2) on the circles has the energy
#
#     ν/2 [q1 q2] G_m [q1; q2],   G_m = m [coth(mL) -csch(mL); -csch(mL) coth(mL)],
#                                 G_0 = [1 -1; -1 1] / L,
#
# in a basis orthonormal in θ. The traces of the finite element functions on the circles are
# piecewise polynomials φ_i(θ), and q = B u with B_mi = ∫ φ_i e_m dθ. So
#
#     K = B' (ν G) B
#
# is symmetric and positive semidefinite for any number of orders and any two meshes. A rotor
# angle α turns the pair (cos mθ, sin mθ) of the rotor trace by mα, which touches only the
# rotor-stator part of K. As Σφ_i = 1, constants give no flux and the total fluxes balance.
# This is the air-gap element of Abdel-Razek et al. (1982) in the form of De Gersem & Weiland
# (arXiv:2312.16984), with integrated instead of nodal matching.
#
# 2. `AnnulusDomain`, a spectral domain with polynomials in r, for sources and diffusion. It
# uses the one-dimensional tools of cylinder.jl.

using FastGaussQuadrature: gausslegendre
using LinearAlgebra: LinearAlgebra, Symmetric, mul!

export AirGap, AirGapOperator, airgap_orders, circle_trace, airgap_matrix, airgap_flux, airgap_energy, airgap_torque
export airgap_ports, airgap_harmonics, airgap_field, airgap_stress_torque
export AnnulusDomain, annulus_dtn, airgap_dtn

"""
    circle_trace(θ, orders; elements = nothing, sectors = 1, antiperiodic = false) -> B

Matrix from nodal values on a circle to Fourier coefficients in the basis `1/√(2π)`,
`cos(mθ)/√π`, `sin(mθ)/√π`: `B[k, i] = ∫ φ_i cos(m_k θ)`, then the sines in rows
`length(orders) + k`. Node `i` is at the angle `θ[i]`, in any order. Each column of
`elements` lists the nodes of one boundary element, on which `φ_i` is the Lagrange
polynomial in `θ` through those nodes; the default joins neighbouring nodes linearly.

With `sectors = S` the nodes cover an angle `2π/S`, without the repeated end node, and the
field continues with the factor 1 or, if `antiperiodic`, -1. `B` then has a factor `√S`,
which makes `u' B' G B u` the value for one sector.
"""
function circle_trace(θ::AbstractVector, orders; elements = nothing, sectors::Integer = 1, antiperiodic::Bool = false)
    θ = Float64.(θ)
    period = 2π / sectors
    if elements === nothing
        ring = sortperm(mod.(θ, period))
        elements = permutedims([ring circshift(ring, -1)])
    end
    degree = size(elements, 1) - 1
    shifts = zeros(Int, size(elements))      # periods to add so that each element is connected
    for e in axes(elements, 2), a in 2:(degree + 1)
        shifts[a, e] = round(Int, (θ[elements[1, e]] - θ[elements[a, e]]) / period)
    end
    corners = [θ[elements[a, e]] + period * shifts[a, e] for a in axes(elements, 1), e in axes(elements, 2)]
    widths = vec(maximum(corners; dims = 1) .- minimum(corners; dims = 1))
    isapprox(sum(widths), period; rtol = 1.0e-10) && allunique(mod.(round.(θ ./ period; digits = 12), 1)) ||
        throw(ArgumentError("the elements must cover the sector exactly once, with distinct nodes"))

    # The number of points resolves the shortest wave on the widest element to round-off.
    x, w = gausslegendre(degree + 10 + ceil(Int, maximum(orders; init = 0) * maximum(widths) / 2))
    count = length(orders)
    B = zeros(2count, length(θ))
    for e in axes(elements, 2)
        nodes_e = @view corners[:, e]
        points = minimum(nodes_e) .+ widths[e] .* (x .+ 1) ./ 2
        for a in axes(elements, 1)
            φ = [prod((t - nodes_e[b]) / (nodes_e[a] - nodes_e[b]) for b in eachindex(nodes_e) if b != a) for t in points]
            φ .*= w .* (widths[e] / 2 * (antiperiodic && isodd(shifts[a, e]) ? -1 : 1) * sqrt(sectors))
            for (k, m) in enumerate(orders)
                scale = m == 0 ? 1 / sqrt(2π) : 1 / sqrt(π)
                B[k, elements[a, e]] += scale * sum(φ .* cos.(m .* points))
                B[count + k, elements[a, e]] += scale * sum(φ .* sin.(m .* points))
            end
        end
    end
    return B
end

"""
    circle_trace(θ, W, orders; sectors = 1) -> B

The same matrix from the caller's own shape functions: `θ` are quadrature points on the circle
and `W[q, i]` is the weight of point `q`, in radians, times `φ_i` there. For antiperiodic
sectors the caller puts the sign of a repeated end node into `W`.

The rule must integrate `φ_i cos(mθ)` up to the highest order `m`, on every element. A poor rule
gives wrong coefficients while fluxes and energy still balance to round-off. The other method
integrates to round-off by itself.
"""
function circle_trace(θ::AbstractVector, W::AbstractMatrix, orders; sectors::Integer = 1)
    size(W, 1) == length(θ) || throw(DimensionMismatch("W must have one row per point"))
    scale = [sqrt(sectors) * (m == 0 ? 1 / sqrt(2π) : 1 / sqrt(π)) for m in orders]
    phase = Float64.(θ)' .* orders
    return vcat(scale .* cos.(phase), scale .* sin.(phase)) * W
end

"`airgap_dtn(m, r1, r2)`: `(diagonal, coupling)` of the 2x2 matrix `G_m` from values on the two circles to `r ∂A/∂n`."
function airgap_dtn(m, r1, r2)
    L = log(r2 / r1)
    m == 0 && return 1 / L, -1 / L
    return m * coth(m * L), -m * csch(m * L)
end

struct AirGap{T, V <: AbstractVector{T}, A <: AbstractMatrix{T}}
    orders::V          # m, length M
    rotor::A           # (2M, n_rotor) trace matrix, cosines then sines
    stator::A          # (2M, n_stator)
    self::V            # (2M) ν times the diagonal of G_m
    mutual::V          # (2M) ν times the coupling of G_m
    rotor_self::A      # (n_rotor, n_rotor), independent of α
    stator_self::A     # (n_stator, n_stator), independent of α
    r1::T
    r2::T
    reluctivity::T
    sectors::Int
end

"""
    AirGap(θ_rotor, θ_stator, r1, r2; orders, reluctivity = 1/μ0, rotor_elements, stator_elements,
           sectors = 1, antiperiodic = false, ArrayType = Array, T = Float64)

Air gap between a rotor model that ends at the radius `r1` and a stator model that starts at
`r2`, coupling their nodal values of the axial vector potential `A` with harmonics up to
order `orders`. `θ_rotor` are the node angles in the rotor's own frame and `θ_stator` in the
stator's: at the rotor angle `α` rotor node `j` is at `θ_rotor[j] + α`. The two meshes need not
match. See `circle_trace` for the elements and the sectors.

The finite element equations are `K_fe u + airgap_matrix(gap, α) u = load`, per unit axial
length and, with `sectors > 1`, for one sector. Nothing else is needed at the two circles.
"""
function AirGap(
        θ_rotor, θ_stator, r1::Real, r2::Real; orders::Integer, reluctivity::Real = 1 / (4π * 1.0e-7),
        rotor_elements = nothing, stator_elements = nothing, sectors::Integer = 1, antiperiodic::Bool = false,
        ArrayType = Array, T = Float64,
    )
    0 < r1 < r2 || throw(ArgumentError("need 0 < r1 < r2"))
    m = airgap_orders(orders; sectors, antiperiodic)
    Br = circle_trace(θ_rotor, m; elements = rotor_elements, sectors, antiperiodic)
    Bs = circle_trace(θ_stator, m; elements = stator_elements, sectors, antiperiodic)
    return AirGap(Br, Bs, m, r1, r2; reluctivity, sectors, ArrayType, T)
end

"`airgap_orders(highest; sectors = 1, antiperiodic = false)`: angular orders up to `highest` that a field with this symmetry contains."
function airgap_orders(highest::Integer; sectors::Integer = 1, antiperiodic::Bool = false)
    antiperiodic && isodd(sectors) && throw(ArgumentError("antiperiodic sectors come in even number"))
    m = collect((antiperiodic ? sectors ÷ 2 : 0):sectors:highest)
    isempty(m) && throw(ArgumentError("no harmonic up to order $highest has this symmetry"))
    return m
end

"""
    AirGap(B_rotor, B_stator, orders, r1, r2; reluctivity = 1/μ0, sectors = 1, ArrayType = Array, T = Float64)

The same from trace matrices of `circle_trace` for the list `orders`, see `airgap_orders`.
"""
function AirGap(
        Br::AbstractMatrix, Bs::AbstractMatrix, m::AbstractVector, r1::Real, r2::Real;
        reluctivity::Real = 1 / (4π * 1.0e-7), sectors::Integer = 1, ArrayType = Array, T = Float64,
    )
    0 < r1 < r2 || throw(ArgumentError("need 0 < r1 < r2"))
    size(Br, 1) == size(Bs, 1) == 2 * length(m) || throw(DimensionMismatch("the trace matrices need two rows per order"))
    G = reluctivity .* stack(airgap_dtn.(m, r1, r2))
    self, mutual = repeat(G[1, :], 2), repeat(G[2, :], 2)
    convert_(x) = ArrayType(T.(x))
    return AirGap(
        convert_(m), convert_(Br), convert_(Bs), convert_(self), convert_(mutual),
        convert_(Br' * (self .* Br)), convert_(Bs' * (self .* Bs)), T(r1), T(r2), T(reluctivity), Int(sectors),
    )
end

"""
    airgap_ports(gap) -> (; orders, B_rotor, B_stator, g_self, g_mutual, reluctivity, sectors, r1, r2)

The block as constant real `Float64` arrays on the host, for a model in which the rotor angle
`α` is a variable. It has no states. The `M` orders `m` come with cosine rows `1:M` and sine
rows `M .+ (1:M)`; `g_self` and `g_mutual` have length `M`. Per metre of axial length:

    q_r = B_rotor u_r,   q_s = B_stator u_s                       amplitudes, Wb/m
    p = cos(mα) q_r[cos] - sin(mα) q_r[sin]                       rotor amplitudes seen from
    s = sin(mα) q_r[cos] + cos(mα) q_r[sin]                       the stator
    h_s[cos] = g_self q_s[cos] + g_mutual p                       amplitude fluxes, A
    h_s[sin] = g_self q_s[sin] + g_mutual s
    h_r[cos] = g_self q_r[cos] + g_mutual ( cos(mα) q_s[cos] + sin(mα) q_s[sin])
    h_r[sin] = g_self q_r[sin] + g_mutual (-sin(mα) q_s[cos] + cos(mα) q_s[sin])
    f_r = B_rotor' h_r,  f_s = B_stator' h_s                      nodal fluxes, A
    torque = sectors * Σ m g_mutual (q_s[cos] s - q_s[sin] p)     on the rotor, N m/m

`u` are nodal vector potentials (Wb/m), `B` is dimensionless and `g` in m/H. The block takes
potentials and returns fluxes: it is an admittance, the inverse kind of the matrix `S` of
`cylinder_ports`. With `A` as potential and `-ν∇A` as flux density, `f` is positive into the
block, and `f[i]` is the integral of `φ_i` times the flux density, not a total per port.

To keep unknowns for the amplitudes in a sparse solver, use the fluxes `h` alone and the inverse
relation, in which `m > 0` has `(q_r, q_s) = [g_self -g_mutual; -g_mutual g_self] / (reluctivity m)^2`
times the unrotated pair of fluxes, and `m = 0` the single flux `h_s = -h_r = g_self (q_s - q_r)`. The
whole system is then symmetric. Keeping both `q` and `h` is equally exact, but at high orders a
sparse LU factorisation of that badly scaled matrix needs iterative refinement.
"""
function airgap_ports(gap::AirGap)
    host(x) = Float64.(Array(x))
    M = length(gap.orders)
    return (;
        orders = round.(Int, host(gap.orders)), B_rotor = host(gap.rotor), B_stator = host(gap.stator),
        g_self = host(gap.self)[1:M], g_mutual = host(gap.mutual)[1:M],
        reluctivity = Float64(gap.reluctivity), gap.sectors, r1 = Float64(gap.r1), r2 = Float64(gap.r2),
    )
end

# The n-th derivative in α of the rotor coefficients q (2M, k) seen from the stator: the pair
# of order m is turned by mα. `α` is a number or one angle per column.
function _airgap_turn(gap, q, α, derivative)
    M = length(gap.orders)
    phase = gap.orders .* (α isa Number ? α : transpose(α))
    amplitude = gap.orders .^ derivative
    c, s = amplitude .* cos.(phase .+ derivative * oftype(gap.r1, π) / 2), amplitude .* sin.(phase .+ derivative * oftype(gap.r1, π) / 2)
    a, b = view(q, 1:M, :), view(q, (M + 1):(2M), :)
    return vcat(c .* a .- s .* b, s .* a .+ c .* b)
end

"""
    airgap_matrix(gap, α; derivative = 0)

The symmetric matrix `K(α)` from nodal potentials `[u_rotor; u_stator]` to nodal fluxes, or its
first, second, ... derivative in `α`. Only the rotor-stator part depends on `α`.
"""
function airgap_matrix(gap::AirGap, α::Number; derivative::Integer = 0)
    coupling = gap.stator' * (gap.mutual .* _airgap_turn(gap, gap.rotor, α, derivative))
    derivative == 0 && return [gap.rotor_self coupling'; coupling gap.stator_self]
    n, k = size(gap.stator_self, 1), size(gap.rotor_self, 1)
    return [fill!(similar(coupling, k, k), 0) coupling'; coupling fill!(similar(coupling, n, n), 0)]
end

_airgap_columns(u::AbstractVector) = reshape(u, :, 1)
_airgap_columns(u::AbstractMatrix) = u

"""
    airgap_flux(gap, u_rotor, u_stator, α; derivative = 0) -> (f_rotor, f_stator)

Product of `airgap_matrix` with nodal potentials, without the matrix. `f` is the boundary term
that the finite element models need: `f_rotor[i] = -∮ ν ∂A/∂r φ_i r1 dθ` and `f_stator[i] = +∮
ν ∂A/∂r φ_i r2 dθ`, with `ν ∂A/∂r = -H_θ` in the gap, each projected on the retained harmonics.

If `u_rotor` and `u_stator` are matrices, each column is one case, and `α` may be a vector with
one angle per case.
"""
function airgap_flux(gap::AirGap, u_rotor, u_stator, α; derivative::Integer = 0)
    qr, qs = gap.rotor * _airgap_columns(u_rotor), gap.stator * _airgap_columns(u_stator)
    # Turning back by α is the transpose; for derivatives it changes sign with α.
    to_stator = gap.mutual .* _airgap_turn(gap, qr, α, derivative)
    to_rotor = (-1)^derivative .* gap.mutual .* _airgap_turn(gap, qs, -α, derivative)
    if derivative == 0
        to_stator = to_stator .+ gap.self .* qs
        to_rotor = to_rotor .+ gap.self .* qr
    end
    fr, fs = gap.rotor' * to_rotor, gap.stator' * to_stator
    return u_rotor isa AbstractVector ? (vec(fr), vec(fs)) : (fr, fs)
end

"""
    AirGapOperator(gap, α; derivative = 0)

`airgap_matrix(gap, α; derivative)` as a symmetric matrix-free operator on `[u_rotor; u_stator]`
with `size`, `*` and `mul!`, for iterative solvers. It allocates its intermediate arrays.
"""
struct AirGapOperator{G <: AirGap, S <: Number}
    gap::G
    α::S
    derivative::Int
end
AirGapOperator(gap::AirGap, α::Number; derivative::Integer = 0) = AirGapOperator(gap, α, Int(derivative))
Base.eltype(::AirGapOperator{<:AirGap{T}}) where {T} = T
Base.size(op::AirGapOperator) = (n = size(op.gap.rotor, 2) + size(op.gap.stator, 2); (n, n))
Base.size(op::AirGapOperator, d::Integer) = d <= 2 ? size(op)[d] : 1
function Base.:*(op::AirGapOperator, u::AbstractVector)
    k = size(op.gap.rotor, 2)
    return vcat(airgap_flux(op.gap, u[1:k], u[(k + 1):end], op.α; op.derivative)...)
end
LinearAlgebra.mul!(f::AbstractVector, op::AirGapOperator, u::AbstractVector) = copyto!(f, op * u)

# u' K^(n)(α) u / 2 for each case.
function _airgap_form(gap, u_rotor, u_stator, α, derivative)
    qr, qs = gap.rotor * _airgap_columns(u_rotor), gap.stator * _airgap_columns(u_stator)
    form = sum(qs .* gap.mutual .* _airgap_turn(gap, qr, α, derivative); dims = 1)
    derivative == 0 && (form = form .+ sum(gap.self .* (qr .^ 2 .+ qs .^ 2); dims = 1) ./ 2)
    return u_rotor isa AbstractVector ? sum(form) : vec(form)
end

"`airgap_energy(gap, u_rotor, u_stator, α)`: magnetic energy in the whole gap per unit length, one value per column."
airgap_energy(gap::AirGap, u_rotor, u_stator, α) = gap.sectors .* _airgap_form(gap, u_rotor, u_stator, α, 0)

"""
    airgap_torque(gap, u_rotor, u_stator, α; derivative = 0)

Torque on the rotor in the direction of increasing `α`, of the whole machine per unit axial
length: `-∂(energy)/∂α` at fixed nodal potentials, which is the virtual work principle at
fixed flux. Its derivative in `α` at fixed potentials is given by `derivative = 1`, and that in
the potentials of one sector is `-sectors * airgap_flux(...; derivative = 1)`.
"""
airgap_torque(gap::AirGap, u_rotor, u_stator, α; derivative::Integer = 0) =
    -gap.sectors .* _airgap_form(gap, u_rotor, u_stator, α, derivative + 1)

"""
    airgap_harmonics(gap, u_rotor, u_stator, α)

Amplitudes `(; orders, inner, outer)` of `A` on the two circles in the stator frame, on the
host: `A = Σ inner[k, 1] cos(m_k θ) + inner[k, 2] sin(m_k θ)`.
"""
function airgap_harmonics(gap::AirGap, u_rotor::AbstractVector, u_stator::AbstractVector, α::Number)
    m = Float64.(Array(gap.orders))
    scale = sqrt(gap.sectors) .* [k == 0 ? 1 / sqrt(2π) : 1 / sqrt(π) for k in m]
    pair(q) = scale .* reshape(Float64.(Array(q)), :, 2)
    inner = _airgap_turn(gap, _airgap_columns(gap.rotor * u_rotor), α, 0)
    return (; orders = m, inner = pair(inner), outer = pair(gap.stator * u_stator))
end

# Weights of the inner and outer amplitudes at r in the potential, and in r ∂A/∂r. The
# exponentials are combined so that nothing overflows at high order.
function _airgap_radial(m, r1, r2, r)
    L, x, y = log(r2 / r1), log(r2 / r), log(r / r1)
    m == 0 && return (x / L, y / L), (-1 / L, 1 / L)
    fraction(z, sign) = exp(m * (z - L)) * (1 + sign * exp(-2m * z)) / -expm1(-2m * L)
    return (fraction(x, -1), fraction(y, -1)), (-m * fraction(x, 1), m * fraction(y, 1))
end

"""
    airgap_field(gap, u_rotor, u_stator, α, r, θ) -> (; A, Br, Bθ)

Potential and flux density at the radii `r` and stator-frame angles `θ` (broadcast together).
"""
function airgap_field(gap::AirGap, u_rotor, u_stator, α, r, θ)
    h = airgap_harmonics(gap, u_rotor, u_stator, α)
    r1, r2 = Float64(gap.r1), Float64(gap.r2)
    values = broadcast(r, θ) do ρ, t
        A = Br = Bθ = 0.0
        for (k, m) in enumerate(h.orders)
            (p1, p2), (d1, d2) = _airgap_radial(m, r1, r2, ρ)
            a, b = p1 * h.inner[k, 1] + p2 * h.outer[k, 1], p1 * h.inner[k, 2] + p2 * h.outer[k, 2]
            c, s = cos(m * t), sin(m * t)
            A += a * c + b * s
            Br += m * (b * c - a * s) / ρ
            Bθ -= (d1 * h.inner[k, 1] + d2 * h.outer[k, 1]) * c / ρ + (d1 * h.inner[k, 2] + d2 * h.outer[k, 2]) * s / ρ
        end
        return A, Br, Bθ
    end
    return (; A = getindex.(values, 1), Br = getindex.(values, 2), Bθ = getindex.(values, 3))
end

"""
    airgap_stress_torque(gap, u_rotor, u_stator, α, r)

The torque of `airgap_torque` from the Maxwell stress on the circle of radius `r`, `r² ∮ ν B_r
B_θ dθ`, integrated analytically. It does not depend on `r`.
"""
function airgap_stress_torque(gap::AirGap, u_rotor, u_stator, α, r)
    h = airgap_harmonics(gap, u_rotor, u_stator, α)
    return -Float64(gap.reluctivity) * π * sum(enumerate(h.orders)) do (k, m)
        (p1, p2), (d1, d2) = _airgap_radial(m, Float64(gap.r1), Float64(gap.r2), r)
        a, b = p1 .* h.inner[k, :] .+ p2 .* h.outer[k, :], d1 .* h.inner[k, :] .+ d2 .* h.outer[k, :]
        m * (a[2] * b[1] - a[1] * b[2])
    end
end

# Spectral domain: Δu on the annulus, e^{imθ}/√(2π) times polynomials of degree N in r. For
# each order the radial problem ∫(u'v' + m²uv/r²) r dr is diagonalised once, as in cylinder.jl.

struct AnnulusDomain <: AbstractSpectralDomain
    M::Int
    N::Int
    nr::Int
    nθ::Int
    r1::Float64
    r2::Float64
    h_inner::Float64
    h_outer::Float64
end

"""
    AnnulusDomain(M, N; r1 = 1, r2 = 2, h_inner = 0, h_outer = 0, oversample = 1)

Annulus with angular orders up to `M` and polynomials in `r` of degree `N >= 2`. On each wall
`∂u/∂n + h u = g`, where 0 is a prescribed flux `g`, and `h = Inf` a prescribed value `g`.
Grid arrays are `(nr, nθ)`, with Gauss–Legendre radii that exclude the walls.
"""
function AnnulusDomain(M::Integer, N::Integer; r1::Real = 1, r2::Real = 2, h_inner::Real = 0, h_outer::Real = 0, oversample::Real = 1)
    0 < r1 < r2 || throw(ArgumentError("need 0 < r1 < r2"))
    M >= 0 && N >= 2 || throw(ArgumentError("need M >= 0 and N >= 2"))
    min(h_inner, h_outer) >= 0 && oversample >= 1 || throw(ArgumentError("need h >= 0 and oversample >= 1"))
    return AnnulusDomain(M, N, ceil(Int, oversample * N) + 2, 2 * ceil(Int, oversample * M) + 2, r1, r2, h_inner, h_outer)
end

# Radii, weights of r dr, basis values and stiffness without walls. 1/r is not a polynomial:
# extra points integrate it to round-off, their number growing with r2/r1.
function _annulus_radial(d::AnnulusDomain, m, points)
    x, w = gausslegendre(points)
    ζ, h = (x .+ 1) ./ 2, d.r2 - d.r1
    r = d.r1 .+ h .* ζ
    P, dP = _cylinder_slab_functions(d.N, ζ)
    dP ./= h
    weight = w .* (h / 2) .* r
    return r, weight, P, dP' * (weight .* dP) .+ m^2 .* (P' * (weight ./ r .^ 2 .* P))
end
_annulus_points(d) = d.N + 20 + ceil(Int, 10 * sqrt(d.r2 / d.r1))

struct AnnulusPlan{T, A3, A2, V} <: AbstractSpectralPlan
    domain::AnnulusDomain
    values::A3            # (nr, n, M+1): R_mn(r)
    adjoint::A3           # (n, nr, M+1), with weights
    synthesis::A2         # (2(M+1), nθ): cosines, then minus sines
    analysis::A2          # (nθ, 2(M+1))
    wall_load::A3         # (n, 2, M+1): mode loads of unit data on the inner and outer wall
    wall_lift::A3         # (nr, 2, M+1)
    eigenvalues::A2       # (n, M+1)
    r::A2
    θ::A2
    quadrature::A2
    radii::V
    derivatives::A3       # R_mn'(r)
    derivatives_adjoint::A3
    trace::A3             # (n, 2, M+1): R_mn on the walls
    wall_dlift::A3        # derivative of wall_lift
    extrapolation::A2     # (2, nr): values on the walls of a polynomial given on the grid
    modes::Vector{CylinderModes}
    wall_grid::A2         # (2, nθ) scratch
    wall_spectrum::A2     # (2, 2(M+1)) scratch
    lift_spectrum::A2     # (nr, 2(M+1)) scratch
end

coordinates(::AnnulusDomain) = (r = :radial, θ = :periodic)
frame(::AnnulusDomain) = (r = (1, _unit_scale), θ = (2, (r, θ) -> r))
_to_cartesian(::AnnulusDomain, r, θ) = (r .* cos.(θ), r .* sin.(θ))
wall_faces(d::AnnulusDomain) = (inner = d.h_inner, outer = d.h_outer)
_with_walls(d::AnnulusDomain, h) = _replace(d; h_inner = get(h, :inner, d.h_inner), h_outer = get(h, :outer, d.h_outer))
_wall_position(d::AnnulusDomain, face) = (1, face === :inner ? d.r1 : d.r2)
_annulus_face(face) = face === :inner ? 1 : 2

"""
    plan(d::AnnulusDomain, ArrayType = Array, T = Float64)

Coefficients have size `(n, M+1)`: radial mode, in order of increasing decay rate, and angular
order.
"""
function plan(d::AnnulusDomain, ::Type{ArrayType} = Array, ::Type{T} = Float64) where {ArrayType <: AbstractArray, T <: AbstractFloat}
    (; M, N, nr, nθ) = d
    biot = [d.h_inner, d.h_outer] .* [d.r1, d.r2]      # the wall element is r dθ
    r, weight, P, _ = _annulus_radial(d, 0, nr)
    θ = 2π .* (0:(nθ - 1)) ./ nθ
    n = N + 1 - count(isinf, biot)
    values, wall_load, wall_lift = zeros(nr, n, M + 1), zeros(n, 2, M + 1), zeros(nr, 2, M + 1)
    derivatives, trace, wall_dlift = zero(values), zero(wall_load), zero(wall_lift)
    eigenvalues = zeros(n, M + 1)
    dP = _cylinder_slab_functions(N, (r .- d.r1) ./ (d.r2 - d.r1))[2] ./ (d.r2 - d.r1)
    modes = map(0:M) do m
        _, fine_weight, fine, stiffness = _annulus_radial(d, m, _annulus_points(d))
        q = _cylinder_modes(fine, fine_weight, stiffness, biot; conserved = m == 0 && biot == [0, 0])
        values[:, :, m + 1] = P * q.X
        eigenvalues[:, m + 1] = -q.λ
        for (i, radius) in enumerate((d.r1, d.r2))
            wall_load[:, i, m + 1] = isinf(biot[i]) ? q.load[:, i] : radius .* q.X[i, :]
        end
        wall_lift[:, :, m + 1] = P * q.lift
        derivatives[:, :, m + 1], wall_dlift[:, :, m + 1] = dP * q.X, dP * q.lift
        trace[:, :, m + 1] = transpose(q.X[1:2, :])
        q
    end
    # Expansion in Legendre polynomials, which are (±1)^k on the walls.
    x, w = gausslegendre(nr)
    legendre = ones(nr, nr)
    nr > 1 && (legendre[:, 2] = x)
    for k in 2:(nr - 1)
        legendre[:, k + 1] = ((2k - 1) .* x .* legendre[:, k] .- (k - 1) .* legendre[:, k - 1]) ./ k
    end
    extrapolation = [sum(sign^k * (k + 0.5) * w[i] * legendre[i, k + 1] for k in 0:(nr - 1)) for sign in (-1, 1), i in 1:nr]
    phase = (0:M) .* θ'
    synthesis = [(m == 0 ? 1 : 2) / sqrt(2π) for m in 0:M] .* cos.(phase), [-2 / sqrt(2π) for m in 0:M] .* sin.(phase)
    analysis = permutedims([cos.(phase); .-sin.(phase)]) .* (sqrt(2π) / nθ)
    move(x) = ArrayType(T.(x))
    adjoint = permutedims(values .* weight, (2, 1, 3))
    return AnnulusPlan{T, typeof(move(values)), typeof(move(eigenvalues)), typeof(move(r))}(
        d, move(values), move(adjoint), move(vcat(synthesis...)), move(analysis), move(wall_load), move(wall_lift),
        move(eigenvalues), move(reshape(r, :, 1)), move(reshape(θ, 1, :)), move(weight .* fill(2π / nθ, 1, nθ)), move(r),
        move(derivatives), move(permutedims(derivatives .* weight, (2, 1, 3))), move(trace), move(wall_dlift), move(extrapolation), modes,
        move(zeros(2, nθ)), move(zeros(2, 2(M + 1))), move(zeros(nr, 2(M + 1))),
    )
end

gridsize(p::AnnulusPlan) = size(p.quadrature)
coeffsize(p::AnnulusPlan) = size(p.eigenvalues)
laplacian_eigenvalues(p::AnnulusPlan) = p.eigenvalues
"`nodes(p::AnnulusPlan)`: `(r, θ)`, in the order of the grid dimensions."
nodes(p::AnnulusPlan) = (p.r, p.θ)
quadrature_weights(p::AnnulusPlan) = p.quadrature
quadrature_weights(p::AnnulusPlan, face::Symbol) = fill!(similar(p.wall_grid, _wall_size(p, face)), _wall_position(p.domain, face)[2] * 2π / p.domain.nθ)
derivative_symbols(p::AnnulusPlan) = (; ∂θ = im .* transpose(similar(p.radii, p.domain.M + 1) .= 0:p.domain.M))

# table (a, b, M+1) times v (b, M+1), order by order.
_annulus_radial_apply(table, v) = dropdims(sum(table .* reshape(v, 1, size(v)...); dims = 2); dims = 2)

function analyze(p::AnnulusPlan, u)
    c = u * p.analysis
    K = p.domain.M + 1
    return _annulus_radial_apply(p.adjoint, complex.(view(c, :, 1:K), view(c, :, (K + 1):(2K))))
end

function _annulus_angular(p, c)
    return hcat(real.(c), imag.(c)) * p.synthesis
end
synthesize(p::AnnulusPlan, a) = _annulus_angular(p, _annulus_radial_apply(p.values, a))
analyze!(a, p::AnnulusPlan, u) = copyto!(a, analyze(p, u))
synthesize!(u, p::AnnulusPlan, a) = copyto!(u, synthesize(p, a))

"`gradient(p::AnnulusPlan, a)`: grid components `(∂r, ∂θ/r)`."
function gradient(p::AnnulusPlan, a)
    vθ = synthesize(p, derivative_symbols(p).∂θ .* a)
    vθ ./= p.r
    return _annulus_angular(p, _annulus_radial_apply(p.derivatives, a)), vθ
end

"""
    divergence(p::AnnulusPlan, v; noflux = false)

Coefficients of the projection of `div v` for grid components `v = (v_r, v_θ)`, in the weak form of
`divergence(p::BallPlan, v)`. The grid has no nodes on the walls: `v_r` is extrapolated to them.
"""
function divergence(p::AnnulusPlan, (vr, vθ)::NTuple{2, AbstractArray}; noflux::Bool = false)
    K = p.domain.M + 1
    coefficients(v) = (c = v * p.analysis; complex.(view(c, :, 1:K), view(c, :, (K + 1):(2K))))
    radial = coefficients(vr)
    out = derivative_symbols(p).∂θ .* _annulus_radial_apply(p.adjoint, coefficients(vθ ./ p.r)) .- _annulus_radial_apply(p.derivatives_adjoint, radial)
    noflux && return out
    walls = p.extrapolation * radial
    for (i, scale) in ((1, -p.domain.r1), (2, p.domain.r2))
        out .+= eltype(p.r)(scale) .* view(p.trace, :, i, :) .* view(walls, i:i, :)
    end
    return out
end

# Fourier coefficients of the data on both circles, real and imaginary parts, in `p.wall_spectrum`.
# `fixed` leaves out faces with finite h.
function _annulus_wall_spectrum!(p, walls; fixed = false)
    fill!(p.wall_grid, 0)
    _foreach_wall(walls) do face, g
        _check_face_data(p, face, g)
        fixed && !_is_fixed(p, face) && return nothing
        view(p.wall_grid, _annulus_face(face):_annulus_face(face), :) .= g isa Number ? g : transpose(g)
        return nothing
    end
    return mul!(p.wall_spectrum, p.wall_grid, p.analysis)
end
function _add_wall_loads!(b, p::AnnulusPlan, walls)
    c, K, load = _annulus_wall_spectrum!(p, walls), p.domain.M + 1, p.wall_load
    b .+= view(load, :, 1, :) .* complex.(view(c, 1:1, 1:K), view(c, 1:1, (K + 1):(2K))) .+
        view(load, :, 2, :) .* complex.(view(c, 2:2, 1:K), view(c, 2:2, (K + 1):(2K)))
    return b
end
# Grid values of the lift from `p.wall_spectrum`, or of its derivative in θ.
function _annulus_lift!(w, p, table; ∂θ = false)
    c, s, K = p.wall_spectrum, p.lift_spectrum, p.domain.M + 1
    re, im_ = 1:K, (K + 1):(2K)
    for (out, in) in ((re, re), (im_, im_))
        view(s, :, out) .= view(table, :, 1, :) .* view(c, 1:1, in) .+ view(table, :, 2, :) .* view(c, 2:2, in)
    end
    if ∂θ
        # im * order times the coefficients, with `w` free for one half: nθ > M.
        half = view(w, :, 1:K)
        half .= view(s, :, re)
        view(s, :, re) .= .-(0:(K - 1))' .* view(s, :, im_)
        view(s, :, im_) .= (0:(K - 1))' .* half
    end
    return mul!(w, s, p.synthesis)
end
function _wall_lift!(w, p::AnnulusPlan, walls)
    _annulus_wall_spectrum!(p, walls; fixed = true)
    return _annulus_lift!(w, p, p.wall_lift)
end
function _wall_lift_gradient!((vr, vθ), p::AnnulusPlan, walls)
    _annulus_wall_spectrum!(p, walls; fixed = true)
    _annulus_lift!(vr, p, p.wall_dlift)
    _annulus_lift!(vθ, p, p.wall_lift; ∂θ = true)
    vθ ./= p.r
    return nothing
end

evaluate(p::AnnulusPlan, a, x::AbstractArray, y::AbstractArray) = (a = Array(a); _evaluate_annulus(p, m -> p.modes[m + 1].X * a[:, m + 1], x, y))
function _evaluate_lift(p::AnnulusPlan, walls, (x, y))
    c, K = Array(_annulus_wall_spectrum!(p, walls; fixed = true)), p.domain.M + 1
    data = complex.(c[:, 1:K], c[:, (K + 1):(2K)])
    return _evaluate_annulus(p, m -> p.modes[m + 1].lift * data[:, m + 1], x, y)
end
# `columns(m)` are the coefficients of order m in the basis of `_cylinder_slab_functions`.
function _evaluate_annulus(p::AnnulusPlan{T}, columns, x, y) where {T}
    (; M, N, r1, r2) = p.domain
    x, y, shape = vec(Float64.(Array(x))), vec(Float64.(Array(y))), size(x)
    P, θ = _cylinder_slab_functions(N, (hypot.(x, y) .- r1) ./ (r2 - r1))[1], atan.(y, x)
    total = sum(m -> (m == 0 ? 1 : 2) .* real.((P * columns(m)) .* cis.(m .* θ)), 0:M)
    return reshape(T.(total ./ sqrt(2π)), shape)
end

solve_poisson(p::AnnulusPlan, f; shift = 0) = solve_poisson(p, f, (;); shift)

"""
    annulus_dtn(d::AnnulusDomain, m)

The 2x2 matrix from values of order `m` on the walls to `r ∂u/∂n` for `Δu = 0`, from the
polynomial basis: the Galerkin approximation of `airgap_dtn`, from above.
"""
function annulus_dtn(d::AnnulusDomain, m::Integer)
    K = _annulus_radial(d, m, _annulus_points(d))[4]
    walls, bubbles = 1:2, 3:(d.N + 1)
    return K[walls, walls] .- K[walls, bubbles] * (Symmetric(K[bubbles, bubbles]) \ K[bubbles, walls])
end
