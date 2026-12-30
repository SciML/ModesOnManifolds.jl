# Maxwell's equations in the unit ball with a perfectly conducting wall.
#
# D and B are written with scalars, r = r r̂ the position vector and ∇₁ the unit-sphere
# gradient:
#
#     curl(T r) = -r̂ × ∇₁T,
#     curl curl(P r) = r̂ l(l+1) P/r + ∇₁(P' + P/r),      curl of it = curl(-ΔP r).
#
# The wall conditions E_tan = 0 and B_r = 0 become conditions on the scalars:
#
#     TE:  D = curl(T r), B = curl curl(P r),   T = P = 0          Dirichlet,
#     TM:  B = curl(T r), D = curl curl(P r),   T' + T = P' + P = 0    Robin, α = 1,
#
# The Dirichlet conditions hold exactly. The Robin one is a natural condition of the weak form:
# E_tan of a TM field vanishes at the wall with spectral accuracy, for resolved modes only.
#
# D may have a part -∇φ with φ = 0, carried by charge. The scalar bases of BallDomain
# diagonalise all three: for either wall the inner product of curl curl(P r) and
# curl curl(Q r) is l(l+1) times the weak form of -Δ that defines the basis, wall term
# included. With modes R_ln, eigenvalue -k², the state holds amplitudes scaled such that the
# energy of a mode is l(l+1) |amplitude|²/2 (without l(l+1) for φ):
#
#     fields 1, 2:  T of D, k P of B  (TE);     fields 3, 4:  T of B, k P of D  (TM);
#     field 5:  k φ;     field 6:  unused, so that states and grids both have six fields.

export CavityPlan, cavity_frequencies

"""
    CavityPlan(L, ArrayType = Array, T = Float64; degree = L, oversample = 1, options...)

Plan for electromagnetic fields in the unit ball with a perfectly conducting wall, for
[`maxwell_problem`](@ref). It joins two `BallDomain` plans, with Dirichlet walls for the
transverse electric and Robin walls for the transverse magnetic fields. `options` are those
of the ball's `plan`.

Fields are six grid arrays `(D_r, D_θ, D_φ, B_r, B_θ, B_φ)` in the orthonormal spherical
frame, on the grid of `BallDomain`, wall included. On the wall `B_r` is zero to round-off; the
tangential electric field is zero to spectral accuracy, so its size there measures resolution.
"""
struct CavityPlan{P<:BallPlan,A,G} <: AbstractSpectralPlan
    electric::P             # Dirichlet
    magnetic::P             # Robin, α = 1
    electric_k::A           # resonances, padded to the size of the magnetic ones
    magnetic_k::A
    over_r::NTuple{2,A}     # R/r, one table per wall; next R' + R/r and the adjoints
    tangential::NTuple{2,A}
    over_r_adjoint::NTuple{2,A}
    tangential_adjoint::NTuple{2,A}
    degrees::A              # l(l+1), shaped to coefficients
    inverse_degrees::A
    shells::NTuple{4,G}     # (L+1, L+1, nr) coefficient scratch
end

function CavityPlan(L::Integer, ::Type{ArrayType} = Array, ::Type{T} = Float64; degree::Integer = L, oversample::Real = 1, options...) where {ArrayType<:AbstractArray,T<:AbstractFloat}
    electric, magnetic = map(b -> plan(BallDomain(L; boundary = b, degree, oversample), ArrayType, T; options...), (:dirichlet, 1))
    plans = (electric, magnetic)
    r = magnetic.r                                   # (1, 1, nr)
    radii = permutedims(r, (1, 3, 2))
    over_r = map(p -> p.values ./ radii, plans)
    over_r_adjoint = map(p -> p.values_adjoint ./ r, plans)
    k = sqrt.(.-laplacian_eigenvalues(magnetic))
    padded = fill!(similar(k), 0)
    n = size(laplacian_eigenvalues(electric), 3)
    view(padded, :, :, 1:n) .= sqrt.(.-laplacian_eigenvalues(electric))
    degrees = reshape(magnetic.degrees .* (magnetic.degrees .+ 1), :, 1, 1)
    return CavityPlan(electric, magnetic, padded, k, over_r, map((p, q) -> p.derivatives .+ q, plans, over_r),
        over_r_adjoint, map((p, q) -> p.derivatives_adjoint .+ q, plans, over_r_adjoint), degrees,
        _safe_inverse.(degrees), ntuple(_ -> zero(magnetic.shells), 4))
end

gridsize(p::CavityPlan) = gridsize(p.magnetic)
coeffsize(p::CavityPlan) = coeffsize(p.magnetic)
laplacian_eigenvalues(p::CavityPlan) = laplacian_eigenvalues(p.magnetic)
derivative_symbols(p::CavityPlan) = derivative_symbols(p.magnetic)
nodes(p::CavityPlan) = nodes(p.magnetic)
cartesian_nodes(p::CavityPlan) = cartesian_nodes(p.magnetic)
quadrature_weights(p::CavityPlan) = quadrature_weights(p.magnetic)

"""
    cavity_frequencies(p::CavityPlan, l) -> (; te, tm)

Resonant angular frequencies of degree `l >= 1` in ascending order, for unit wave speed. The
highest of them are not resolved. The exact ones are the zeros of `j_l(k)` and of
`(k j_l(k))'`.
"""
function cavity_frequencies(p::CavityPlan, l::Integer)
    1 <= l <= p.magnetic.domain.sphere.L || throw(ArgumentError("need 1 <= l <= L"))
    positive(k) = filter(>(0), Array(view(k, l + 1, 1, :)))
    return (; te = positive(p.electric_k), tm = positive(p.magnetic_k))
end

# The modes of either wall; the electric arrays are shorter than the padded state.
_modes(p::BallPlan, a) = view(a, :, :, 1:coeffsize(p)[3])

# out .+= table applied to weight .* a
function _add_radial!(out, p::CavityPlan, wall, table, a, weight)
    q = wall == 1 ? p.electric : p.magnetic
    q.modes .= _modes(q, weight) .* _modes(q, a)
    _radial!(p.shells[4], q, table, q.modes)
    out .+= p.shells[4]
    return out
end

# Grid components of curl(T r) + curl curl(P r) - ∇φ, from T, kP and kφ.
function _solenoidal_field!(F, p::CavityPlan, (T_wall, T), (P_wall, P), φ)
    radial, spheroidal, toroidal, _ = p.shells
    foreach(s -> fill!(s, 0), p.shells)
    k = P_wall == 1 ? p.electric_k : p.magnetic_k
    inverse = _safe_inverse.(k)
    _add_radial!(radial, p, P_wall, p.over_r[P_wall], P, p.degrees .* inverse)
    _add_radial!(spheroidal, p, P_wall, p.tangential[P_wall], P, inverse)
    _add_radial!(toroidal, p, T_wall, (p.electric, p.magnetic)[T_wall].values, T, .-one.(k))
    if φ !== nothing
        inverse = .-_safe_inverse.(p.electric_k)
        _add_radial!(radial, p, 1, p.electric.derivatives, φ, inverse)
        _add_radial!(spheroidal, p, 1, p.over_r[1], φ, inverse)
    end
    _foreach_shell(p.magnetic) do s, i
        synthesize!(_shell(F[1], i), s, _shell(radial, i))
        _tangent_field!(_shell(F[2], i), _shell(F[3], i), s, _shell(spheroidal, i), _shell(toroidal, i))
    end
    return F
end

function _project_radial!(out, p::CavityPlan, wall, table, shells, weight)
    q = wall == 1 ? p.electric : p.magnetic
    _radial!(q.modes, q, table, shells)
    _modes(q, out) .+= _modes(q, weight) .* q.modes
    return out
end

# L² projection of the field F on the three families; adds to T, kP and kφ. Overwrites the
# tangential components of F.
function _project_field!((T_wall, T), (P_wall, P), φ, p::CavityPlan, F)
    radial, div, curl, _ = p.shells
    _foreach_shell(p.magnetic) do s, i
        analyze!(_shell(radial, i), s, _shell(F[1], i))
        _flux_transform!(_shell(div, i), _shell(curl, i), s, _shell(F[2], i), _shell(F[3], i))
    end
    k = P_wall == 1 ? p.electric_k : p.magnetic_k
    inverse = _safe_inverse.(k)
    _project_radial!(T, p, T_wall, (p.electric, p.magnetic)[T_wall].values_adjoint, curl, p.inverse_degrees .* one.(k))
    _project_radial!(P, p, P_wall, p.over_r_adjoint[P_wall], radial, inverse .* (p.degrees .> 0))
    _project_radial!(P, p, P_wall, p.tangential_adjoint[P_wall], div, .-inverse .* p.inverse_degrees)
    if φ !== nothing
        inverse = _safe_inverse.(p.electric_k)
        _project_radial!(φ, p, 1, p.electric.derivatives_adjoint, radial, .-inverse)
        _project_radial!(φ, p, 1, p.over_r_adjoint[1], div, inverse)
    end
    return nothing
end

"""
    to_coefficients(p::CavityPlan, U::Tuple)

State of the six grid fields `U = (D..., B...)`: the L² projection onto the span of the cavity
modes and, for `D`, of gradients that carry charge. `div B = 0`.
"""
function to_coefficients(p::CavityPlan, U::Tuple)
    length(U) == 6 || throw(DimensionMismatch("a cavity field has six components (D..., B...)"))
    u = new_state(p, 6)
    a = fields(u, Val(6))
    _project_field!((1, a[1]), (2, a[4]), a[5], p, (U[1], copy(U[2]), copy(U[3])))
    _project_field!((2, a[3]), (1, a[2]), nothing, p, (U[4], copy(U[5]), copy(U[6])))
    return u
end

to_grid(p::CavityPlan, u) = to_grid(p, fields(u, Val(6)))
function to_grid(p::CavityPlan, a::Tuple)
    U = _grids(p, 6)
    _solenoidal_field!(U[1:3], p, (1, a[1]), (2, a[4]), a[5])
    _solenoidal_field!(U[4:6], p, (2, a[3]), (1, a[2]), nothing)
    return U
end

struct CavityCurrent{F}
    current!::F
end

function (term::CavityCurrent)(dA, A, (; plan, dU), params, t)
    J = dU[1:3]
    foreach(j -> fill!(j, 0), J)
    term.current!(J, (; plan, a = A), params, t)
    _project_field!((1, dA[1]), (2, dA[4]), dA[5], plan, J)
    foreach(i -> dA[i] .*= -1, (1, 4, 5))
    return dA
end

"""
    maxwell_problem(p::CavityPlan; permittivity = 1, permeability = 1, current! = nothing, params = nothing)

Maxwell's equations in the unit ball with a perfectly conducting wall, for the six fields
`(D_r, D_θ, D_φ, B_r, B_θ, B_φ)` with constant material coefficients. Without currents a step
of any length is exact in time. `current!(J, ctx, params, t)` writes the grid components of
the current density; `to_grid(ctx.plan, ctx.a)` gives the six fields if it depends on them.
Charge, `div D`, follows from the divergence of `J`.

The time order is 4 if the current has no tangential part on the wall, as for `J = σ(x) D`.
Otherwise it is irregular until the step resolves the highest resonance, `dt *
maximum(p.magnetic_k) < 1` or so. Prescribed currents lose little; for a Hall current `b × D`
orders between 1 and 3 were observed, with either scheme. Ramp such a current up smoothly from zero and use `SpectralETDRK4K` to keep order 4.
"""
function maxwell_problem(p::CavityPlan; permittivity::Real = 1, permeability::Real = 1, current! = nothing, params = nothing)
    permittivity > 0 && permeability > 0 || throw(ArgumentError("permittivity and permeability must be positive"))
    T = eltype(p.magnetic_k)
    ε, μ = T(permittivity), T(permeability)
    function symbol(λ, ds, q)
        e, m = p.electric_k, p.magnetic_k
        return ((0, e ./ μ, 0, 0, 0, 0), (.-e ./ ε, 0, 0, 0, 0, 0),
            (0, 0, 0, .-m ./ ε, 0, 0), (0, 0, m ./ μ, 0, 0, 0), ntuple(_ -> 0, 6), ntuple(_ -> 0, 6))
    end
    nonlinear! = current! === nothing ? nothing : CoefficientTerm(CavityCurrent(current!))
    return SpectralProblem(p, 6; symbol, nonlinear!, params)
end

"`maxwell_energy(p, U; permittivity = 1, permeability = 1)`: `½∫(|D|²/ε + |B|²/μ)` of the six grid fields `U = (D..., B...)`."
maxwell_energy(p::Union{TorusPlan, CavityPlan}, U::NTuple{6,Any}; permittivity = 1, permeability = 1) =
    integrate(p, (abs2.(U[1]) .+ abs2.(U[2]) .+ abs2.(U[3])) ./ permittivity .+
                 (abs2.(U[4]) .+ abs2.(U[5]) .+ abs2.(U[6])) ./ permeability) / 2
