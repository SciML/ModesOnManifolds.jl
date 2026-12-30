# Incompressible flow on a closed surface without holes, in vorticity form.
#
# The unknown is the coefficient array of w = ρω, the vorticity per unit area of the model
# sphere. Everything but viscosity is free of the metric or one elliptic solve away from it:
#
#     div_0(ρ G^-1 ∇_0 ψ) = w,          u = (1/ρ) DF (r × ∇_0 ψ),
#     ∂t w + div_0((w/ρ + f) r × ∇_0 ψ) = ν [ρΔ_g(w/ρ) + 2 div_0(K ρ G^-1 ∇_0 ψ)].
#
# On a conformal surface ρ G^-1 = 1, and ψ = Δ_0^-1 w needs no iteration. The product of ω
# and the flux r × ∇_0 ψ is paired with ∇_0 of the basis by the sums that define the
# transform, so the nonlinear term does no work on ψ whatever the metric or the grid: energy
# is conserved to round-off in space. Enstrophy ∫ω² is conserved to spectral accuracy.
#
# 2 div_0(K ...) is the part of the viscous force that comes from the Gauss curvature K.
# Without it rigid motions of the surface would decay.

export surface_vorticity_problem, surface_vorticity_density, surface_flow, surface_flow_energy, gauss_curvature

const SphereSurface = ParametricSurface{<:SpherePlan}

"""
    gauss_curvature(S) -> grid array

Gauss curvature of the surface, as the area ratio of its normal map: `K ρ = n · (∂₁n × ∂₂n)`.
"""
function gauss_curvature(S::ParametricSurface)
    n = S.normal
    d = map(c -> gradient(S.plan, analyze(S.plan, c)), n)
    n1, n2 = map(first, d), map(last, d)
    return (n[1] .* (n1[2] .* n2[3] .- n1[3] .* n2[2]) .+ n[2] .* (n1[3] .* n2[1] .- n1[1] .* n2[3]) .+
            n[3] .* (n1[1] .* n2[2] .- n1[2] .* n2[1])) ./ S.area_factor
end

"""
    surface_vorticity_density(S, V) -> grid array

`ρ n · (∇ × V)`, the initial field for [`surface_vorticity_problem`](@ref), of the
tangential part of the vector field with Cartesian grid components `V`.
"""
function surface_vorticity_density(S::SphereSurface, V::NTuple{3,Any})
    p = S.plan
    div, curl = _coefficients(p, 2)
    # The circulation form (V·E1, V·E2) is pulled back; its model curl is the density.
    _flux_transform!(div, curl, p, _dot3(S.tangents[1], V), _dot3(S.tangents[2], V))
    return synthesize(p, curl)
end

# Overwrites ψ, whose old value starts the iteration on a surface that is not conformal.
function _surface_stream!(ψ, S, w, inverse; rtol, maxiter)
    if S.conformal
        ψ .= inverse .* w
        return 0
    end
    p = S.plan
    λ = laplacian_eigenvalues(p)
    resolved = _resolved(p)
    restricted(x) = ifelse.(resolved, _stiffness(S, x), zero(eltype(x)))
    return _pcg!(ψ, restricted, ifelse.(resolved, .-w, zero(eltype(w))), .-_flux_scale(S) .* λ, _mode_weights(p); rtol, maxiter)
end

_stream_tolerance(S) = sqrt(eps(typeof(S.defect)))^(3 // 2)

"""
    surface_flow(S, w; rtol, maxiter = 500) -> (; velocity, vorticity, stream)

Velocity (three Cartesian grid components), vorticity `ω = w/ρ` and stream function of the
flow with vorticity density `w`, a grid array as in [`surface_vorticity_problem`](@ref).
"""
function surface_flow(S::SphereSurface, w; rtol = _stream_tolerance(S), maxiter = 500)
    p = S.plan
    ψ = _coefficients(p, 1)[1]
    _surface_stream!(ψ, S, analyze(p, w), _safe_inverse.(laplacian_eigenvalues(p)); rtol, maxiter)
    v1, v2 = synthesize_vector(p, skew_gradient(p, ψ))
    velocity = map((e1, e2) -> (e1 .* v1 .+ e2 .* v2) ./ S.area_factor, S.tangents...)
    return (; velocity, vorticity = w ./ S.area_factor, stream = synthesize(p, ψ))
end

"`surface_flow_energy(S, w)`: kinetic energy `½∫|u|²` of the flow with vorticity density `w`."
surface_flow_energy(S::SphereSurface, w; kw...) = -surface_integrate(S, surface_flow(S, w; kw...).stream .* w ./ S.area_factor) / 2

struct SurfaceVorticityFlux{F,A,I,C,V,K,G,T}
    surface::A
    force!::F
    inverse::I
    stream::C            # kept between calls as the starting value of the iteration
    work::C
    coriolis::V
    curvature::K
    velocity::G
    viscosity::T
    reference::T         # c in the exact part ν c Δ_0 w
    rtol::T
    maxiter::Int
end

function (term::SurfaceVorticityFlux)(dA, A, (; plan, U, dU), params, t)
    S, ψ, work, ν = term.surface, term.stream, term.work, term.viscosity
    ω, w = U[1], A[1]
    synthesize!(ω, plan, w)
    ω ./= S.area_factor
    _surface_stream!(ψ, S, w, term.inverse; term.rtol, term.maxiter)
    if ν != 0
        analyze!(work, plan, ω)
        dA[1] .+= ν .* (_flux_divergence(S, work) .- term.reference .* laplacian(plan, w))
        work .= 0
        g1, g2 = _tangent_field!(term.velocity..., plan, ψ, work)
        g1, g2 = S.conformal ? (g1, g2) : _flux(S, g1, g2)
        _flux_transform!(work, nothing, plan, term.curvature .* g1, term.curvature .* g2)
        dA[1] .+= 2ν .* work
    end
    work .= 0
    v1, v2 = _tangent_field!(term.velocity..., plan, work, ψ)
    term.coriolis === nothing || (ω .+= term.coriolis)
    v1 .*= ω
    v2 .*= ω
    _flux_transform!(work, nothing, plan, v1, v2)
    dA[1] .-= work
    if term.force! !== nothing
        term.coriolis === nothing || (ω .-= term.coriolis)
        fill!(dU[1], 0)
        term.force!(dU, U, (; plan, a = A, surface = S), params, t)
        dU[1] .*= S.area_factor
        dA[1] .+= analyze!(work, plan, dU[1])
    end
    return dA
end

"""
    surface_vorticity_problem(S; viscosity, coriolis = nothing, filter = nothing, force! = nothing,
                              params = nothing, c = reference_coefficient(S), rtol, maxiter = 500)

Incompressible Navier–Stokes on the closed surface `S` (a [`ParametricSurface`](@ref) over a
sphere), for one field: the vorticity density `w = ρω` with `ρ = area_factor(S)`, which has
zero mean. See [`surface_vorticity_density`](@ref) and [`surface_flow`](@ref) for the way
from and to velocities.

The velocity follows from `w` directly if `S` is conformal and otherwise by conjugate
gradients to the relative residual `rtol`. Viscosity includes the curvature term, so flows
that move the surface rigidly along itself do not decay. Its part `ν c Δ_0 w` is exact and the
rest explicit, as in [`surface_problem`](@ref). `coriolis` is a grid array added to `ω` in the
advection term. `filter(λ)`, a function of the model eigenvalues with values `<= 0`, is added
to the exact linear part to damp under-resolved flows; it knows nothing of the geometry. `force!(f, U, ctx,
params, t)` writes the vorticity source into `f[1]` given `U[1] = ω`.

Products contain `1/ρ` and are not polynomials: plan with `oversample = 3 // 2` or more.
"""
function surface_vorticity_problem(S::SphereSurface; viscosity::Real, coriolis = nothing, filter = nothing,
        force! = nothing, params = nothing, c = reference_coefficient(S), rtol = _stream_tolerance(S), maxiter::Integer = 500)
    p = S.plan
    T = eltype(S.area_factor)
    viscosity >= 0 || throw(ArgumentError("viscosity must be non-negative"))
    _warn_aliasing(p)
    damping = filter === nothing ? (λ -> 0) : filter
    symbol(λ, ds, q) = (T(viscosity * c) .* λ .+ damping(λ),)
    curvature = viscosity == 0 ? nothing : gauss_curvature(S)
    stream, work = _coefficients(p, 2)
    term = SurfaceVorticityFlux(S, force!, _safe_inverse.(laplacian_eigenvalues(p)), stream, work, coriolis,
        curvature, _grids(p, 2), T(viscosity), T(c), T(rtol), Int(maxiter))
    return SpectralProblem(p, 1; symbol, nonlinear! = CoefficientTerm(term), params)
end
