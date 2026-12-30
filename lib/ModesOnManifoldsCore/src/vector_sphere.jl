# Tangent vector fields on the unit sphere, by vector spherical harmonics.
#
# The coefficients of a tangent field are the pair (Φ, Ψ) of scalar coefficient arrays of
#
#     v = ∇Φ + r × ∇Ψ,    div v = ΔΦ,    curl v = r · (∇ × v) = ΔΨ,
#
# the velocity potential (spheroidal part) and the stream function (toroidal part). Their
# l = 0 entries do not affect v. In the frame (e_θ, e_φ)
#
#     sin θ v_θ = sin θ ∂θΦ - ∂φΨ,    sin θ v_φ = ∂φΦ + sin θ ∂θΨ,
#
# and both right-hand sides are scalar expansions of degree L + 1. So a vector transform
# costs two scalar ones on the existing Legendre table, and the only division by sin θ is
# at Gauss nodes, none of which is a pole. Analysis is the adjoint, with the same sums.

export shallow_water_problem, shallow_water_invariants

"""
    analyze_vector(p::SpherePlan, (vθ, vφ)) -> (Φ, Ψ)

Coefficients of the velocity potential and stream function of a tangent field, `v = ∇Φ +
r × ∇Ψ`, from its components along `(e_θ, e_φ)`.
"""
function analyze_vector(p::SpherePlan, v::NTuple{2,Any})
    div, curl = _coefficients(p, 2)
    _flux_transform!(div, curl, p, map(copy, v)...)
    return (inverse_laplacian(p, div), inverse_laplacian(p, curl))
end

synthesize_vector(p::SpherePlan, a::NTuple{2,Any}) = _tangent_field!(_grids(p, 2)..., p, a...)

# b = coefficients of sin θ ∂θ of the field with coefficients a.
function _sinθ_derivative!(b, p::SpherePlan, a)
    L = p.domain.L
    fill!(b, 0)
    view(b, 2:(L + 2), :) .= p.dθlower .* a
    view(b, 1:L, :) .-= p.dθupper .* view(a, 2:(L + 1), :)
    return b
end

function _tangent_field!(vθ, vφ, p::SpherePlan, Φ, Ψ)
    b = p.extended
    low = view(b, 1:(p.domain.L + 1), :)
    _sinθ_derivative!(b, p, Φ)
    low .-= p.dφ .* Ψ
    _synthesize!(vθ, p, b)
    vθ ./= p.sinθ
    _sinθ_derivative!(b, p, Ψ)
    low .+= p.dφ .* Φ
    _synthesize!(vφ, p, b)
    vφ ./= p.sinθ
    return vθ, vφ
end

# Coefficients of the divergence and (unless `nothing`) the curl. Overwrites vθ and vφ.
function _flux_transform!(div, curl, p::SpherePlan, vθ, vφ)
    L = p.domain.L
    A, B = p.extended, p.extended2
    vθ ./= p.sinθ
    vφ ./= p.sinθ
    _analyze!(A, p, vθ)
    _analyze!(B, p, vφ)
    _θ_divergence!(div, p, A)
    div .+= p.dφ .* view(B, 1:(L + 1), :)
    if curl !== nothing
        _θ_divergence!(curl, p, B)
        curl .-= p.dφ .* view(A, 1:(L + 1), :)
    end
    return div, curl
end

function _θ_divergence!(out, p, A)
    L = p.domain.L
    out .= .-p.divupper .* view(A, 2:(L + 2), :)
    view(out, 2:(L + 1), :) .+= p.divlower .* view(A, 1:L, :)
    return out
end

spectral_gradient(::SpherePlan, a) = (a, zero(a))
skew_gradient(::SpherePlan, ψ) = (zero(ψ), ψ)
spectral_divergence(p::SpherePlan, v::NTuple{2,Any}) = laplacian(p, v[1])
spectral_curl(p::SpherePlan, v::NTuple{2,Any}) = laplacian(p, v[2])
leray_projection(::SpherePlan, v::NTuple{2,Any}) = (zero(v[1]), copy(v[2]))
helmholtz_decomposition(p::SpherePlan, v::NTuple{2,Any}) =
    (; potential = v[1], solenoidal = leray_projection(p, v), harmonic = map(zero, v), stream = v[2])

"""
    vector_laplacian(p::SpherePlan, v; curvature = 0)

Coefficients of the Hodge Laplacian `grad(div v) - curl(curl v)` plus `curvature * v`. On
the unit sphere `curvature = 1` gives the rough Laplacian `∇·∇v`, and `curvature = 2` the
viscous term `2 div(sym ∇v)` of divergence-free flow, which leaves rigid rotations alone.
"""
vector_laplacian(p::SpherePlan, v::NTuple{2,Any}; curvature = 0) = map(a -> (laplacian_eigenvalues(p) .+ curvature) .* a, v)

# The viscous term above for vorticity and divergence; `min` protects the l = 0 entry.
_sphere_damping(ν::Number, λ) = ν .* min.(λ .+ 2, 0)
_sphere_damping(f, λ) = f(λ)

function _warn_aliasing(p::SpherePlan)
    (; L, nlat, nlon) = p.domain
    2nlat - 1 >= 3L && nlon > 3L ||
        @warn "quadratic products alias on this plan; use SphereDomain(L; oversample = 3 // 2)"
end

struct SphereVorticityFlux{F,I,C,G}
    force!::F
    inverse::I
    coefficients::C
    velocity::G
end

function (term::SphereVorticityFlux)(dA, A, (; plan, U, dU), params, t)
    ω = synthesize!(U[1], plan, A[1])
    ψ, zero_potential = term.coefficients
    ψ .= term.inverse .* A[1]
    vθ, vφ = _tangent_field!(term.velocity..., plan, zero_potential, ψ)
    vθ .*= ω
    vφ .*= ω
    _flux_transform!(ψ, nothing, plan, vθ, vφ)
    dA[1] .-= ψ
    if term.force! !== nothing
        fill!(dU[1], 0)
        term.force!(dU, U, (; plan, a = A), params, t)
        dA[1] .+= analyze!(ψ, plan, dU[1])
    end
    return dA
end

"""
    vorticity_problem(p::SpherePlan; viscosity, rotation = 0, force! = nothing, params = nothing)

Barotropic vorticity equation on the unit sphere rotating at the rate `Ω = rotation` about
`z`, for the relative vorticity `ω`: `∂t ω + div((ω + 2Ω cos θ) u) = D ω + f` with `u =
vorticity_velocity(ω)`. The rotation term is `-2Ω ∂φ Δ⁻¹ω`, which is diagonal, so Rossby
waves are exact, as is the damping `D`: a number `ν` gives viscosity with the eigenvalues
`ν(2 - l(l+1))`, which conserves angular momentum, and a function of the eigenvalue array
gives any other rate, such as `λ -> -ν₄ .* λ .^ 2`.
"""
function vorticity_problem(p::SpherePlan; viscosity, rotation = 0, force! = nothing, params = nothing)
    _warn_aliasing(p)
    symbol(λ, ds, q) = (_sphere_damping(viscosity, λ) .- 2rotation .* ds.∂φ .* _safe_inverse.(λ),)
    term = SphereVorticityFlux(force!, _safe_inverse.(laplacian_eigenvalues(p)), _coefficients(p, 2), _grids(p, 2))
    return SpectralProblem(p, 1; symbol, nonlinear! = CoefficientTerm(term), params)
end

struct ShallowWaterFlux{I,F,C,G}
    inverse::I
    coriolis::F
    coefficients::C
    work::G
end

function (term::ShallowWaterFlux)(dA, A, (; plan, U, dU), params, t)
    φ, absolute, kinetic = U
    vθ, vφ, fluxθ = dU
    fluxφ, (Φ, Ψ), λ = term.work, term.coefficients, laplacian_eigenvalues(plan)
    synthesize!(φ, plan, A[1])
    synthesize!(absolute, plan, A[2])
    absolute .+= term.coriolis
    Ψ .= term.inverse .* A[2]
    Φ .= term.inverse .* A[3]
    _tangent_field!(vθ, vφ, plan, Φ, Ψ)

    kinetic .= (vθ .^ 2 .+ vφ .^ 2) ./ 2
    dA[3] .= .-λ .* analyze!(Φ, plan, kinetic)
    fluxθ .= absolute .* vθ
    fluxφ .= absolute .* vφ
    _flux_transform!(Φ, Ψ, plan, fluxθ, fluxφ)
    dA[2] .= .-Φ
    dA[3] .+= Ψ
    vθ .*= φ
    vφ .*= φ
    _flux_transform!(Φ, nothing, plan, vθ, vφ)
    dA[1] .= .-Φ
    return dA
end

"""
    shallow_water_problem(p::SpherePlan; mean_geopotential, coriolis, viscosity = nothing)

Rotating shallow-water equations on the unit sphere for the fields `(φ, ω, δ)`: departure
of the geopotential `g h` from its mean `Φ₀ = mean_geopotential`, relative vorticity and
divergence,

    ∂t φ = -Φ₀ δ - div(φ u),
    ∂t ω = -div((ω + f) u),
    ∂t δ = -Δφ + curl((ω + f) u) - Δ(|u|²/2).

The terms with `Φ₀ δ` and `Δφ` are the exact linear part, a 3 x 3 block per degree, so
gravity waves do not limit the time step. `coriolis` is `f`: a grid array, or a number
`2Ω` for `2Ω cos θ`. It is explicit, at the rate `|f|`. `viscosity` acts on `ω` and `δ` as
in [`vorticity_problem`](@ref); `nothing` is inviscid.

For a sphere of radius `a` divide velocities by `a` and geopotentials by `a²`.
Choose the time unit so that `mean_geopotential` is of order 1 (for the Earth, days): in
seconds the block has entries from 1e-10 to 1e4 and its exponential loses five digits.
"""
function shallow_water_problem(p::SpherePlan; mean_geopotential::Real, coriolis, viscosity = nothing, params = nothing)
    mean_geopotential > 0 || throw(ArgumentError("the mean geopotential must be positive"))
    _warn_aliasing(p)
    f = coriolis isa Number ? coriolis .* cos.(nodes(p)[1]) : coriolis
    function symbol(λ, ds, q)
        damping = viscosity === nothing ? 0 : _sphere_damping(viscosity, λ)
        return ((0, 0, -mean_geopotential), (0, damping, 0), (.-λ, 0, damping))
    end
    term = ShallowWaterFlux(_safe_inverse.(laplacian_eigenvalues(p)), f, _coefficients(p, 2), _grids(p, 1)[1])
    return SpectralProblem(p, 3; symbol, nonlinear! = CoefficientTerm(term), params)
end

"""
    shallow_water_invariants(p, U; mean_geopotential, coriolis)

`(; mass, energy, potential_enstrophy)` of the grid fields `U = (φ, ω, δ)`: the integrals
of `Φ`, `Φ|u|²/2 + Φ²/2` and `(ω + f)²/2Φ`, with `Φ = Φ₀ + φ`.
"""
function shallow_water_invariants(p::SpherePlan, (φ, ω, δ); mean_geopotential, coriolis)
    f = coriolis isa Number ? coriolis .* cos.(nodes(p)[1]) : coriolis
    vθ, vφ = synthesize_vector(p, (inverse_laplacian(p, analyze(p, δ)), inverse_laplacian(p, analyze(p, ω))))
    Φ = mean_geopotential .+ φ
    return (; mass = integrate(p, Φ),
        energy = integrate(p, Φ .* (vθ .^ 2 .+ vφ .^ 2) ./ 2 .+ Φ .^ 2 ./ 2),
        potential_enstrophy = integrate(p, (ω .+ f) .^ 2 ./ 2Φ))
end
