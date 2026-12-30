# Vector calculus in coefficient space, and the flow and Maxwell problems on it.
#
# A vector field is a tuple of coefficient arrays. On the torus these are the Cartesian
# components, and every operator below is a multiplier, exact for the represented field.
# Fields with three components are allowed on 1D and 2D tori: derivatives along the
# missing directions are zero.
#
# Projections divide by the square of the derivative symbols and not by the Laplacian
# eigenvalues, which differ at the Nyquist index of even grids (an odd derivative
# vanishes there). So div(curl), curl(grad) and the divergence of a projected field are
# round-off for every mode, while curl(curl) = grad(div) - Δ holds below Nyquist only.

export analyze_vector, synthesize_vector
export spectral_gradient, spectral_divergence, spectral_curl, skew_gradient
export vector_laplacian, inverse_laplacian, leray_projection, helmholtz_decomposition
export CoefficientTerm, navier_stokes_problem, flow_pressure
export vorticity_problem, vorticity_velocity, maxwell_problem, maxwell_energy

"""
    analyze_vector(p, v::Tuple)

Coefficients of the vector field with grid components `v`: Cartesian components on the
torus.
"""
analyze_vector(p::TorusPlan, v::Tuple) = map(c -> analyze(p, c), v)

"`synthesize_vector(p, a::Tuple)`: grid components of the vector field with coefficients `a`."
synthesize_vector(p::TorusPlan, a::Tuple) = map(c -> synthesize(p, c), a)

_grids(p, n) = ntuple(_ -> fill!(similar(laplacian_eigenvalues(p), gridsize(p)), 0), n)
_coefficients(p, n) = (λ = laplacian_eigenvalues(p);
    ntuple(_ -> fill!(similar(λ, complex(eltype(λ))), 0), n))

# (∂x, ∂y, ∂z); `false` is a strong zero.
_derivatives(p::TorusPlan{d}) where {d} = ntuple(i -> i <= d ? derivative_symbols(p)[i] : false, Val(3))

_safe_inverse(n) = ifelse(iszero(n), zero(n), inv(n))

# Inverse of the square of the derivative symbols, zero where it is singular.
function _inverse_square(p::TorusPlan)
    n = zero(laplacian_eigenvalues(p))
    foreach(s -> n .-= abs2.(s), values(derivative_symbols(p)))
    return _safe_inverse.(n)
end

"`spectral_gradient(p, a)`: coefficients of the gradient of a scalar field."
spectral_gradient(p::TorusPlan, a) = map(s -> s .* a, values(derivative_symbols(p)))

"`spectral_divergence(p, v)`: coefficients of the divergence of the vector field with coefficients `v`."
spectral_divergence(p::TorusPlan, v::Tuple) = _divergence!(similar(v[1]), p, v)

function _divergence!(out, p::TorusPlan{d}, v) where {d}
    length(v) >= d || throw(DimensionMismatch("a vector field on a $d-dimensional torus needs $d components"))
    fill!(out, 0)
    foreach((s, c) -> out .+= s .* c, values(derivative_symbols(p)), v)
    return out
end

"""
    spectral_curl(p, v)

Coefficients of the curl: a scalar `∂x v_y - ∂y v_x` for two components, a vector for
three.
"""
function spectral_curl(p::TorusPlan, v::Tuple)
    _needs_curl(p, v)
    length(v) == 3 && return _curl!(map(similar, v), p, v)
    ∂x, ∂y, _ = _derivatives(p)
    return ∂x .* v[2] .- ∂y .* v[1]
end

_needs_curl(::TorusPlan{d}, v) where {d} = d <= 3 && length(v) in (2, 3) ||
    throw(ArgumentError("the curl needs 2 or 3 components on a torus of dimension at most 3, got $(length(v)) components in $d dimensions"))

function _curl!(out, p::TorusPlan, v)
    ∂x, ∂y, ∂z = _derivatives(p)
    out[1] .= ∂y .* v[3] .- ∂z .* v[2]
    out[2] .= ∂z .* v[1] .- ∂x .* v[3]
    out[3] .= ∂x .* v[2] .- ∂y .* v[1]
    return out
end

"""
    skew_gradient(p, ψ)

Coefficients of `n × ∇ψ` with `n` the normal of the plane (or of the sphere): the
divergence-free field with stream function `ψ`, whose curl is `Δψ`.
"""
function skew_gradient(p::TorusPlan{2}, ψ)
    ∂x, ∂y = derivative_symbols(p)
    return (-∂y .* ψ, ∂x .* ψ)
end

"`vector_laplacian(p, v)`: coefficients of `grad(div v) - curl(curl v)`."
vector_laplacian(p::TorusPlan, v::Tuple) = map(c -> laplacian(p, c), v)

"`inverse_laplacian(p, a)`: zero-mean solution of `Δu = a` in coefficients; the mean of `a` is dropped."
inverse_laplacian(p::AbstractSpectralPlan, a) = _safe_inverse.(laplacian_eigenvalues(p)) .* a

"""
    leray_projection(p, v)

Divergence-free part of the vector field with coefficients `v`, its mean included.
"""
leray_projection(p::TorusPlan, v::Tuple) = _project!(map(copy, v), p, _inverse_square(p), similar(v[1]))

function _project!(v, p::TorusPlan, inverse, φ)
    φ .= inverse .* _divergence!(φ, p, v)
    foreach((s, c) -> c .-= s .* φ, values(derivative_symbols(p)), v)
    return v
end

"""
    helmholtz_decomposition(p, v) -> (; potential, solenoidal, harmonic, stream)

Coefficients of `v = ∇potential + solenoidal + harmonic`, where `solenoidal` is
divergence free and `harmonic` is the mean, in any dimension. On an even grid without
dealiasing `harmonic` also holds the pure Nyquist modes, whose derivatives are zero. `stream`
generates the solenoidal part: it is `skew_gradient(p, stream)` for two components and
`spectral_curl(p, stream)`, with a divergence-free vector potential, for three. For any
other number of components there is no curl and `stream` is `nothing`.
"""
function helmholtz_decomposition(p::TorusPlan, v::Tuple)
    inverse = _inverse_square(p)
    harmonic = map(c -> iszero.(inverse) .* c, v)
    solenoidal = map(-, _project!(map(copy, v), p, inverse, similar(v[1])), harmonic)
    stream = _stream(inverse, length(v) in (2, 3) ? spectral_curl(p, v) : nothing)
    return (; potential = inverse .* spectral_divergence(p, v), solenoidal, harmonic, stream)
end

_stream(inverse, ::Nothing) = nothing
_stream(inverse, curl) = inverse .* curl
_stream(inverse, curl::Tuple) = map(c -> -inverse .* c, curl)

"""
    CoefficientTerm(f!)

Wrapper for the `nonlinear!` of a [`SpectralProblem`](@ref) that works on coefficients:
`f!(dA, A, ctx, params, t)` adds to the `nfields` coefficient arrays `dA` (zeroed on
entry) given those of the state, `A`. Terms that are projected or differentiated after
the pointwise products need no extra transforms this way. `ctx.plan` is the plan;
`ctx.U` and `ctx.dU` are `nfields` grid arrays each, free for use as scratch.
"""
struct CoefficientTerm{F}
    f!::F
end

function nonlinear_term!(out, s::ETDStepper{<:Any,<:SpectralProblem{NF,<:Any,<:Any,<:CoefficientTerm}}, v, t) where {NF}
    prob = s.problem
    fill!(out, 0)
    prob.nonlinear!.f!(fields(out, Val(NF)), fields(v, Val(NF)), (; prob.plan, s.U, s.dU), prob.params, t)
    return out
end

# `viscosity` is a number or the damping rate as a function of the eigenvalues.
_damping(ν::Number, λ) = ν .* λ
_damping(f, λ) = f(λ)

function _warn_aliasing(p::TorusPlan)
    p.domain.oversample >= 1.5 ||
        @warn "quadratic products alias on this plan; use TorusDomain(...; oversample = 3 // 2)"
end

struct RotationalForm{F,I,C,W,G}
    force!::F
    inverse::I
    curl::C
    work::W
    forcing::G
end

function (term::RotationalForm)(dA, A, (; plan, U, dU), params, t)
    foreach((u, a) -> synthesize!(u, plan, a), U, A)
    if term.force! !== nothing
        foreach(f -> fill!(f, 0), term.forcing)
        term.force!(term.forcing, U, (; plan, a = A), params, t)
    end
    _cross_curl!(dA, A, plan, U, dU, term)
    return _project!(dA, plan, term.inverse, term.curl[1])
end

_add_force!(w, ::Nothing) = w
_add_force!(w, f) = w .+= f

# dA = transform of u × ω + force.
function _cross_curl!(dA, A::NTuple{3}, p, u, ω, term)
    _curl!(term.curl, p, A)
    foreach((w, c) -> synthesize!(w, p, c), ω, term.curl)
    for (i, j, k) in ((1, 2, 3), (2, 3, 1), (3, 1, 2))
        term.work .= u[j] .* ω[k] .- u[k] .* ω[j]
        _add_force!(term.work, term.forcing[i])
        analyze!(dA[i], p, term.work)
    end
end

function _cross_curl!(dA, A::NTuple{2}, p, u, (ω, _), term)
    ∂x, ∂y, _ = _derivatives(p)
    term.curl[1] .= ∂x .* A[2] .- ∂y .* A[1]
    synthesize!(ω, p, term.curl[1])
    for (i, j, sign) in ((1, 2, 1), (2, 1, -1))
        term.work .= sign .* u[j] .* ω
        _add_force!(term.work, term.forcing[i])
        analyze!(dA[i], p, term.work)
    end
end

"""
    navier_stokes_problem(p::TorusPlan; viscosity, components = d, force! = nothing, params = nothing)

Incompressible Navier–Stokes `∂t u = P(u × curl u + f) + νΔu` for the velocity
components, with `P` the [`leray_projection`](@ref). The viscous term is exact.
`viscosity` is a number or a function of the eigenvalue array giving the damping rate
(`λ -> -ν₄ .* λ .^ 2` is hyperviscosity). On a 2D torus `components = 3` carries the
out-of-plane velocity too. `force!(f, U, ctx, params, t)` writes grid components of the
body force. The mean velocity is part of the state.

With `oversample = 3 // 2` the products are free of aliasing, and the nonlinear term then
conserves energy (and enstrophy in 2D) exactly. Initial fields should be divergence free;
see [`leray_projection`](@ref).
"""
function navier_stokes_problem(p::TorusPlan{d}; viscosity, components::Integer = d, force! = nothing, params = nothing) where {d}
    (d, components) in ((2, 2), (2, 3), (3, 3)) ||
        throw(ArgumentError("need a 2D torus with 2 or 3 components or a 3D torus with 3"))
    _warn_aliasing(p)
    forcing = force! === nothing ? ntuple(_ -> nothing, components) : _grids(p, components)
    term = RotationalForm(force!, _inverse_square(p), _coefficients(p, components == 3 ? 3 : 1), _grids(p, 1)[1], forcing)
    return SpectralProblem(p, components; symbol = (λ, ds, q) -> ntuple(_ -> _damping(viscosity, λ), components),
        nonlinear! = CoefficientTerm(term), params)
end

"""
    flow_pressure(p, v)

Zero-mean grid pressure (over density) of the divergence-free velocity with coefficients
`v`, without body force.
"""
function flow_pressure(p::TorusPlan, v::Tuple)
    _needs_curl(p, v)
    u = synthesize_vector(p, v)
    curl = spectral_curl(p, v)
    lamb = if curl isa Tuple
        ω = synthesize_vector(p, curl)
        (u[2] .* ω[3] .- u[3] .* ω[2], u[3] .* ω[1] .- u[1] .* ω[3], u[1] .* ω[2] .- u[2] .* ω[1])
    else
        ω = synthesize(p, curl)
        (u[2] .* ω, .-u[1] .* ω)
    end
    head = analyze(p, reduce((a, b) -> a .+ b, map(c -> abs2.(c) ./ 2, u)))
    a = _inverse_square(p) .* spectral_divergence(p, analyze_vector(p, lamb)) .- head
    a .*= .!iszero.(laplacian_eigenvalues(p))
    return synthesize(p, a)
end

"""
    vorticity_velocity(p, ω)

Coefficients of the mean-free velocity `n × ∇Δ⁻¹ω` of the vorticity with coefficients `ω`.
"""
vorticity_velocity(p::AbstractSpectralPlan, ω) = skew_gradient(p, inverse_laplacian(p, ω))

struct VorticityFlux{F,I,C,G}
    force!::F
    inverse::I
    work::C
    velocity::G
end

function (term::VorticityFlux)(dA, A, (; plan, U, dU), params, t)
    ω = synthesize!(U[1], plan, A[1])
    ∂x, ∂y = derivative_symbols(plan)
    for (sign, stream, normal, u) in ((-1, ∂y, ∂x, term.velocity[1]), (1, ∂x, ∂y, term.velocity[2]))
        term.work .= sign .* stream .* term.inverse .* A[1]
        synthesize!(u, plan, term.work)
    end
    for (∂, u) in ((∂x, term.velocity[1]), (∂y, term.velocity[2]))
        u .*= ω
        dA[1] .-= ∂ .* analyze!(term.work, plan, u)
    end
    if term.force! !== nothing
        fill!(dU[1], 0)
        term.force!(dU, U, (; plan, a = A), params, t)
        dA[1] .+= analyze!(term.work, plan, dU[1])
    end
    return dA
end

"""
    vorticity_problem(p::TorusPlan{2}; viscosity, beta = 0, mean_flow = (0, 0), force! = nothing, params = nothing)

Two-dimensional flow for the scalar vorticity, `∂t ω + (V + u)·∇ω + β u_y = νΔω + f` with
`u = vorticity_velocity(ω)`. Viscosity (as in [`navier_stokes_problem`](@ref)), the
constant mean flow `V` and the β term are exact. `force!(f, U, ctx, params, t)` writes the
vorticity source into the grid array `f[1]`.
"""
function vorticity_problem(p::TorusPlan{2}; viscosity, beta = 0, mean_flow = (0, 0), force! = nothing, params = nothing)
    _warn_aliasing(p)
    symbol(λ, ds, q) = (_damping(viscosity, λ) .- mean_flow[1] .* ds.∂x .- mean_flow[2] .* ds.∂y .-
                        beta .* ds.∂x .* _safe_inverse.(λ),)
    term = VorticityFlux(force!, _safe_inverse.(laplacian_eigenvalues(p)), _coefficients(p, 1)[1], _grids(p, 2))
    return SpectralProblem(p, 1; symbol, nonlinear! = CoefficientTerm(term), params)
end

vorticity_problem(::TorusPlan{d}; kw...) where {d} =
    throw(ArgumentError("the scalar vorticity form needs a 2D torus, got $d dimensions; see navier_stokes_problem"))

struct MaxwellSources{F,E,W,G}
    current!::F
    contrast::E      # 1/ε(x) - 1/ε₀, or nothing
    work::W
    current::G
end

function (term::MaxwellSources)(dA, A, (; plan, U), params, t)
    dD, dB = dA[1:3], dA[4:6]
    if term.contrast !== nothing
        for i in 1:3
            synthesize!(U[i], plan, A[i])
            U[i] .*= term.contrast
            analyze!(term.work[i], plan, U[i])
        end
        _curl!(dB, plan, term.work)
        foreach(b -> b .*= -1, dB)
    end
    if term.current! !== nothing
        foreach(j -> fill!(j, 0), term.current)
        term.current!(term.current, (; plan, a = A), params, t)
        for i in 1:3
            dD[i] .-= analyze!(term.work[i], plan, term.current[i])
        end
    end
    return dA
end

"""
    maxwell_problem(p::TorusPlan; permittivity = 1, permeability = 1, current! = nothing, params = nothing)

Maxwell's equations for the six fields `(D_x, D_y, D_z, B_x, B_y, B_z)`,

    ∂t D = curl(B/μ) - J,    ∂t B = -curl(D/ε),    E = D/ε,

on a torus of dimension at most 3. The constant-coefficient curls are the exact linear
part, so without sources any time step is exact, except at the Nyquist index of even grids,
whose modes do not move. `current!(J, ctx, params, t)` writes the
grid components of the current density.

`permittivity` may be a grid array. Then `1/ε = 1/ε₀ + (1/ε - 1/ε₀)` with `1/ε₀` the middle
of the range of `1/ε`, and the second part is explicit. ETDRK4 amplifies it slightly at any
step: energy grows at a rate that falls like `h^4` to `h^5` and is negligible for
`h k_max c₀ max|ε₀/ε - 1| <= 1/4` and `h k_max c₀ <= 1`. `div B` stays zero and `div D` obeys `∂t div D = -div J` to
round-off in all cases, because only curls and `J` enter.
"""
function maxwell_problem(p::TorusPlan{d}; permittivity = 1, permeability::Real = 1, current! = nothing, params = nothing) where {d}
    d <= 3 || throw(ArgumentError("maxwell_problem needs a torus of dimension at most 3"))
    T = eltype(laplacian_eigenvalues(p))
    variable = permittivity isa AbstractArray
    low, high = T.(extrema(permittivity))
    low > 0 && permeability > 0 || throw(ArgumentError("permittivity and permeability must be positive"))
    reference = (1 / low + 1 / high) / 2
    contrast = variable ? 1 ./ permittivity .- reference : nothing
    function symbol(λ, ds, q)
        ∂x, ∂y, ∂z = _derivatives(p)
        curl = ((0, .-∂z, ∂y), (∂z, 0, .-∂x), (.-∂y, ∂x, 0))
        o = (0, 0, 0)
        return (ntuple(i -> (o..., map(c -> c ./ T(permeability), curl[i])...), 3)...,
            ntuple(i -> (map(c -> c .* -reference, curl[i])..., o...), 3)...)
    end
    nonlinear! = variable || current! !== nothing ?
        CoefficientTerm(MaxwellSources(current!, contrast, _coefficients(p, 3), current! === nothing ? nothing : _grids(p, 3))) :
        nothing
    return SpectralProblem(p, 6; symbol, nonlinear!, params)
end

"`maxwell_energy(p, U; permittivity = 1, permeability = 1)`: `½∫(|D|²/ε + |B|²/μ)` of the six grid fields `U = (D..., B...)`."
maxwell_energy(p::TorusPlan, U::NTuple{6,Any}; permittivity = 1, permeability = 1) =
    integrate(p, (abs2.(U[1]) .+ abs2.(U[2]) .+ abs2.(U[3])) ./ permittivity .+
                 (abs2.(U[4]) .+ abs2.(U[5]) .+ abs2.(U[6])) ./ permeability) / 2

include("vector_sphere.jl")
include("vector_surface.jl")
include("vector_ball.jl")
