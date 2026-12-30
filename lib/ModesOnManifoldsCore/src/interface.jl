# Shared contract. Every geometry implements these on a plan object.
#
# Real fields only. Grid values are real arrays; coefficients are a complex
# half-spectrum (rfft layout on the torus, orders m >= 0 on the sphere), so a
# real field has exactly one coefficient array and no redundant entries to keep
# conjugate-symmetric.
#
# All plan fields are arrays of the plan's backend (`Array`, `CuArray`,
# `JLArray`). Transforms must use only broadcasting, `mul!`, reductions and
# FFT plans, never scalar indexing, so that one code path runs on CPU
# and GPU.

export AbstractSpectralDomain, AbstractSpectralPlan
export plan, analyze, synthesize, analyze!, synthesize!
export laplacian_eigenvalues, nodes, quadrature_weights, gridsize, coeffsize, integrate

abstract type AbstractSpectralDomain end
abstract type AbstractSpectralPlan end

"""
    plan(domain, ArrayType = Array, T = Float64) -> AbstractSpectralPlan

Precompute transform tables for `domain` on the given array backend.
"""
function plan end

"`analyze(p, u)`: real grid values (size `gridsize(p)`) to complex coefficients (size `coeffsize(p)`)."
function analyze end
"`synthesize(p, a)`: complex coefficients to real grid values."
function synthesize end
"`analyze!(a, p, u)`: `analyze` into the existing coefficient array `a`, which is returned."
function analyze! end
"`synthesize!(u, p, a)`: `synthesize` into the existing grid array `u`, which is returned."
function synthesize! end

"""
    laplacian_eigenvalues(p)

Real array of size `coeffsize(p)` holding the eigenvalue `λ <= 0` of the model
Laplace–Beltrami operator for each coefficient, on the plan's backend. Padding
entries that correspond to no basis function hold `0`.
"""
function laplacian_eigenvalues end

"`nodes(p)`: tuple of coordinate arrays of the grid, each broadcastable to `gridsize(p)`."
function nodes end
"`quadrature_weights(p)`: array broadcastable to `gridsize(p)`; `sum(w .* u)` integrates `u` over the domain."
function quadrature_weights end
"`gridsize(p)`: size of the grid arrays of the plan, as a tuple."
function gridsize end
"`coeffsize(p)`: size of the coefficient arrays of the plan, as a tuple."
function coeffsize end

"`integrate(p, u)`: integral of the grid field `u` over the domain."
integrate(p::AbstractSpectralPlan, u) = sum(quadrature_weights(p) .* u)

analyze(p::AbstractSpectralPlan, u) = analyze!(similar(u, Complex{eltype(laplacian_eigenvalues(p))}, coeffsize(p)), p, u)
synthesize(p::AbstractSpectralPlan, a) = synthesize!(similar(a, eltype(laplacian_eigenvalues(p)), gridsize(p)), p, a)

function _check_sizes(p, u, a)
    size(u) == gridsize(p) || throw(DimensionMismatch("grid values must have size $(gridsize(p))"))
    size(a) == coeffsize(p) || throw(DimensionMismatch("coefficients must have size $(coeffsize(p))"))
end

# A host table on the backend. Entries that would lead to denormals in the kernels are set to zero.
_table(::Type{ArrayType}, ::Type{T}, x) where {ArrayType, T} = ArrayType(T.(ifelse.(abs.(x) .< sqrt(floatmin(T)), 0.0, x)))

# Solves (λ - shift) x = a in place, with x = 0 where λ = shift.
function _divide_shifted!(a, λ, shift)
    s = eltype(λ)(shift)
    return a .= ifelse.(λ .== s, zero(eltype(a)), a ./ (λ .- s))
end

function _warn_mean(what, mean, data...)
    abs(mean) > sqrt(eps(typeof(mean))) * maximum(x -> maximum(abs, x), data) &&
        @warn "$what has a non-zero mean, which is ignored" mean
    return nothing
end

# Differential primitives. These are what a symbolic frontend lowers a PDE to:
# every term is either a constant-coefficient invariant operator (handled
# exactly through `laplacian_eigenvalues` and `derivative_symbols`) or a
# pointwise expression in grid values of fields and of these primitives.

export laplacian, gradient, divergence, derivative_symbols

"`laplacian(p, a)`: coefficients of the model Laplacian of the field with coefficients `a`."
laplacian(p::AbstractSpectralPlan, a) = laplacian_eigenvalues(p) .* a

"""
    gradient(p, a) -> NTuple{d} of real grid arrays

Components of the model-metric gradient in the orthonormal coordinate frame
(Cartesian on the torus, `(e_θ, e_φ)` on the sphere).
"""
function gradient end

"`divergence(p, v::NTuple{d})`: coefficients of the model-metric divergence of a tangent field given by grid components in the same frame as `gradient`."
function divergence end

"""
    derivative_symbols(p) -> NamedTuple of coefficient-shaped arrays

Fourier multipliers of the first-order operators that are diagonal in this
basis (`∂x, ∂y, ∂z` on the torus; `∂φ` only on the sphere). Used to put
constant-coefficient advection and wave terms into the exact linear part.

On a torus with `d > 3` (names `∂x, ∂y, ∂z, ∂x4, ...`) the arrays are only
broadcastable to `coeffsize(p)`: size 1 along directions they do not depend on.
"""
function derivative_symbols end
