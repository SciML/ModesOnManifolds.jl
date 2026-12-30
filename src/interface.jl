# Shared contract. Every geometry implements these on a plan object.
#
# Real fields only. Grid values are real arrays; coefficients are a complex
# half-spectrum (rfft layout on the torus, orders m >= 0 on the sphere), so a
# real field has exactly one coefficient array and no redundant entries to keep
# conjugate-symmetric.
#
# All plan fields are arrays of the plan's backend (`Array`, `CuArray`,
# `JLArray`). Transforms must use only broadcasting, `mul!`, reductions and
# AbstractFFTs plans, never scalar indexing, so that one code path runs on CPU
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
function analyze! end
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
function gridsize end
function coeffsize end

integrate(p::AbstractSpectralPlan, u) = sum(quadrature_weights(p) .* u)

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
