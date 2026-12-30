"""
Symbolic front end of ModesOnManifoldsCore: a ModelingToolkit `PDESystem` on a closed
domain becomes a `SpectralProblem`. See the README.
"""
module ModesOnManifolds

using ModesOnManifoldsCore
# The array interface is part of this package: every name the core exports is exported here too.
for name in names(ModesOnManifoldsCore)
    name === :ModesOnManifoldsCore || @eval export $name
end
using ModesOnManifoldsCore: linear_part, nonlinear_term!, addmul!, _step_count
using ModelingToolkitBase: ModelingToolkitBase, PDESystem
using Symbolics: Symbolics, Num, Differential, Equation, @register_symbolic
using PDEBase: PDEBase
using SymbolicUtils: SymbolicUtils, iscall, operation, arguments
using DomainSets: DomainSets
using LinearAlgebra: LinearAlgebra, ⋅
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, drop_expr
using SciMLBase: SciMLBase, solve, solve!, init, step!, remake, discretize, symbolic_discretize, ReturnCode

export FlatTorus, RoundSphere, CurvedSurface
export Δ, ∇, ⋅
export SpectralDiscretization, discretize, symbolic_discretize
export SpectralETD1, SpectralETDRK4, SpectralETDRK4K, solve, solve!, init, step!, remake, ReturnCode

include("domains.jl")
include("operators.jl")
include("compile.jl")
include("kernels.jl")
include("discretization.jl")
include("assemble.jl")
include("interface.jl")
include("solve.jl")
include("solution.jl")

end
