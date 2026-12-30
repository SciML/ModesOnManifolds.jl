# The mesh family is used without a mesh: of PDEBase's families it is the only one
# that parses a system on these domains. The box family rejects them up front, and
# the plain equation-system `parse_bcs` needs an interval for every coordinate.

"""
    SpectralDiscretization(domain, t = nothing; L | n, oversample = :auto,
                           arraytype = Array, precision = Float64, plan_kwargs = (;))

A PDEBase discretization of a closed domain. `t` is the time variable, `nothing`
for a steady problem. Harmonics up to degree `L` on the sphere (and surfaces over it), `n` grid points
per direction on a torus (an integer or a tuple). `oversample = :auto` picks
`(p + 1)/2` from the polynomial degree `p` of the pointwise part.
"""
struct SpectralDiscretization{D<:ClosedDomain,AT,K} <: PDEBase.AbstractMeshDiscretization
    domain::D
    time::Any
    L::Union{Nothing,Int}
    n::Any
    oversample::Union{Symbol,Real}
    arraytype::Type{AT}
    precision::DataType
    plan_kwargs::K
end

function SpectralDiscretization(domain::ClosedDomain, time = nothing; L = nothing, n = nothing, oversample = :auto,
        arraytype = Array, precision = Float64, plan_kwargs = (;))
    oversample === :auto || oversample isa Real || fail("oversample must be a number or :auto")
    model = model_of(domain)
    if model isa RoundSphere
        L === nothing && fail("give the harmonic degree, e.g. SpectralDiscretization(Ω; L = 63)")
    else
        n === nothing && fail("give the grid size, e.g. SpectralDiscretization(Ω; n = 64)")
    end
    return SpectralDiscretization(domain, time, L, n, oversample, arraytype, precision, plan_kwargs)
end

