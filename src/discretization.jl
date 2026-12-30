# The mesh family is used without a mesh: of PDEBase's families it is the only one
# that parses a system on these domains. The box family rejects them up front, and
# the plain equation-system `parse_bcs` needs an interval for every coordinate.

"""
    SpectralDiscretization(domain, t = nothing; resolution..., oversample = :auto,
                           arraytype = Array, precision = Float64, plan_kwargs = (;))

A PDEBase discretization. `t` is the time variable, `nothing` for a steady problem. The
resolution is

- `n` on a torus: grid points per direction, an integer or a tuple;
- `L` on a sphere and surfaces over it: the harmonic degree;
- `L` and optionally `degree >= L`, the total polynomial degree, on `SolidBall`;
- `M` angular orders, degree `N >= M` in the section and `J` along the axis on `SolidCylinder`;
- degree `N` in the section and `K` toroidal wavenumbers on `SolidTorus`;
- `M` angular orders and degree `N` in `r` on `Annulus`.

`oversample = :auto` picks `(p + 1)/2` from the polynomial degree `p` of the pointwise part.
"""
struct SpectralDiscretization{D<:SpatialDomain,AT,K} <: PDEBase.AbstractMeshDiscretization
    domain::D
    time::Any
    resolution::NamedTuple
    oversample::Union{Symbol,Real}
    arraytype::Type{AT}
    precision::DataType
    plan_kwargs::K
end

function SpectralDiscretization(domain::SpatialDomain, time = nothing; oversample = :auto,
        arraytype = Array, precision = Float64, plan_kwargs = (;), resolution...)
    oversample === :auto || oversample isa Real || fail("oversample must be a number or :auto")
    required, optional = resolution_names(domain)
    given = keys(resolution)
    if !(issubset(required, given) && issubset(given, (required..., optional...)))
        meaning = :L in required ? "the harmonic degree `L`" : :n in required ? "the grid size `n`" : "the resolution"
        fail("give $meaning, e.g. SpectralDiscretization(Ω, t; $(join(("$k = 16" for k in required), ", "))), got `$(join(given, ", "))`")
    end
    return SpectralDiscretization(domain, time, NamedTuple(resolution), oversample, arraytype, precision, plan_kwargs)
end
