# MethodOfLines Fourier pseudospectral collocation.
#   julia -t 4 --project=bench/wpd/mol bench/wpd/mol/mol_fourier.jl [burgers|allencahn|advection]...
include("common_mol.jl")
using FFTW: FFTW

const SIZES = Dict("burgers" => [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128],
    "allencahn" => [4, 8, 12, 16, 24, 32, 48],
    "advection" => [8, 16, 32, 64, 128, 256, 512],
    "rd3" => [4, 8, 12],
    "front" => [32, 64, 128, 256, 512],
    "varadv" => [32, 64, 128, 256, 512])

for name in (isempty(ARGS) ? ["burgers", "allencahn", "advection"] : ARGS)
    p = PROBS[name]
    empty!(RECORDS)
    empty!(SKIPPED)
    disc(n) = PseudospectralDiscretization([v => FourierCollocation(n) for v in space(p)], t)
    space_sweep("mol-fourier", p, SIZES[name], n -> ode_setup(p, disc(n), n; sparse_jacobian = false))
    save("$(p.name)_mol_fourier", versions())
    space_sweep("mol-fourier-default", p, SIZES[name], n -> dae_setup(p, disc(n), n))
    save("$(p.name)_mol_fourier", versions())
end
