# MethodOfLines finite differences: WENO for advection, 4th-order centred otherwise.
#   julia -t 4 --project=bench/wpd/mol bench/wpd/mol/mol_fd.jl [burgers|allencahn|advection]...
include("common_mol.jl")

const SIZES = Dict("burgers" => [8, 16, 32, 64, 128, 256, 512, 1024],
    "allencahn" => [8, 12, 16, 24, 32, 48, 64, 96],
    "advection" => [8, 16, 32, 64, 128, 256, 512, 1024],
    "rd3" => [8, 12],
    "front" => [32, 64, 128, 256, 512, 1024],
    "varadv" => [32, 64, 128, 256, 512, 1024])

for name in (isempty(ARGS) ? ["burgers", "allencahn", "advection"] : ARGS)
    p = PROBS[name]
    empty!(RECORDS)
    empty!(SKIPPED)
    schemes = Any[(p.dim > 1 ? "mol-fd4" : "mol-weno", WENOScheme())]
    p === ADVECTION && push!(schemes, ("mol-upwind1", UpwindScheme()))
    p === BURGERS_FRONT && push!(schemes, ("mol-upwind1", UpwindScheme()))
    p === VARADV && append!(schemes, [("mol-upwind1", UpwindScheme()), ("mol-upwind3", UpwindScheme(3))])
    for (label, scheme) in schemes
        disc(n) = MOLFiniteDifference([v => 2π / n for v in space(p)], t;
            advection_scheme = scheme, approx_order = 4)
        space_sweep(label, p, SIZES[name], n -> ode_setup(p, disc(n), n; sparse_jacobian = true))
        save("$(p.name)_mol_fd", versions())
        # these two need small steps whatever the solver: also try an explicit one
        if p === BURGERS_FRONT || p === VARADV
            space_sweep("$label-explicit", p, SIZES[name], n -> ode_setup(p, disc(n), n; sparse_jacobian = true, explicit = true))
            save("$(p.name)_mol_fd", versions())
        end
        space_sweep("$label-default", p, SIZES[name], n -> dae_setup(p, disc(n), n))
        save("$(p.name)_mol_fd", versions())
    end
end
