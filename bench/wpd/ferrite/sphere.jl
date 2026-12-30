# Ferrite P1 and isoparametric P2 triangles on the icosphere (bench/ferrite/fem.jl),
# IMEX SBDF4 started from exact history.
#   julia -t 4 --project=bench/wpd/ferrite bench/wpd/ferrite/sphere.jl
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "..", "sphere_problem.jl"))
include(joinpath(@__DIR__, "..", "..", "meshes.jl"))
include(joinpath(@__DIR__, "..", "..", "ferrite", "fem.jl"))

function fem_run(fem, nsteps)
    return function ()
        (; M, K, coords) = fem
        h = SPHERE.T / nsteps
        exact = sphere_exact.(coords)
        F = cholesky(Symmetric((25 / 12h) * M + SPHERE.ν * K))
        nonlinear!(N, w, u) = (@. w = u - u^3; mul!(N, M, w))
        history = [ac_mms.(coords, -k * h) for k in 0:3]   # exact starting values
        run = () -> begin
            U = copy.(history)
            w = similar(exact)
            N = [nonlinear!(similar(exact), w, U[k]) for k in 1:4]
            for step in 1:nsteps
                @. w = (4 * U[1] - 3 * U[2] + 4 / 3 * U[3] - U[4] / 4) / h
                w .+= ac_source.(coords, step * h)
                b = M * w
                @. b += 4 * N[1] - 6 * N[2] + 4 * N[3] - N[4]
                new, oldest = F \ b, N[4]
                U = [new, U[1], U[2], U[3]]
                all(isfinite, new) || return fill(Inf, length(new))
                N = [nonlinear!(oldest, w, new), N[1], N[2], N[3]]
            end
            U[1]
        end
        return run, exact
    end
end

versions = (; Ferrite = string(pkgversion(Ferrite)))
for order in (1, 2), nsub in 2:(order == 1 ? 8 : 7)
    mesh = icosphere(nsub)
    fem = assemble_surface(mesh; order)
    base = (; method = "ferrite-P$order", problem = SPHERE.name, n = nsub, unknowns = ndofs_fem(fem),
        solver = "IMEX SBDF4", assembly_s = fem.assembly_time)
    sweep_time(s -> fem_run(fem, s), [2^k for k in 2:13]; key = :nsteps, base)
    save("$(SPHERE.name)_ferrite", versions)
end
