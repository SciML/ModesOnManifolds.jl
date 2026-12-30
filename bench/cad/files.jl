# The CAD pipeline on STL files from elsewhere: which are accepted, and how far the lowest
# surface eigenvalues are from P1 finite elements on the facets themselves.
# Run: julia --project=bench -t 4 bench/cad/files.jl [--maxdegree=24] DIRECTORY_OR_FILE...
#
# Keep third-party files out of this repository. The numbers in docs/CAD_PIPELINE.md are for
#     /usr/share/opencascade/data/stl/*.stl            (package opencascade)
#     /opt/bambustudio-bin/resources/model/*.stl       (package bambustudio-bin)
#     ~/.julia/packages/Makie/*/assets/*.stl           (one installed version)

using SparseArrays
include("shapes.jl")

# Lowest eigenvalues above 0 of -Δ on the faceted surface, refined to edges below `h`.
function facet_eigenvalues(V, F, h, count; iterations = 40)
    X, G = refine_mesh(V, F, h)
    n = size(X, 2)
    I, J, K, M = Int[], Int[], Float64[], Float64[]
    for t in axes(G, 2)
        corners = MM._corners(X, G, t)
        area = max(MM._area(corners), 1e-14)
        opposite = [MM._sub(corners[mod1(k + 2, 3)], corners[mod1(k + 1, 3)]) for k in 1:3]
        for a in 1:3, b in 1:3
            push!(I, G[a, t])
            push!(J, G[b, t])
            push!(K, dot(opposite[a], opposite[b]) / 4area)
            push!(M, area / (a == b ? 6 : 12))
        end
    end
    stiffness, mass = sparse(I, J, K, n, n), sparse(I, J, M, n, n)
    factor = cholesky(Symmetric(stiffness + 0.1mass))
    X = X .- sum(X; dims = 2) ./ n
    Y = [ones(n) X' (X .^ 2)' X[1, :] .* X[2, :] X[2, :] .* X[3, :] X[1, :] .* X[3, :] (X .^ 3)']
    values = zeros(0)
    for _ in 1:iterations
        Y = Matrix(qr(factor \ (mass * Y)).Q)
        values, Q = eigen(Symmetric(Y' * stiffness * Y), Symmetric(Y' * mass * Y))
        Y = Y * Q
    end
    return values[2:(count + 1)]
end

function run_files(paths; maxdegree)
    files = reduce(vcat, [isdir(p) ? filter(endswith(r"\.stl"i), readdir(p; join = true)) : [p] for p in paths])
    accepted = solids = 0
    for file in files
        print(rpad(basename(file), 34))
        V, F = try
            V, F = clean_mesh(read_mesh(file)...)
            mesh_genus(F) == 0 || throw(ArgumentError("$(mesh_genus(F)) through-hole(s)"))
            V ./ cbrt(3 * MM._volume(V, F) / 4π), F
        catch err
            err isa ArgumentError || rethrow()
            println("rejected: ", first(err.msg, 110))
            continue
        end
        time = @elapsed e = try
            mesh_embedding((V, F); maxdegree)
        catch err
            err isa ArgumentError || rethrow()
            println("no surface: ", err.msg)
            continue
        end
        accepted += 1
        coarse, reference = facet_eigenvalues(V, F, 0.1, 4), facet_eigenvalues(V, F, 0.05, 4)
        found = surface_eigenvalues(surface_from_mesh(e; L = maxdegree + 16).surface, 4)
        @printf("%-11s geometry %.1e, eigenvalues off by up to %.1e (reference changed by %.1e), %.0f s; ", e.report.method,
            e.report.geometry_error, maximum(abs, found ./ reference .- 1), maximum(abs, coarse ./ reference .- 1), time)
        try
            r = solid_from_mesh(e; L = 24).report
            solids += 1
            @printf("solid stretch %.0f\n", r.solid_stretch)
        catch err
            err isa ArgumentError || rethrow()
            println("solid refused")
        end
        flush(stdout)
    end
    println("$(length(files)) files, $accepted surfaces, $solids solids")
end

const OPTIONS = filter(startswith("--maxdegree="), ARGS)
run_files(filter(!startswith("--"), ARGS); maxdegree = isempty(OPTIONS) ? 24 : parse(Int, split(OPTIONS[1], "=")[2]))
