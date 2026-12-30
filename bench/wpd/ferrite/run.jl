# Ferrite P1 and P2 (Q1, Q2 on squares) on periodic boxes, in place of
# FiniteElementMethod.jl. Periodic dofs are condensed, nonlinear terms and
# sources are interpolated at the nodes, and time stepping is IMEX SBDF4 with one
# sparse Cholesky factorisation (Crank-Nicolson for pure advection).
#   julia -t 4 --project=bench/wpd/ferrite bench/wpd/ferrite/run.jl [burgers|allencahn|advection]...
include(joinpath(@__DIR__, "..", "common.jl"))
using Ferrite, SparseArrays

# A function of its own so that the element loop is type stable.
function assemble_box!(M, K, C, dh, cv, ξ, ::Val{d}, a) where {d}
    am, ak, ac = start_assemble(M), start_assemble(K), start_assemble(C)
    nb = getnbasefunctions(cv)
    Me, Ke, Ce = zeros(nb, nb), zeros(nb, nb), zeros(nb, nb)
    coords = Vector{NTuple{d, Float64}}(undef, ndofs(dh))
    for c in CellIterator(dh)
        reinit!(cv, c)
        fill!(Me, 0); fill!(Ke, 0); fill!(Ce, 0)
        for q in 1:getnquadpoints(cv), i in 1:nb, j in 1:nb
            w = getdetJdV(cv, q)
            speed = a(spatial_coordinate(cv, q, getcoordinates(c))[1])
            Me[i, j] += shape_value(cv, q, i) * shape_value(cv, q, j) * w
            Ke[i, j] += (shape_gradient(cv, q, i) ⋅ shape_gradient(cv, q, j)) * w
            Ce[i, j] += speed * shape_value(cv, q, i) * shape_gradient(cv, q, j)[1] * w
        end
        dofs = celldofs(c)
        assemble!(am, dofs, Me); assemble!(ak, dofs, Ke); assemble!(ac, dofs, Ce)
        x = getcoordinates(c)
        lo, hi = x[1], x[(2, 3, 7)[d]]
        for (i, dof) in enumerate(dofs)
            coords[dof] = ntuple(k -> lo[k] + (ξ[i][k] + 1) / 2 * (hi[k] - lo[k]), d)
        end
    end
    return coords
end

function periodic_matrices(n, d, order, a = one)
    cell, ref = ((Line, RefLine), (Quadrilateral, RefQuadrilateral), (Hexahedron, RefHexahedron))[d]
    grid = generate_grid(cell, ntuple(_ -> n, d), Vec(ntuple(_ -> 0.0, d)), Vec(ntuple(_ -> 2π, d)))
    ip = Lagrange{ref, order}()
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
    cv = CellValues(QuadratureRule{ref}(order + 2), ip, Lagrange{ref, 1}())
    M, K, C = allocate_matrix(dh), allocate_matrix(dh), allocate_matrix(dh)
    coords = assemble_box!(M, K, C, dh, cv, Ferrite.reference_coordinates(ip), Val(d), a)
    # identify dofs that differ by a period
    m = n * order
    keys = [mod.(round.(Int, c ./ (2π / m)), m) for c in coords]
    master = Dict{eltype(keys), Int}()
    column = [get!(master, k, length(master) + 1) for k in keys]
    P = sparse(1:ndofs(dh), column, 1.0, ndofs(dh), length(master))
    nodes = Vector{NTuple{d, Float64}}(undef, length(master))
    for (dof, col) in enumerate(column)
        nodes[col] = keys[dof] .* (2π / m)
    end
    return P' * M * P, P' * K * P, P' * C * P, nodes
end

function fem(p, matrices, nsteps)
    return function ()
        M, K, C, nodes = matrices
        at(g, s) = [g(s, x...) for x in nodes]
        X = ntuple(k -> getindex.(nodes, k), p.dim)
        exact = exact_values(p, p.T, X...)
        h = p.T / nsteps
        if p === ADVECTION || p === VARADV
            F = lu(M + (h / 2) * C)
            B = M - (h / 2) * C
            u0 = exact_values(p, 0.0, X...)
            run = () -> begin
                u, r = copy(u0), similar(u0)
                for _ in 1:nsteps
                    mul!(r, B, u)
                    ldiv!(u, F, r)
                end
                u
            end
            p === VARADV && return run, exact, away_from_jumps(X[1])
            return run, exact
        end
        F = cholesky(Symmetric((25 / 12h) * M + p.ν * K))
        nonlinear!(N, w, u) = p === BURGERS || p === BURGERS_FRONT ? (@. w = -u^2 / 2; mul!(N, C, w)) :
            (@. w = u - u^3; mul!(N, M, w))
        # exact starting values; the unforced front has no solution before t = 0,
        # so its history ends at 3h and stepping starts there
        first_step = p === BURGERS_FRONT ? 4 : 1
        history = [exact_values(p, (first_step - 1 - k) * h, X...) for k in 0:3]
        run = () -> begin
            U = copy.(history)
            w = similar(exact)
            N = [nonlinear!(similar(exact), w, U[k]) for k in 1:4]
            for step in first_step:nsteps
                @. w = (4 * U[1] - 3 * U[2] + 4 / 3 * U[3] - U[4] / 4) / h
                s = at(p.f, step * h)
                w .+= s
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

const SIZES = Dict("burgers" => [4, 8, 16, 32, 64, 128, 256, 512, 1024],
    "allencahn" => [4, 8, 16, 32, 64, 128, 256],
    "advection" => [8, 16, 32, 64, 128, 256, 512, 1024, 4096],
    "rd3" => [4, 8, 16, 32],
    "front" => [32, 64, 128, 256, 512, 1024, 2048, 4096],
    "varadv" => [32, 64, 128, 256, 512, 1024, 2048, 4096])
const PROBS = Dict("burgers" => BURGERS, "allencahn" => ALLEN_CAHN, "advection" => ADVECTION, "rd3" => REACTION_3D,
    "front" => BURGERS_FRONT, "varadv" => VARADV)
versions = (; Ferrite = string(pkgversion(Ferrite)))

for name in (isempty(ARGS) ? ["burgers", "allencahn", "advection"] : ARGS)
    p = PROBS[name]
    empty!(RECORDS)
    empty!(SKIPPED)
    for order in (1, 2)
        for n in SIZES[name]
            a = p === VARADV ? coefficient : one
            periodic_matrices(n, p.dim, order, a)   # compile
            assembly = @elapsed matrices = periodic_matrices(n, p.dim, order, a)
            base = (; method = "ferrite-P$order", problem = p.name, n, unknowns = (n * order)^p.dim,
                solver = p === ADVECTION || p === VARADV ? "Crank-Nicolson" : "IMEX SBDF4", assembly_s = assembly)
            r = sweep_time(s -> fem(p, matrices, s), [2^k for k in (p === BURGERS_FRONT || p === VARADV ? (4:14) : (2:13))]; key = :nsteps, base)
            save("$(p.name)_ferrite", versions)
            (r !== nothing && r.solve_min > BUDGET / 2) && break
        end
    end
end
