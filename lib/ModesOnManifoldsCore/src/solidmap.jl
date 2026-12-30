export solid_from_mesh

# Interior of a solid from its smooth boundary surface: a map of the unit ball that takes
# the given wall values and does not fold. It is the harmonic extension of the wall, which
# often folds, plus polynomials that vanish at the wall, chosen to minimise the distortion
#
#     ∫ |F|² / χ(D)^(2/3) + (D² + 1) / χ(D),    F = ∂Φ/∂ξ, D = det F, χ(D) = (D + √(ε² + D²)) / 2,
#
# which is finite for folded maps while ε > 0 and forbids folding as ε -> 0: Garanzha,
# Kaporin, Kudryavtseva, Protais, Ray & Sokolov, "Foldover-free maps in 50 lines of code",
# ACM Trans. Graph. 40 (2021). Lengths are measured in the whitened solid, where an
# ellipsoid needs no correction.

# Dirichlet plan of total degree `degree` on the grid of `d`: the wall-vanishing polynomials.
_bubble_plan(d::BallDomain, degree) =
    plan(BallDomain(SphereDomain(degree, d.sphere.nlat, d.sphere.nlon), degree, d.nr, Inf))

# Spherical-frame derivatives (E_r, E_θ, E_φ) of three grid fields without a boundary condition.
function _frame_derivatives(p, fields)
    derivatives = map(q -> gradient(p, analyze(p, q)), fields)
    return ntuple(i -> map(g -> g[i], derivatives), 3)
end

# Distortion energy and its derivative with respect to E_r, E_θ, E_φ.
function _distortion((Er, Eθ, Eφ), weights, ε)
    C = (_cross(Eθ, Eφ), _cross(Eφ, Er), _cross(Er, Eθ))
    D = _dot3(Er, C[1])
    square = _dot3(Er, Er) .+ _dot3(Eθ, Eθ) .+ _dot3(Eφ, Eφ)
    root = sqrt.(ε^2 .+ D .^ 2)
    # The second form does not cancel where D << -ε.
    χ = ifelse.(D .> 0, (D .+ root) ./ 2, (ε^2 / 2) ./ (root .- D))
    energy = sum(weights .* (square ./ cbrt.(χ) .^ 2 .+ (D .^ 2 .+ 1) ./ χ))
    # dχ/dD = χ / root
    byF = 2 ./ cbrt.(χ) .^ 2
    byD = 2 .* D ./ χ .- (2 / 3 .* square ./ cbrt.(χ) .^ 2 .+ (D .^ 2 .+ 1) ./ χ) ./ root
    stress = map((E, c) -> map((e, ci) -> byF .* e .+ byD .* ci, E, c), (Er, Eθ, Eφ), C)
    return energy, stress, minimum(D)
end

# Coefficients on `bubbles` of the interior correction for the wall-harmonic map with
# derivatives `E0`. Preconditioned L-BFGS, with ε lowered as the worst fold is undone.
function _untangle(bubbles, E0; maxiter = 400, memory = 12)
    λ = laplacian_eigenvalues(bubbles)
    inverse = ifelse.(λ .== 0, 0.0, -1 ./ λ)
    w, weights = _mode_weights(bubbles), quadrature_weights(bubbles)
    inner(x, y) = sum(_inner(w, x[k], y[k]) for k in 1:3)
    function evaluate_at(b, ε)
        g = map(c -> gradient(bubbles, c), b)
        E = ntuple(i -> ntuple(k -> E0[i][k] .+ g[k][i], 3), 3)
        total, stress, smallest = _distortion(E, weights, ε)
        return total, ntuple(k -> .-divergence(bubbles, ntuple(i -> stress[i][k], 3)), 3), smallest
    end
    b = ntuple(_ -> zeros(ComplexF64, coeffsize(bubbles)), 3)
    _, _, least = evaluate_at(b, 1.0)
    regular(least) = least > 0 ? 1e-3 : sqrt(1e-6 + least^2)
    ε = regular(least)
    energy, slope, least = evaluate_at(b, ε)
    steps, changes, stalls = Any[], Any[], 0
    for k in 1:maxiter
        direction = map(copy, slope)
        coefficients = Float64[]
        for (s, y) in zip(reverse(steps), reverse(changes))
            c = inner(s, direction) / inner(s, y)
            push!(coefficients, c)
            direction = map((d, yi) -> d .- c .* yi, direction, y)
        end
        direction = map(d -> inverse .* d, direction)
        isempty(steps) || (scale = inner(steps[end], changes[end]) / inner(changes[end], map(y -> inverse .* y, changes[end]));
            direction = map(d -> scale .* d, direction))
        for (s, y, c) in zip(steps, changes, reverse(coefficients))
            β = inner(y, direction) / inner(s, y)
            direction = map((d, si) -> d .+ (c - β) .* si, direction, s)
        end
        descent = inner(slope, direction)
        t, gain = isempty(steps) ? min(1.0, 0.1 / sqrt(inner(direction, direction))) : 1.0, 0.0
        for _ in 1:25
            trial = map((x, d) -> x .- t .* d, b, direction)
            next = evaluate_at(trial, ε)
            if isfinite(next[1]) && next[1] <= energy - 1e-4 * t * descent
                step, change = map((x, y) -> x .- y, trial, b), map((x, y) -> x .- y, next[2], slope)
                if inner(step, change) > 0
                    push!(steps, step)
                    push!(changes, change)
                    length(steps) > memory && (popfirst!(steps); popfirst!(changes))
                end
                gain = energy - next[1]
                b, (energy, slope, least) = trial, next
                break
            end
            t /= 2
        end
        stalled = gain < 1e-6 * energy
        stalls = stalled ? stalls + 1 : 0
        stalls == (least > 0 ? 3 : 12) && break
        if stalled || (k % 10 == 0 && regular(least) < 0.9ε)
            # A fold that stays at this ε needs a steeper barrier.
            ε = stalled && least <= 0 ? min(regular(least), ε / 2) : regular(least)
            energy, slope, least = evaluate_at(b, ε)
            empty!(steps)
            empty!(changes)
        end
    end
    return b, least
end

# Map of the ball with the given wall, as a function from a plan to positions on its grid.
function _interior_map(surface, interior, sampling)
    _, A, center = _whitened(surface.vertices, surface.triangles)
    work = BallDomain(max(surface.degree, interior); boundary = :neumann, oversample = sampling)
    free = plan(work)
    whitened = _apply(inv(A), map((q, c) -> q .- c, _wall_harmonics(free, surface), Tuple(center)))
    correction, _ = _untangle(_bubble_plan(work, interior), _frame_derivatives(free, whitened))
    return function (target)
        d = target.domain
        inside = _apply(A, map(b -> synthesize(_bubble_plan(d, interior), b), correction))
        host = plan(BallDomain(d.sphere, d.degree, d.nr, 0.0))
        return map(.+, _wall_harmonics(host, surface), inside)
    end
end

"""
    solid_from_mesh(mesh; L = nothing, boundary = :dirichlet, degree = L, oversample = 3 // 2,
                    interior = 12, T = Float64, kwargs...) -> (; solid, report, embedding)

A `MappedBall` from the closed surface mesh of a solid without holes or voids, ready for
`solid_poisson`, `solid_imex` and `solid_second_order`. `boundary`, `degree` and
`oversample` are as for `BallDomain`; `L` defaults to the recommended degree. `mesh` and
the other keywords are as for `mesh_embedding`; an existing `MeshEmbedding` can be passed.

The surface is extended inwards by a polynomial map with corrections of degree
`interior` (at most `L`), chosen for low distortion, and of 6 degrees more if it still folds. Throws if the map folds on a grid finer than that of
the solver. `report` has the fields of `mesh_embedding` and

- `jacobian_contrast`: largest over smallest volume factor on the finer grid.
- `solid_stretch`: square root of the condition number of the diffusion tensor on the
  ball. The conjugate gradient count grows in proportion.
"""
function solid_from_mesh(mesh; L = nothing, boundary = :dirichlet, degree = nothing, oversample = 3 // 2,
        interior::Integer = 12, T = Float64, ArrayType = Array, kwargs...)
    e = mesh isa MeshEmbedding ? mesh : mesh_embedding(mesh; kwargs...)
    foreach(w -> @warn("solid_from_mesh: $w"), mesh isa MeshEmbedding ? String[] : e.report.warnings)
    L = something(L, e.report.recommended_degree)
    p = plan(BallDomain(L; boundary, degree = something(degree, L), oversample), ArrayType, T)

    # The map is fixed on its own grid, so that it does not depend on that of the solver,
    # but it must be a polynomial that the solver's basis contains.
    reach = min(e.degree, L)
    surface = MeshEmbedding(e.vertices, e.triangles, e.points, e.coefficients[1:_ncoefficients(reach), :], reach, nothing)
    on_backend(q) = copyto!(similar(laplacian_eigenvalues(p), size(q)), q)
    fine = solid = nothing
    # Folds can hide between the points where the distortion is measured, so that parts with
    # creases need more points, and the check needs more still.
    for (n, sampling) in ((min(interior, L), 3 // 2), (min(interior + 6, L), 5 // 2), (min(interior + 6, L), 7 // 2))
        check = plan(BallDomain(max(reach, n); boundary = :neumann, oversample = 4))
        positions = _interior_map(surface, n, sampling)
        try
            fine = MappedBall(check, positions(check)...)
            solid = MappedBall(p, map(on_backend, positions(p))...)
            break
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    solid === nothing &&
        throw(ArgumentError("the interior map folds over: the solid is too far from convex, or its edges are too sharp, for one ball; a smaller `maxdegree` rounds the edges more"))
    jacobian_contrast = maximum(fine.jacobian) / minimum(fine.jacobian)
    low, high = _eigenvalue_bounds(fine.flux_tensor)
    report = (; e.report..., jacobian_contrast, solid_stretch = sqrt(high / low))
    return (; solid, report, embedding = e)
end

_apply(A, q) = ntuple(i -> sum(A[i, j] .* q[j] for j in 1:3), 3)

# Harmonic extension of the surface, on the grid of `p`.
_wall_harmonics(p, surface) = map(q -> _solid_harmonics(p, analyze(p.spheres[1], q)), surface(p.spheres[1]))
