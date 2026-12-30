# From a closed genus-0 mesh to a smooth embedding of the sphere: whitening, the choice
# of sphere points, and a least-squares harmonic fit through the vertices.
# docs/CAD_PIPELINE.md has the reasoning and the references. CPU code.

using LinearAlgebra: BLAS, I, UpperTriangular, cholesky!, eigen, ldiv!, mul!, normalize

# Volume, centroid and covariance of the solid inside a closed mesh.
function _solid_moments(V, F)
    volume, first_moment, second = 0.0, zeros(3), zeros(3, 3)
    for t in axes(F, 2)
        corners = V[:, F[:, t]]
        v = _orientation(_corners(V, F, t)) / 6
        s = vec(sum(corners; dims = 2))
        volume += v
        first_moment .+= v / 4 .* s
        second .+= v / 20 .* (corners * corners' .+ s * s')
    end
    center = first_moment ./ volume
    return volume, center, second ./ volume .- center * center'
end

# (W, A, c) with V = A W + c and W the affine image of the mesh whose solid has the centroid
# and second moments of the unit ball. For an ellipsoid W is the unit sphere.
function _whitened(V, F)
    _, center, covariance = _solid_moments(V, F)
    spread, directions = eigen(Symmetric(covariance))
    minimum(spread) > 0 || throw(ArgumentError("the mesh does not enclose a solid (self-intersecting or flat?)"))
    A = directions * (sqrt.(5 .* spread) .* directions')
    return A \ (V .- center), A, center
end

# A point that sees every facet from inside, or `nothing` if none was found: maximises the
# smallest signed distance to the facet planes by subgradient steps from the origin.
function _star_center(V, F; steps = 2000)
    normals, offsets = zeros(3, size(F, 2)), zeros(size(F, 2))
    for t in axes(F, 2)
        a, b, c = _corners(V, F, t)
        n = cross(collect(_sub(b, a)), collect(_sub(c, a)))
        normals[:, t] .= n ./ norm(n)
        offsets[t] = dot(normals[:, t], a)
    end
    center, best, depth = zeros(3), zeros(3), -Inf
    for k in 1:steps
        d, t = findmin(offsets .- normals' * center)
        d > depth && ((best, depth) = (copy(center), d))
        center .-= (0.3 / sqrt(k)) .* normals[:, t]
    end
    return depth > 0 ? best : nothing
end

_ncoefficients(l) = (l + 1)^2

# Real orthonormal harmonics at the points `S` (3 x n), one row per function, ordered by
# degree: (l, 0), (l, 1) cos, (l, 1) sin, ... so that leading blocks are lower degrees.
function _harmonic_rows(S, L)
    x, s = clamp.(S[3, :], -1, 1), hypot.(S[1, :], S[2, :])
    φ = atan.(S[2, :], S[1, :])
    rows = zeros(_ncoefficients(L), size(S, 2))
    mantissa, scale = zeros(length(x)), zeros(Int, length(x))
    for m in 0:L
        _sectoral!(mantissa, scale, s, m)
        c, d = sqrt(2) .* cos.(m .* φ), -sqrt(2) .* sin.(m .* φ)
        _column!(m, L, x, mantissa, scale) do l, values
            if m == 0
                rows[l^2 + 1, :] .= values
            else
                rows[l^2 + 2m, :] .= values .* c
                rows[l^2 + 2m + 1, :] .= values .* d
            end
        end
    end
    return rows
end

# Coefficient array of a sphere plan of degree `L` from the ordering above.
function _coefficient_array(x, degree, L)
    a = zeros(ComplexF64, L + 1, L + 1)
    for l in 0:min(degree, L), m in 0:l
        a[l + 1, m + 1] = m == 0 ? x[l^2 + 1] : complex(x[l^2 + 2m], x[l^2 + 2m + 1]) / sqrt(2)
    end
    return a
end

"""
    EmbeddingFit

Least-squares fits `X(s_i) ≈ v_i` of every degree `1:degree` at once. `loo[l]` is the
weighted root-mean-square leave-one-out error of the degree-`l` fit: the misfit at each
vertex when that vertex is not used.
"""
struct EmbeddingFit
    degree::Int
    factor::Matrix{Float64}     # R in Φ'WΦ = R'R
    projected::Matrix{Float64}  # R'^-1 Φ'W V, so leading rows serve lower degrees
    loo::Vector{Float64}
end

# `S` sphere points, `V` positions, `w` weights with sum 4π.
function _fit_embedding(S, V, w, L)
    n = _ncoefficients(L)
    chunks = collect(Iterators.partition(axes(S, 2), 2048))
    normal, load = zeros(n, n), zeros(n, 3)
    for chunk in chunks
        rows = _harmonic_rows(S[:, chunk], L) .* sqrt.(w[chunk])'
        BLAS.syrk!('U', 'N', 1.0, rows, 1.0, normal)
        mul!(load, rows, (V[:, chunk] .* sqrt.(w[chunk])')', 1.0, 1.0)
    end
    # Keeps directions that the vertices do not determine at zero.
    for i in 1:n
        normal[i, i] += 1e-13
    end
    factor = cholesky!(Symmetric(normal, :U)).U
    projected = factor' \ load
    squares = zeros(L)
    for chunk in chunks
        Q = ldiv!(factor', _harmonic_rows(S[:, chunk], L))
        residual, leverage = V[:, chunk], zeros(length(chunk))
        for l in 0:L
            block = (l^2 + 1):_ncoefficients(l)
            residual .-= view(projected, block, :)' * view(Q, block, :)
            leverage .+= w[chunk] .* vec(sum(abs2, view(Q, block, :); dims = 1))
            l == 0 && continue
            squares[l] += sum(w[i] * sum(abs2, view(residual, :, k)) / max(1 - leverage[k], 1e-6)^2 for (k, i) in enumerate(chunk))
        end
    end
    return EmbeddingFit(L, Matrix(factor), projected, sqrt.(squares ./ sum(w)))
end

# Coefficients (rows as in `_harmonic_rows`, one column per coordinate) of the degree-l fit.
function _fitted(fit::EmbeddingFit, l)
    k = 1:_ncoefficients(l)
    return UpperTriangular(view(fit.factor, k, k)) \ fit.projected[k, :]
end

_sphere_weights(S, F) = 4π .* _vertex_masses(S, F)

# One point per cell of width `h`, the first in order, with the weights of its cell. Mesh
# vertices come before facet points, so they are the ones kept.
function _thin(S, w, h)
    kept, weights, cells = Int[], Float64[], Dict{NTuple{3, Int}, Int}()
    for i in axes(S, 2)
        k = get!(cells, ntuple(c -> floor(Int, S[c, i] / h), 3), length(kept) + 1)
        k > length(kept) && (push!(kept, i); push!(weights, 0.0))
        weights[k] += w[i]
    end
    return kept, weights
end

# Fit to the vertices of a mesh, thinned to about ten or more per squared degree.
function _fit_embedding(S, V, F::AbstractMatrix{<:Integer}, L)
    kept, weights = _thin(S, _sphere_weights(S, F), 0.35π / L)
    return _fit_embedding(S[:, kept], V[:, kept], weights, L)
end

_flips(S, F) = count(t -> _orientation(_corners(S, F, t)) <= 0, axes(F, 2))
_normalised(S) = S ./ sqrt.(sum(abs2, S; dims = 1))

# Cartesian components of the tangent field (u_θ, u_φ); smooth, unlike u_θ and u_φ.
function _cartesian(p::SpherePlan, (uθ, uφ))
    θ, φ = nodes(p)
    return (@.(cos(θ) * cos(φ) * uθ - sin(φ) * uφ), @.(cos(θ) * sin(φ) * uθ + cos(φ) * uφ), @.(-sin(θ) * uθ + 0 * uφ))
end

# Inverse of `_coefficient_array`.
function _coefficient_rows(a, L)
    x = zeros(_ncoefficients(L))
    for l in 0:L, m in 0:l
        c = a[l + 1, m + 1]
        m == 0 ? (x[l^2 + 1] = real(c)) : ((x[l^2 + 2m], x[l^2 + 2m + 1]) = sqrt(2) .* reim(c))
    end
    return x
end

# Fitted coefficients, energy, and coefficients of log ρ without its mean, see below.
function _spectrum_energy(S, V, F, L, weight, balance)
    fit = _fit_embedding(S, V, F, L)
    x = _fitted(fit, L)
    shortness = sum(abs2, weight .* x) + 4π * (L^2 * fit.loo[L])^2
    balance == 0 && return x, shortness, zeros(0)
    contrast = log.(_vertex_masses(V, F) ./ _vertex_masses(S, F))
    q = _fitted(_fit_embedding(S, [contrast'; zeros(2, length(contrast))], F, L), L)[:, 1]
    q[1] = 0
    return x, shortness + balance^2 * sum(abs2, q), q
end

# Slide the sphere points along the surface to shorten the spectrum of the embedding:
# minimise Σ_l (l-1)^4 |X_l|² plus the misfit, weighted as degree L + 1. That is the energy of
# Veerapaneni et al., J. Comput. Phys. 230 (2011) §6 with growing weights; an ellipsoid with
# affine sphere points has none. Damped Gauss-Newton over smooth tangent fields
# ∇a + n × ∇b of degree Lu. Steps that reverse a triangle are refused.
#
# The spectrum alone does not see a region that is crushed on the sphere, and long bent shapes
# end up there. `balance` adds balance² |log ρ|², ρ the area factor: it changes by
# u·∇log ρ + div u under a displacement u.
function _shorten_spectrum(S, V, F, L, Lu; balance = 0.0, steps = 8)
    p = plan(SphereDomain(L; oversample = 3 // 2))
    weight = reduce(vcat, [fill(float(max(l - 1, 0))^2, 2l + 1) for l in 0:L])
    n = _ncoefficients(Lu) - 1
    scaling = [isqrt(j) + 0.5 for j in 1:n]
    potential(c, degree) = _coefficient_array([0; c ./ scaling], Lu, degree)
    basis = [gradient(p, potential(j .== 1:n, L)) for j in 1:n]
    energy(points) = _spectrum_energy(points, V, F, L, weight, balance)
    x, E, q = energy(S)
    damping = 1e-3
    for _ in 1:steps
        tangents = [gradient(p, _coefficient_array(x[:, k], L, L)) for k in 1:3]
        J = zeros(_ncoefficients(L), 3, 2n)
        for j in 1:n, k in 1:3
            (g1, g2), (t1, t2) = basis[j], tangents[k]
            J[:, k, j] .= weight .* _coefficient_rows(analyze(p, t1 .* g1 .+ t2 .* g2), L)
            J[:, k, n + j] .= weight .* _coefficient_rows(analyze(p, t2 .* g1 .- t1 .* g2), L)
        end
        J = reshape(J, :, 2n)
        H, b = J' * J, J' * vec(weight .* x)
        if balance > 0
            t1, t2 = gradient(p, _coefficient_array(q, L, L))
            B = zeros(_ncoefficients(L), 2n)
            for j in 1:n
                g1, g2 = basis[j]
                B[:, j] .= _coefficient_rows(analyze(p, t1 .* g1 .+ t2 .* g2), L)
                l = isqrt(j)
                B[j + 1, j] -= l * (l + 1) / scaling[j]
                B[:, n + j] .= _coefficient_rows(analyze(p, t2 .* g1 .- t1 .* g2), L)
            end
            H .+= balance^2 .* (B' * B)
            b .+= balance^2 .* (B' * q)
        end
        scale = sum(H[i, i] for i in 1:2n) / 2n
        previous = E
        for _ in 1:8
            step = cholesky(Symmetric(H + damping * scale * I)) \ b
            a1, a2 = gradient(p, potential(step[1:n], L))
            b1, b2 = gradient(p, potential(step[(n + 1):end], L))
            field = map(u -> evaluate(p, analyze(p, u), S[1, :], S[2, :], S[3, :]), _cartesian(p, (a1 .- b2, a2 .+ b1)))
            trial = _normalised(S .+ reduce(vcat, permutedims.(field)))
            if _flips(trial, F) == 0
                next = energy(trial)
                if next[2] < E
                    S, (x, E, q) = trial, next
                    damping = max(damping / 5, 1e-8)
                    break
                end
            end
            damping *= 5
        end
        E > 0.98 * previous && break
    end
    return S
end

# Parameter correction (Hoschek 1988): move each sphere point to the foot of the
# perpendicular from its vertex to the fitted surface, then refit. Removes the jitter of a
# discrete map, which is tangential.
function _correct_points(S, V, F, L; steps = 4)
    p = plan(SphereDomain(L + 1))
    best = _fit_embedding(S, V, F, L)
    for _ in 1:steps
        x = _fitted(best, L)
        derivatives = map(1:3) do k
            g = gradient(p, _coefficient_array(x[:, k], L, L + 1))
            reduce(hcat, [_coefficient_rows(analyze(p, u), L + 1) for u in _cartesian(p, g)])
        end
        trial = similar(S)
        for chunk in Iterators.partition(axes(S, 2), 2048)
            rows = _harmonic_rows(S[:, chunk], L + 1)
            misfit = V[:, chunk] .- x' * view(rows, 1:_ncoefficients(L), :)
            slopes = [d' * rows for d in derivatives]
            for (k, i) in enumerate(chunk)
                s = S[:, i]
                e = normalize(cross(s, float.(1:3 .== argmin(abs.(s)))))
                frame = [e cross(s, e)]
                J = reduce(vcat, [view(slopes[c], :, k)' for c in 1:3]) * frame
                trial[:, i] .= s .+ frame * (J \ misfit[:, k])
            end
        end
        trial = _normalised(trial)
        _flips(trial, F) == 0 || break
        fit = _fit_embedding(trial, V, F, L)
        fit.loo[L] < best.loo[L] || break
        gain = fit.loo[L] / best.loo[L]
        S, best = trial, fit
        gain > 0.8 && break
    end
    return S, best
end
