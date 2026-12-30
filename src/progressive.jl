# Sphere points for any closed mesh without holes, however uneven or limbed. The conformal
# map crushes limbs exponentially and folds in rounding; this one cannot fold: the mesh is
# collapsed vertex by vertex to a tetrahedron, and each vertex is put back inside its ring of
# neighbours, where a valid place always exists (Praun and Hoppe, "Spherical parametrization
# and remeshing", ACM Trans. Graph. 22, 2003). All positions are improved on the way by
# minimising the stretch ∫ |∇X|² dA over the surface, X the map from the sphere to the
# surface, which is infinite for a crushed triangle.

_unit3(a) = a ./ sqrt(_dot3(a, a))

_neighbours(F, star, v) = unique!([F[k, t] for t in star for k in 1:3 if F[k, t] != v])

# Stretch of a facet, N / s²: s = det(q1, q2, q3) is twice its area on the sphere while it is small,
# and vanishes also for a triangle as wide as a hemisphere, so that none grows too large. The
# small multiple r of N is the stretch of the inverse map, which keeps thin facets from fanning out.
# As a function of one corner q + x1 e1 + x2 e2, N is c - 2 g·x + a |x|² and s is linear.
# Fills `terms` with (c, g, a, s, r) for the facets around vertex `v`.
function _stretch_terms!(terms, V, F, S, star, v, (e1, e2, q))
    empty!(terms)
    for t in star
        k = F[1, t] == v ? 1 : F[2, t] == v ? 2 : 3
        i, j = F[mod1(k + 1, 3), t], F[mod1(k + 2, 3), t]
        A, B = _column(S, i), _column(S, j)
        a, b, m = _sub(A, q), _sub(B, q), _cross(A, B)
        QQ, PP, PQ, r = _facet_metric(_column(V, v), _column(V, i), _column(V, j))
        g = (QQ - PQ) .* b .+ (PP - PQ) .* a
        push!(terms, (QQ * _dot3(b, b) + PP * _dot3(a, a) - 2PQ * _dot3(a, b), _dot3(g, e1), _dot3(g, e2),
            QQ + PP - 2PQ, _dot3(q, m), _dot3(e1, m), _dot3(e2, m), r))
    end
    return all(term -> term[5] > 0, terms)
end

# Inner products of the sides from the first corner, times the area, and r as above.
# Degenerate facets need some room as well. For a surface of area 4π.
function _facet_metric(x1, x2, x3)
    Q, P = _sub(x2, x1), _sub(x3, x1)
    m = _cross(Q, P)
    w = sqrt(_dot3(m, m)) / 2 + 1e-9
    QQ, PP, PQ = _dot3(Q, Q), _dot3(P, P), _dot3(P, Q)
    r = 0.2 / (4w * max(w, 0.05 * max(QQ, PP, QQ + PP - 2PQ)))
    return w * QQ, w * PP, w * PQ, r
end

function _facet_stretch(V, F, S, t)
    q1, q2, q3 = _corners(S, F, t)
    s = _dot3(q1, _cross(q2, q3))
    s > 0 || return Inf
    a, b = _sub(q2, q1), _sub(q3, q1)
    QQ, PP, PQ, r = _facet_metric(_corners(V, F, t)...)
    return (QQ * _dot3(b, b) + PP * _dot3(a, a) - 2PQ * _dot3(a, b)) * (1 / s^2 + r)
end

# Stretch around `v` when it is moved to `p`.
function _star_stretch!(S, V, F, star, v, p)
    S[1, v], S[2, v], S[3, v] = p
    return sum(t -> _facet_stretch(V, F, S, t), star)
end

# Newton steps for the position of one vertex, never leaving the kernel of its ring.
function _relax!(S, V, F, star, v, terms; steps = 1)
    for _ in 1:steps
        q = _column(S, v)
        e1 = _unit3(_cross(q, abs(q[1]) < 0.6 ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)))
        e2 = _cross(q, e1)
        _stretch_terms!(terms, V, F, S, star, v, (e1, e2, q)) || return
        g1 = g2 = h11 = h12 = h22 = 0.0
        for (c, n1, n2, a, s0, s1, s2, r) in terms
            i2, i3, i4 = 1 / s0^2, 1 / s0^3, 1 / s0^4
            g1 -= 2 * (n1 * (i2 + r) + c * s1 * i3)
            g2 -= 2 * (n2 * (i2 + r) + c * s2 * i3)
            h11 += 2a * (i2 + r) + 8 * n1 * s1 * i3 + 6c * s1^2 * i4
            h22 += 2a * (i2 + r) + 8 * n2 * s2 * i3 + 6c * s2^2 * i4
            h12 += 4 * (n1 * s2 + n2 * s1) * i3 + 6c * s1 * s2 * i4
        end
        # Newton direction with the absolute values of the eigenvalues of the Hessian.
        half, skew = (h11 + h22) / 2, hypot((h11 - h22) / 2, h12)
        λ1, λ2 = abs(half + skew), abs(half - skew)
        floor_ = 1e-10 * max(λ1, λ2)
        sinα, cosα = sincos(atan(h12, (h11 - h22) / 2) / 2)
        p1, p2 = -(cosα * g1 + sinα * g2) / max(λ1, floor_), -(cosα * g2 - sinα * g1) / max(λ2, floor_)
        dx, dy = cosα * p1 - sinα * p2, sinα * p1 + cosα * p2
        isfinite(dx) && isfinite(dy) && hypot(dx, dy) > 0 || return
        reach = min(1.0, 1 / hypot(dx, dy))
        for (_, _, _, _, s0, s1, s2, _) in terms
            slope = s1 * dx + s2 * dy
            slope < 0 && (reach = min(reach, -0.9 * s0 / slope))
        end
        before = _star_stretch!(S, V, F, star, v, q)
        improved = false
        for _ in 1:10
            improved = _star_stretch!(S, V, F, star, v, _unit3(q .+ (reach * dx) .* e1 .+ (reach * dy) .* e2)) < before
            improved && break
            reach /= 4
        end
        improved || (S[:, v] .= q; return)
    end
end

_unit_area(V, F) = V .* sqrt(4π / sum(t -> _area(_corners(V, F, t)), axes(F, 2)))

function _stars(F, n)
    stars = [Int[] for _ in 1:n]
    foreach(t -> foreach(k -> push!(stars[F[k, t]], t), 1:3), axes(F, 2))
    return stars
end

# Gauss-Seidel sweeps of `_relax!` over all vertices.
function _relax_sweeps!(S, V, F; sweeps)
    V, stars, terms = _unit_area(V, F), _stars(F, size(S, 2)), NTuple{8, Float64}[]
    for _ in 1:sweeps, v in axes(S, 2)
        _relax!(S, V, F, stars[v], v, terms)
    end
    return S
end

# Collapse the mesh to a tetrahedron, changing `F` and `stars`. Returns the collapses (v, u, star
# of v), v merged into u, and the lengths of that list at the end of each round.
function _collapse!(F, stars, V)
    n = size(V, 2)
    neighbours(v) = _neighbours(F, stars[v], v)
    possible(v, u) = length(intersect(neighbours(v), neighbours(u))) == 2
    # Distance of the target from the facet planes that vanish, then short edges and low valence.
    function cost(v, u)
        target, total = _column(V, u), 0.0
        for t in stars[v]
            a, b, c = _corners(V, F, t)
            m = _cross(_sub(b, a), _sub(c, a))
            area = sqrt(_dot3(m, m))
            area > 0 && (total += _dot3(m, _sub(target, a))^2 / area)
        end
        edge = _sub(target, _column(V, v))
        crowded = length(stars[u]) + length(stars[v]) > 12
        return total + (crowded ? 0.1 : 1e-3) * _dot3(edge, edge)^2
    end
    alive, collapses, rounds = trues(n), Tuple{Int, Int, Vector{Int}}[], Int[]
    while length(collapses) < n - 4
        candidates = Tuple{Float64, Int, Int}[]
        for v in findall(alive)
            best = (Inf, 0, 0)
            for u in neighbours(v)
                c = cost(v, u)
                c < best[1] && possible(v, u) && (best = (c, v, u))
            end
            best[2] == 0 || push!(candidates, best)
        end
        sort!(candidates)
        touched, stop = falses(n), min(n - 4, length(collapses) + max(1, length(candidates) ÷ 5))
        for (_, v, u) in candidates
            length(collapses) == stop && break
            (touched[v] || touched[u] || !possible(v, u)) && continue
            touched[[v; neighbours(v)]] .= true
            push!(collapses, (v, u, copy(stars[v])))
            for t in stars[v]
                if u in view(F, :, t)
                    foreach(w -> w == v || filter!(!=(t), stars[w]), F[:, t])
                else
                    F[findfirst(==(v), view(F, :, t)), t] = u
                    push!(stars[u], t)
                end
            end
            alive[v] = false
        end
        push!(rounds, length(collapses))
    end
    return collapses, rounds, findall(alive)
end

# A place for `v` in its ring, near its neighbour `u` on the bisector of the ring's corner there if the
# middle of the ring will not do.
function _insert!(S, V, F, star, v, u)
    before = after = 0
    for t in star
        k = findfirst(==(v), view(F, :, t))
        a, b = F[mod1(k + 1, 3), t], F[mod1(k + 2, 3), t]
        a == u && (after = b)
        b == u && (before = a)
    end
    q = _column(S, u)
    tangent(w) = _unit3(w .- _dot3(w, q) .* q)
    d1, d2 = tangent(_column(S, after)), tangent(_column(S, before))
    angle = mod(atan(_dot3(_cross(d1, d2), q), _dot3(d1, d2)), 2π)
    bisector = cos(angle / 2) .* d1 .+ sin(angle / 2) .* _cross(q, d1)
    middle = _unit3(reduce(.+, (_column(S, w) for w in _neighbours(F, star, v))))
    places = [[middle]; [_unit3(q .+ 0.5^k .* bisector) for k in 1:45]]
    energies = map(p -> _star_stretch!(S, V, F, star, v, p), places)
    S[:, v] .= places[argmin(energies)]
    return minimum(energies) < Inf
end

function _progressive_parameterisation(V, triangles; sweeps = 5)
    F, n = copy(triangles), size(V, 2)
    stars, terms = _stars(F, n), NTuple{8, Float64}[]
    V = _unit_area(V, F)
    collapses, rounds, last4 = _collapse!(F, stars, V)

    S = zeros(3, n)
    corners = [1 -1 -1 1; 1 -1 1 -1; 1 1 -1 -1] ./ sqrt(3)
    base = F[:, stars[last4[1]][1]]
    S[:, [base; setdiff(last4, base)]] .= corners
    _orientation(_corners(S, F, stars[last4[1]][1])) > 0 || (S[:, base[[2, 3]]] .= S[:, base[[3, 2]]])

    placed = falses(n)
    placed[last4] .= true
    for i in length(collapses):-1:1
        v, u, star = collapses[i]
        for t in star
            if v in view(F, :, t)
                foreach(w -> w == v || push!(stars[w], t), F[:, t])
            else
                F[findfirst(==(u), view(F, :, t)), t] = v
                filter!(!=(t), stars[u])
            end
        end
        _insert!(S, V, F, star, v, u) || return nothing     # only in rounding
        placed[v] = true
        _relax!(S, V, F, star, v, terms; steps = 20)
        ring = _neighbours(F, star, v)
        for _ in 1:3
            foreach(w -> _relax!(S, V, F, stars[w], w, terms; steps = 2), ring)
            _relax!(S, V, F, star, v, terms; steps = 2)
        end
        if i - 1 in rounds
            for _ in 1:sweeps, w in findall(placed)
                _relax!(S, V, F, stars[w], w, terms)
            end
        end
    end
    return _relax_sweeps!(S, V, triangles; sweeps = 4sweeps)
end

# Bisect the facets that are too long on the surface `V` or on the sphere for `maxdegree`.
# Midpoints of edges on the sphere cannot fold the map.
function _refined_with_points(V, F, S, maxdegree)
    carry(Q, parents) = (Q = [Q zeros(3, length(parents))]; n = size(Q, 2) - length(parents);
        foreach(((i, (a, b)),) -> Q[:, n + i] .= (Q[:, a] .+ Q[:, b]) ./ 2, enumerate(parents)); Q)
    V, F, parents = _bisected(V, F, 0.7π / maxdegree)
    S = _relax_sweeps!(_normalised(carry(S, parents)), V, F; sweeps = 20)
    S, F, parents = _bisected(S, F, 0.9π / maxdegree)
    V = carry(V, parents)
    return V, F, _relax_sweeps!(_normalised(S), V, F; sweeps = 20)
end
