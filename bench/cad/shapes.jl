# Shapes, exact solutions and eigenvalue references for the CAD pipeline, shared by
# test/test_cad.jl and the scripts in this directory. Every shape is generated.

using ModesOnManifolds, LinearAlgebra, Printf
const MM = ModesOnManifolds
include(joinpath(@__DIR__, "..", "meshes.jl"))

# ---- Shapes. Tessellations are deliberately not images of the icosphere where noted. ----

# Surface of revolution about z from (r, z) points, bottom pole to top pole, with fan caps.
function lathe(profile, nφ)
    V, F, rings = Point3[], NTuple{3, Int}[], Vector{Int}[]
    for (r, z) in profile
        first_ = length(V) + 1
        r == 0 ? push!(V, (0.0, 0.0, z)) : append!(V, [(r * cos(2π * j / nφ), r * sin(2π * j / nφ), z) for j in 0:(nφ - 1)])
        push!(rings, collect(first_:length(V)))
    end
    for (A, B) in zip(rings[1:(end - 1)], rings[2:end]), j in 1:nφ
        n = mod1(j + 1, nφ)
        length(A) == 1 ? push!(F, (A[1], B[n], B[j])) : length(B) == 1 ? push!(F, (A[j], A[n], B[1])) :
            push!(F, (A[j], A[n], B[n]), (A[j], B[n], B[j]))
    end
    return (vertices = V, triangles = F)
end

function extrude(polygon, triangles, h)
    n = length(polygon)
    V = Point3[[(x, y, 0.0) for (x, y) in polygon]; [(x, y, h) for (x, y) in polygon]]
    F = [[(a, c, b) for (a, b, c) in triangles]; [(a + n, b + n, c + n) for (a, b, c) in triangles]]
    for i in 1:n
        j = mod1(i + 1, n)
        push!(F, (i, j, j + n), (i, j + n, i + n))
    end
    return (vertices = V, triangles = F)
end

latlong_spheroid(c, n) = lathe([(0 < k < n ? sin(π * k / n) : 0.0, -c * cos(π * k / n)) for k in 0:n], 2n)
cylinder(n; half = 1.0) = lathe([(0.0, -half), (1.0, -half), (1.0, half), (0.0, half)], n)
cube() = extrude([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], [(1, 2, 3), (1, 3, 4)], 1.0)
bracket() = extrude([(0.0, 0.0), (2.0, 0.0), (2.0, 0.5), (0.5, 0.5), (0.5, 2.0), (0.0, 2.0)],
    [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6)], 1.0)
shaft(n) = lathe([(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (1.0, 1.0), (1.0, 1.4), (0.6, 1.4), (0.6, 3.0), (0.4, 3.0), (0.4, 3.6), (0.0, 3.6)], n)

# Three thin arms, five times as long as wide, from facets as long as the arms.
function spider(; reach = 4.0, width = 0.8, height = 0.4)
    corner = width / 2 / sin(π / 3)
    outline = NTuple{2, Float64}[]
    for k in 0:2
        c, s = cos(2π * k / 3), sin(2π * k / 3)
        turned(x, y) = (c * x - s * y, s * x + c * y)
        push!(outline, turned(corner * cos(π / 3), -width / 2), turned(reach, -width / 2), turned(reach, width / 2))
    end
    # Points 3k+1 are the inner corners, each before its arm.
    inner(k) = 3 * mod(k, 3) + 1
    top = [(1, 4, 7); [f for k in 0:2 for f in ((inner(k), inner(k) + 1, inner(k) + 2), (inner(k), inner(k) + 2, inner(k + 1)))]]
    return extrude(outline, top, height)
end

# Bars x + s(z) along a curve, images of the ball under polynomial maps of degree 2 and 3.
# The first is star-shaped, the second is not.
const BEND = 0.35
bar(level, shift, c) = (s = icosphere(level); (vertices = [(x + shift(c * z), y, c * z) for (x, y, z) in s.vertices], triangles = s.triangles))
bent_bar(level, c) = bar(level, z -> BEND / c * z^2, c)
const S_LENGTH = 4.0
s_shift(z) = 2.5 * ((z / S_LENGTH)^3 - 0.6 * z / S_LENGTH)
s_bend(level) = bar(level, s_shift, S_LENGTH)

# Smooth star-shaped solids r = R(direction) without a polynomial map of low degree: the
# rounded cube x⁴ + y⁴ + z⁴ = 1 and a waisted Cassini surface (|x|² + 1)² - 4z² = B.
const CASSINI = 1.1^4
quartic_radius((x, y, z)) = (x^4 + y^4 + z^4)^(-1 / 4)
cassini_radius((x, y, z)) = sqrt(2z^2 - 1 + sqrt((1 - 2z^2)^2 - 1 + CASSINI))
radial_mesh(level, radius) = (s = icosphere(level); (vertices = [radius(v) .* v for v in s.vertices], triangles = s.triangles))

# ---- Exact solutions from the level set q = 0 of the true surface, whatever the map. ----

struct LevelSet{Q, G, H}
    q::Q
    ∇q::G
    Hq::H
end
spheroid_level(c) = LevelSet((x, y, z) -> 1 - x^2 - y^2 - (z / c)^2, (x, y, z) -> [-2x, -2y, -2z / c^2],
    (x, y, z) -> Diagonal([-2.0, -2.0, -2 / c^2]))
function bar_level(shift, slope, curvature, c)
    w(x, z) = x - shift(z)
    return LevelSet((x, y, z) -> 1 - w(x, z)^2 - y^2 - (z / c)^2,
        (x, y, z) -> [-2w(x, z), -2y, 2w(x, z) * slope(z) - 2z / c^2],
        (x, y, z) -> [-2.0 0 2slope(z); 0 -2 0; 2slope(z) 0 2w(x, z)*curvature(z)-2slope(z)^2-2/c^2])
end
bent_level(c) = bar_level(z -> BEND / c * z^2, z -> 2BEND / c * z, z -> 2BEND / c, c)
s_level() = bar_level(s_shift, z -> 2.5 / S_LENGTH * (3 * (z / S_LENGTH)^2 - 0.6), z -> 15z / S_LENGTH^3, S_LENGTH)
quartic_level() = LevelSet((x, y, z) -> 1 - x^4 - y^4 - z^4, (x, y, z) -> -4 .* [x, y, z] .^ 3,
    (x, y, z) -> Diagonal(-12 .* [x, y, z] .^ 2))
cassini_level() = LevelSet((x, y, z) -> CASSINI - (x^2 + y^2 + z^2 + 1)^2 + 4z^2,
    (x, y, z) -> -4 * (x^2 + y^2 + z^2 + 1) .* [x, y, z] .+ [0, 0, 8z],
    (x, y, z) -> -8 .* [x, y, z] * [x, y, z]' - 4 * (x^2 + y^2 + z^2 + 1) * I + Diagonal([0, 0, 8]))

# Root-mean-square distance (to first order) of a fitted surface from the true one, in units
# of the radius of the ball of equal volume: the quantity that `geometry_error` estimates.
function true_geometry_error(e, level)
    S = surface_from_mesh(e; L = max(e.report.degree, 16)).surface
    distance = map((x...) -> level.q(x...) / norm(level.∇q(x...)), S.positions...)
    return sqrt(surface_integrate(S, distance .^ 2) / surface_area(S)) / cbrt(3 * MM._volume(e.vertices, e.triangles) / 4π)
end

field(x, y, z) = sin(x + 0.3) * cos(0.9y) + 0.5sin(0.8z)
∇field(x, y, z) = [cos(x + 0.3) * cos(0.9y), -0.9sin(x + 0.3) * sin(0.9y), 0.4cos(0.8z)]
Hfield(x, y, z) = [-sin(x + 0.3)*cos(0.9y) -0.9cos(x + 0.3)*sin(0.9y) 0
                   -0.9cos(x + 0.3)*sin(0.9y) -0.81sin(x + 0.3)*cos(0.9y) 0
                   0 0 -0.32sin(0.8z)]

# Laplace–Beltrami operator of the restriction of `field` to the level set.
function surface_laplacian_of_field(level, x, y, z)
    g, H, h = level.∇q(x, y, z), level.Hq(x, y, z), Hfield(x, y, z)
    n = g / norm(g)
    return tr(h) - (tr(H) - n' * H * n) / norm(g) * dot(n, ∇field(x, y, z)) - n' * h * n
end

relative(S, integrate_, u, v) = sqrt(integrate_(S, (u .- v) .^ 2) / integrate_(S, v .^ 2))

function surface_poisson_error(S, level)
    u = field.(S.positions...)
    f = .-surface_laplacian_of_field.((level,), S.positions...)
    r = surface_poisson(S, f .- surface_mean(S, f); rtol = 1e-12)
    return relative(S, surface_integrate, r.u, u .- surface_mean(S, u)), r.iterations
end

# u = e^{-t} field on the surface: ∂t u = Δu + source.
function surface_heat_error(S, level, dt)
    u, Δu = field.(S.positions...), surface_laplacian_of_field.((level,), S.positions...)
    source!(dU, U, ctx, _, t) = (dU[1] .+= .-exp(-t) .* (u .+ Δu))
    r = surface_imex(S, (u,), (0.0, 1.0); dt, diffusion = (1.0,), reaction! = source!)
    return relative(S, surface_integrate, r.u[1], exp(-1) .* u)
end

# u = q g with g = exp(x/2) + sin(0.8z) vanishes on the TRUE wall, while the solver has u = 0
# on the fitted one, so that geometry errors count. (Exact values on the fitted wall would
# hide them.) Returns u and its Laplacian.
function wall_fields(S, level)
    X = S.positions
    values = map(X...) do x, y, z
        q, ∇q, Δq = level.q(x, y, z), level.∇q(x, y, z), tr(level.Hq(x, y, z))
        g, gx, gz = exp(x / 2) + sin(0.8z), exp(x / 2) / 2, 0.8cos(0.8z)
        (q * g, Δq * g + 2 * (∇q[1] * gx + ∇q[3] * gz) + q * (gx / 2 - 0.64sin(0.8z)))
    end
    return first.(values), last.(values)
end
function solid_poisson_error(S, level)
    u, Δu = wall_fields(S, level)
    r = solid_poisson(S, Δu; rtol = 1e-12)
    return relative(S, solid_integrate, r.u, u), r.iterations
end
function solid_heat_error(S, level, dt)
    u, Δu = wall_fields(S, level)
    source!(dU, U, ctx, _, t) = (dU[1] .+= .-exp(-t) .* (u .+ Δu))
    r = solid_imex(S, (u,), (0.0, 1.0); dt, diffusion = (1.0,), reaction! = source!)
    return relative(S, solid_integrate, r.u[1], exp(-1) .* u)
end

# ---- Eigenvalue references. ----

# Dirichlet eigenvalues in closed form: unit cube, and cylinder of radius 1 and height 2.
const CUBE_SOLID = π^2 .* [3, 6, 6, 6]
const J0_ZERO, J1_ZERO = 2.404825557695773, 3.831705970207512
const CYLINDER_SOLID = [J0_ZERO^2 + π^2 / 4, J0_ZERO^2 + π^2, J1_ZERO^2 + π^2 / 4, J1_ZERO^2 + π^2 / 4] |> sort
# Surface of the unit cube: P1 finite elements on up to 786432 facets, Richardson extrapolated,
# which changed by less than 1e-6 on the last refinement.
const CUBE_SURFACE = [4.1660873, 4.1660873, 4.1660873, 11.4991766, 11.4991766, 11.4991766, 14.1361271, 14.1361271]

# J_m by its integral representation; the trapezoidal rule converges spectrally.
_besselj(m, x) = sum(cos(m * t - x * sin(t)) for t in range(0, 2π; length = 201)[1:200]) / 200

# Surface of the capped cylinder: separation of variables, with u and its derivative
# along the surface matched at the edge, for functions even and odd in z.
function cylinder_surface(count)
    found = Float64[]
    for m in 0:12, odd in (false, true)
        function mismatch(λ)
            k = sqrt(λ)
            J, dJ = _besselj(m, k), k * (_besselj(m - 1, k) - _besselj(m + 1, k)) / 2
            q = λ - m^2
            κ = sqrt(abs(q))
            u, du = q >= 0 ? (odd ? (sin(κ), κ * cos(κ)) : (cos(κ), -κ * sin(κ))) :
                (odd ? (tanh(κ), κ) : (1.0, κ * tanh(κ)))
            return du * J + dJ * u
        end
        grid = range(1e-3, 30; length = 20000)
        for (a, b) in zip(grid[1:(end - 1)], grid[2:end])
            # Where both are lost in rounding the sign means nothing.
            abs(_besselj(m, sqrt(a))) + abs(_besselj(m + 1, sqrt(a))) > 1e-9 || continue
            mismatch(a) * mismatch(b) < 0 || continue
            for _ in 1:60
                c = (a + b) / 2
                mismatch(c) * mismatch(a) > 0 ? (a = c) : (b = c)
            end
            abs(mismatch(a)) < 1e-6 && append!(found, m == 0 ? [a] : [a, a])
        end
    end
    return sort(found)[1:count]
end

# Lowest eigenvalues by block inverse iteration from the fields `start`.
function lowest_eigenvalues(inverse, inner, start, count; iterations = 10)
    B, values = start, zeros(0)
    for _ in 1:iterations
        Y = map(inverse, B)
        K, G = [inner(u, v) for u in B, v in Y], [inner(u, v) for u in Y, v in Y]
        values, Q = eigen(Symmetric((K + K') / 2), Symmetric(G))
        B = [sum(Q[i, j] .* Y[i] for i in eachindex(Y)) for j in eachindex(Y)]
        B = [u ./ sqrt(inner(u, u)) for u in B]
    end
    return values[1:count]
end
function surface_eigenvalues(S, count)
    x, y, z = S.positions
    start = [u .- surface_mean(S, u) for u in (x, y, z, x .* y, y .* z, x .* z, x .^ 2, z .^ 2, x .* y .* z, z .^ 3, x .* z .^ 2, y .* z .^ 2)]
    return lowest_eigenvalues(u -> surface_poisson(S, u .- surface_mean(S, u); rtol = 1e-9).u, (u, v) -> surface_integrate(S, u .* v), start, count)
end
function dirichlet_eigenvalues(S, count)
    x, y, z = S.positions
    start = [one.(x), x, y, z, x .* y, y .* z, x .* z, x .^ 2, z .^ 2]
    return lowest_eigenvalues(u -> solid_poisson(S, .-u; rtol = 1e-9).u, (u, v) -> solid_integrate(S, u .* v), start, count)
end

show_report(name, r) = @printf("%-22s %-9s vertices %5d  degree %2d  geometry %.1e  sharp %3d  contrast %5.1f  stretch %4.1f\n",
    name, r.method, r.vertices, r.degree, r.geometry_error, r.sharp_edges, r.area_contrast, r.stretch)
