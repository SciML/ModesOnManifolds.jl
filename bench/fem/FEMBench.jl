module FEMBench

using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF, NonlinearSolve
using OrdinaryDiffEqBDF: NLNewton
using Ferrite: Ferrite, Vec, Triangle, RefTriangle
using FerriteGmsh: FerriteGmsh
using LinearAlgebra: BLAS
using Gmsh: gmsh
import SciMLBase
using ModelingToolkit: t_nounits as t

export heat, poisson, wave, allen_cahn, allen_cahn_free, gray_scott, heat_sphere, poisson_sphere,
    square_grid, hemisphere_grid

# Threaded BLAS slows the sparse factorisations at these sizes.
__init__() = BLAS.set_num_threads(1)

@variables x y u(..) v(..)
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
const U, V = u(t, x, y), v(t, x, y)
lap(w) = Dx(Dx(w)) + Dy(Dy(w))

# Midpoints of an M x M partition of [0, π]^2, with the area of each cell as its weight.
function square_grid(M = 197)
    h = π / M
    points = vec([((i - 0.5) * h, (j - 0.5) * h) for i in 1:M, j in 1:M])
    return (; points, weights = fill(h^2, M^2))
end

# Midpoints in (θ, φ) on the northern unit hemisphere, as stereographic plane points.
function hemisphere_grid(M = 64)
    dθ, dφ = π / 2M, 2π / 4M
    angles = vec([((i - 0.5) * dθ, (j - 0.5) * dφ) for i in 1:M, j in 1:(4M)])
    points = [(tan(θ / 2) * cos(φ), tan(θ / 2) * sin(φ)) for (θ, φ) in angles]
    return (; points, angles, weights = [sin(θ) * dθ * dφ for (θ, _) in angles])
end

# Unit disk of quadratic triangles (isoparametric boundary), `n` elements per quarter circle.
function disk_grid(n)
    gmsh.initialize()
    try
        gmsh.option.setNumber("General.Verbosity", 0)
        disk = gmsh.model.occ.addDisk(0, 0, 0, 1, 1)
        gmsh.model.occ.synchronize()
        h = π / 2n
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        rim = [tag for (_, tag) in gmsh.model.getBoundary([(2, disk)], false, false)]
        gmsh.model.addPhysicalGroup(1, rim, -1, "equator")
        gmsh.model.addPhysicalGroup(2, [disk], -1, "domain")
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        return FerriteGmsh.togrid()
    finally
        gmsh.finalize()
    end
end

square(n) = MeshDomain(FiniteElementMethod.rectangle_grid(Triangle, (n, n); hi = (Float64(π), Float64(π))))
sides(Ω) = boundarypiece.(Ω, (:left, :right, :bottom, :top))
spaces(order, fields) = Dict(f => Lagrange{RefTriangle, order}() for f in fields)

function transient(eqs, bcs, Ω, fields, T; order, natural, ps = [])
    @named pdesys = PDESystem(eqs, bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, T)], [t, x, y], [f(t, x, y) for f in fields], ps)
    return pdesys, FEMDiscretization(Ω, t; spaces = spaces(order, fields), natural)
end

function measure(f; reps = 3, budget = 20.0)
    f()
    best = @timed f()
    for _ in 2:reps
        reps * best.time > budget && break
        trial = @timed f()
        trial.time < best.time && (best = trial)
    end
    return best
end

# `setup` returns `(pdesys, disc)`. Both timings follow one warm-up run of the identical configuration.
function run_fem(setup, T, dvs; points, reltol, abstol, reps, cutoff)
    pdesys, disc = setup()
    lowered = measure(() -> discretize(pdesys, disc); reps)
    prob = lowered.value
    alg = cutoff === nothing ? DFBDF() : DFBDF(nlsolve = NLNewton(new_W_dt_cutoff = cutoff))
    solved = measure(; reps) do
        T === nothing ? solve(prob, NewtonRaphson()) : solve(prob, alg; reltol, abstol, save_everystep = false)
    end
    sol = solved.value
    SciMLBase.successful_retcode(sol) || error("solve failed: $(sol.retcode)")
    vecs = [Vec(p) for p in points]
    values = reduce(hcat, [T === nothing ? sol(vecs; dv) : sol(T, vecs; dv) for dv in dvs])
    return (;
        values, dofs = length(prob.u0),
        discretise_seconds = lowered.time, solve_seconds = solved.time,
        discretise_compile_seconds = lowered.compile_time, solve_compile_seconds = solved.compile_time,
    )
end

defaults(; points = square_grid().points, reltol = 1.0e-8, abstol = reltol / 100, reps = 3, cutoff = nothing) =
    (; points, reltol, abstol, reps, cutoff)

# u_t = κΔu on [0, π]^2, zero flux.
const HEAT_T = 0.5
heat_exact(x, y; κ = 1.0, T = HEAT_T) = exp(-2κ * T) * cos(x) * cos(y) + 0.5 * exp(-13κ * T) * cos(2x) * cos(3y)
function heat(n; order = 1, κ = 1.0, T = HEAT_T, kwargs...)
    return run_fem(T, [U]; defaults(; kwargs...)...) do
        Ω = square(n)
        transient(
            [Dt(U) ~ κ * lap(U)], [u(0, x, y) ~ cos(x) * cos(y) + 0.5 * cos(2x) * cos(3y)],
            Ω, [u], T; order, natural = sides(Ω)
        )
    end
end

# -Δu = f on [0, π]^2, u = 0 on the boundary.
poisson_exact(x, y) = sin(x) * sin(y) + 0.5 * sin(2x) * sin(3y)
function poisson(n; order = 1, kwargs...)
    w = u(x, y)
    return run_fem(nothing, [w]; defaults(; kwargs...)...) do
        Ω = square(n)
        f = 2 * sin(x) * sin(y) + 6.5 * sin(2x) * sin(3y)
        @named pdesys = PDESystem([-lap(w) ~ f], [u(Γ) ~ 0 for Γ in sides(Ω)], [(x, y) ∈ Ω], [x, y], [w], [])
        (pdesys, FEMDiscretization(Ω; spaces = spaces(order, [u])))
    end
end

# u_t = v, v_t = c²Δu on [0, π]^2, zero flux. Columns of `values` are u, v.
const WAVE_T = 2.0
wave_exact(x, y; c = 1.0, T = WAVE_T) = cos(sqrt(2) * c * T) * cos(x) * cos(y)
function wave(n; order = 1, c = 1.0, T = WAVE_T, kwargs...)
    return run_fem(T, [U, V]; defaults(; kwargs...)...) do
        Ω = square(n)
        transient(
            [Dt(U) ~ V, Dt(V) ~ c^2 * lap(U)], [u(0, x, y) ~ cos(x) * cos(y), v(0, x, y) ~ 0],
            Ω, [u, v], T; order, natural = sides(Ω)
        )
    end
end

# u_t = ε²Δu + u - u³ + s on [0, π]^2, zero flux, s chosen so that u = cos(t) cos(x) cos(2y).
const AC_T = 1.0
allen_cahn_exact(x, y; T = AC_T) = cos(T) * cos(x) * cos(2y)
function allen_cahn(n; order = 1, ε = 0.1, T = AC_T, kwargs...)
    return run_fem(T, [U]; defaults(; kwargs...)...) do
        Ω = square(n)
        mode = cos(x) * cos(2y)
        s = (-sin(t) + (5ε^2 - 1) * cos(t)) * mode + (cos(t) * mode)^3
        transient([Dt(U) ~ ε^2 * lap(U) + U - U^3 + s], [u(0, x, y) ~ mode], Ω, [u], T; order, natural = sides(Ω))
    end
end

# The unforced equation from u0 = 0.5 cos(x) cos(2y) + 0.1 cos(3x) cos(y); no closed form.
function allen_cahn_free(n; order = 1, ε = 0.1, T = 2.0, kwargs...)
    return run_fem(T, [U]; defaults(; kwargs...)...) do
        Ω = square(n)
        transient(
            [Dt(U) ~ ε^2 * lap(U) + U - U^3], [u(0, x, y) ~ 0.5 * cos(x) * cos(2y) + 0.1 * cos(3x) * cos(y)],
            Ω, [u], T; order, natural = sides(Ω)
        )
    end
end

# Gray–Scott on [0, π]^2, zero flux; no closed form. Columns of `values` are u, v.
function gray_scott(n; order = 1, Du = 1.0e-2, Dv = 5.0e-3, F = 0.04, k = 0.06, T = 50.0, kwargs...)
    return run_fem(T, [U, V]; defaults(; kwargs...)...) do
        Ω = square(n)
        bump = ((1 + cos(x)) * (1 + cos(y)) / 4)^4
        eqs = [
            Dt(U) ~ Du * lap(U) - U * V^2 + F * (1 - U),
            Dt(V) ~ Dv * lap(V) + U * V^2 - (F + k) * V,
        ]
        transient(eqs, [u(0, x, y) ~ 1 - 0.5 * bump, v(0, x, y) ~ 0.25 * bump], Ω, [u, v], T; order, natural = sides(Ω))
    end
end

# The unit sphere in stereographic coordinates: the northern hemisphere is the unit disk and
# Δ_S = Δ / ρ with ρ = 4 / (1 + x² + y²)². Data even (odd) in z need zero flux (zero value) on the equator.
ρ(x, y) = 4 / (1 + x^2 + y^2)^2
# Cartesian coordinates of the sphere point above the plane point (x, y).
onsphere(x, y) = (2x, 2y, 1 - x^2 - y^2) ./ (1 + x^2 + y^2)

# Degree-2 harmonic even in z, so u(t) = exp(-6κt) u0.
harmonic2((X, Y, Z)) = (3Z^2 - 1) / 2 + X^2 - Y^2
heat_sphere_exact(θ, φ; κ = 1.0, T = 0.2) = exp(-6κ * T) * harmonic2((sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ)))
function heat_sphere(n; order = 1, κ = 1.0, T = 0.2, points = hemisphere_grid().points, kwargs...)
    return run_fem(T, [U]; defaults(; points, kwargs...)...) do
        Ω = MeshDomain(disk_grid(n))
        transient(
            [ρ(x, y) * Dt(U) ~ κ * lap(U)], [u(0, x, y) ~ harmonic2(onsphere(x, y))],
            Ω, [u], T; order, natural = [boundarypiece(Ω, :equator)]
        )
    end
end

# -Δ_S u = f with u = z + 3xz (degrees 1 and 2, odd in z), so f = 2z + 18xz.
function poisson_sphere_exact(θ, φ)
    return cos(θ) * (1 + 3 * sin(θ) * cos(φ))
end
function poisson_sphere(n; order = 1, points = hemisphere_grid().points, kwargs...)
    w = u(x, y)
    return run_fem(nothing, [w]; defaults(; points, kwargs...)...) do
        Ω = MeshDomain(disk_grid(n))
        X, _, Z = onsphere(x, y)
        @named pdesys = PDESystem(
            [-lap(w) ~ ρ(x, y) * (2Z + 18X * Z)], [u(boundarypiece(Ω, :equator)) ~ 0],
            [(x, y) ∈ Ω], [x, y], [w], []
        )
        (pdesys, FEMDiscretization(Ω; spaces = spaces(order, [u])))
    end
end

end
