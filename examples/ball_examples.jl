# Heat, Allen–Cahn and wave equations inside the unit ball, and Allen–Cahn inside a
# solid given only by its surface.
# Run: julia --project=bench -t 4 examples/ball_examples.jl

using ModesOnManifolds, CairoMakie, Printf
using FFTW  # CPU transforms; not a dependency of ModesOnManifolds


symbol_heat(λ, ds, κ) = (κ .* λ,)
bistable!(dU, U, ctx, params, t) = (dU[1] .= U[1] .- U[1] .^ 3)

# Heat, walls held at the temperature g = z: relaxes to the harmonic extension of g.
p = plan(BallDomain(24; boundary = :dirichlet))
x, y, z = cartesian_nodes(p)
w = harmonic_extension(p, z[:, :, end])
hot = @. exp(-20 * ((x - 0.3)^2 + y^2 + z^2))
heat = SpectralProblem(p, 1; symbol = symbol_heat, params = 0.1)
v = solve(heat, (hot .- w,), (0.0, 10.0); dt = 1.0).u[end][1]
@printf("heat: distance from the steady state u = z after t = 10: %.1e\n", maximum(abs, v .+ w .- z))

# Wave, Dirichlet walls: a pulse, with its energy ∫ (u_t² + |∇u|²)/2.
wave = SpectralProblem(p, 2; symbol = (λ, ds, _) -> ((0, 1), (λ, 0)))
pulse = @. (1 - x^2 - y^2 - z^2) * exp(-20 * (x^2 + y^2 + (z - 0.2)^2))
energy(u, ut) = integrate(p, (ut .^ 2 .+ reduce(.+, map(g -> g .^ 2, gradient(p, analyze(p, u))))) ./ 2)
ending = solve(wave, (pulse, zero(pulse)), (0.0, 5.0); dt = 0.5).u[end]
start = to_grid(p, to_coefficients(p, (pulse, zero(pulse))))
@printf("wave: energy at t = 0 and t = 5: %.10f %.10f\n", energy(start...), energy(ending...))

# Allen–Cahn, insulating walls.
q = plan(BallDomain(40; boundary = :neumann, oversample = 2))
X = cartesian_nodes(q)
initial(x, y, z) = 0.5 * sin(5x + 1) * cos(4y) * cos(5z) + 0.3 * sin(6y * z + 3x)
allen = SpectralProblem(q, 1; symbol = symbol_heat, nonlinear! = bistable!, params = 0.05^2)
u = solve(allen, (initial.(X...),), (0.0, 6.0); dt = 0.1).u[end][1]

# The same in a solid given by its surface.
bump(x, y, z) = 0.25 * (x^3 - 3x * y^2) + 0.3 * y * z + 0.2 * z^3
surface = map(s -> ((1 .+ 0.7 .* bump.(X...)) .* s)[:, :, end], X)
solid = MappedBall(q, surface...)
us = solid_imex(solid, (initial.(solid.positions...),), (0.0, 6.0); dt = 0.1,
    diffusion = (0.05^2,), reaction! = bistable!).u[1]
@printf("Allen–Cahn in the solid: volume %.6f, range of u [%.3f, %.3f]\n", solid_integrate(solid, one.(us)), extrema(us)...)

# Image of the ball's section y = 0: positions (x, z) and values on a polar grid.
# In the mapped solid it is a slightly curved surface, drawn in projection.
function section(plan, positions, u)
    a = analyze(plan, u)
    radii, angles = range(0, 1, 70), range(0, 2π, 241)
    points = ([r * sin(t) for r in radii, t in angles], zeros(70, 241), [r * cos(t) for r in radii, t in angles])
    at(f) = evaluate(plan, analyze(plan, f), points...)
    return at(positions[1]), at(positions[3]), evaluate(plan, a, points...)
end

fig = Figure(size = (900, 430))
panels = (("Unit ball", q, X, u), ("Mapped solid", q, solid.positions, us))
for (column, (title, plan, positions, field)) in enumerate(panels)
    axis = Axis(fig[1, column]; title, xlabel = "x", ylabel = "z", aspect = DataAspect())
    xs, zs, values = section(plan, positions, field)
    surface!(axis, xs, zs, zero(values); color = values, colormap = :balance, colorrange = (-1, 1), shading = NoShading)
    lines!(axis, xs[end, :], zs[end, :]; color = :black, linewidth = 1)
end
Colorbar(fig[1, 3]; colormap = :balance, colorrange = (-1, 1), label = "u")
Label(fig[0, 1:2], "Allen–Cahn phases at t = 6, insulating walls, image of the section y = 0"; fontsize = 16)
path = joinpath(@__DIR__, "..", "docs", "figures", "ball_slice.png")
save(path, fig; px_per_unit = 1.2)
@printf("saved ball_slice.png, %d KB\n", filesize(path) ÷ 1000)
