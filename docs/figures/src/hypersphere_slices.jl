# Source of docs/figures/hypersphere_slices.png: Allen–Cahn phases on the 3-sphere in R^4
# and inside the 4-ball. From the root of the repository:
#
#     julia --project=bench -t 4 -e "$(cat docs/figures/src/hypersphere_slices.jl)"
#

using ModesOnManifoldsCore, CairoMakie, Printf

bistable!(dU, U, ctx, params, t) = (dU[1] .= U[1] .- U[1] .^ 3)
allen_cahn(p, ε) = SpectralProblem(p, 1; symbol = (λ, ds, ε) -> (ε^2 .* λ,), nonlinear! = bistable!, params = ε)
initial(x1, x2, x3, x4) = 0.5 * sin(5x1 + 1) * cos(4x2) * cos(5x4) + 0.3 * sin(6x2 * x3 + 3x1)

function phases(domain; ε = 0.06, T = 6.0)
    p = plan(domain)
    u = solve(allen_cahn(p, ε), (initial.(cartesian_nodes(p)...),), (0.0, T); dt = 0.1).u[end][1]
    @printf("%s: grid %s, range of u [%.3f, %.3f]\n", nameof(typeof(domain)), gridsize(p), extrema(u)...)
    return p, analyze(p, u)
end

s, a = phases(HypersphereDomain(3, 40; oversample = 2))
b, c = phases(HyperballDomain(4, 32; boundary = :neumann, oversample = 2))

disc(radius) = ([r * cos(t) for r in range(0, radius, 120), t in range(0, 2π, 361)],
    [r * sin(t) for r in range(0, radius, 120), t in range(0, 2π, 361)])

# Stereographic projection from (0, 0, 0, 1) takes S^3 to R^3; the plane X3 = 0 is the image
# of the great 2-sphere x3 = 0 and the unit circle that of its equator x4 = 0.
X, Y = disc(2.5)
ρ² = X .^ 2 .+ Y .^ 2
sphere_values = evaluate(s, a, 2X ./ (1 .+ ρ²), 2Y ./ (1 .+ ρ²), zero(X), (ρ² .- 1) ./ (1 .+ ρ²))
x, y = disc(1.0)
ball_values = evaluate(b, c, x, y, zero(x), zero(x))

fig = Figure(size = (900, 460))
circle = range(0, 2π, 361)
panels = (("Sphere S³, stereographic section X₃ = 0", X, Y, sphere_values), ("Ball B⁴, section x₃ = x₄ = 0", x, y, ball_values))
for (column, (title, xs, ys, values)) in enumerate(panels)
    axis = Axis(fig[1, column]; title, aspect = DataAspect())
    surface!(axis, xs, ys, zero(values); color = values, colormap = :balance, colorrange = (-1, 1), shading = NoShading)
    lines!(axis, cos.(circle), sin.(circle); color = :black, linewidth = 1)
end
Colorbar(fig[1, 3]; colormap = :balance, colorrange = (-1, 1), label = "u")
Label(fig[0, 1:2], "Allen–Cahn phases at t = 6"; fontsize = 16)
path = joinpath("docs", "figures", "hypersphere_slices.png")
save(path, fig; px_per_unit = 1.2)
@printf("saved hypersphere_slices.png, %d KB\n", filesize(path) ÷ 1000)
