# Source of docs/figures/solid_torus.png. From the root of the repository:
#
#     julia --project=bench -t 4 -e "$(cat docs/figures/src/solid_torus.jl)"
#
#
#     julia --project=bench -t 4 docs/figures/src/solid_torus.jl

using ModesOnManifoldsCore, CairoMakie, LinearAlgebra, Printf, Random
using CairoMakie.Makie.GeometryBasics: TriangleFace
BLAS.set_num_threads(4)
# Allen–Cahn ∂t T = δ² ΔT + T - T³ in an insulated ring from smooth noise.
const R0, δ, tf = 2.5, 0.12, 12.0
d = SolidTorusDomain(26, 80; major_radius = R0, k_r = δ^2, oversample = 1.5)
p = plan(d)
println("grid ", gridsize(p), "  coefficients ", coeffsize(p))
a = analyze(p, randn(Xoshiro(3), gridsize(p)...))
a .*= exp.(3 .* laplacian_eigenvalues(p))                      # smooths the noise
T0 = synthesize(p, a); T0 .-= integrate(p, T0) / integrate(p, one.(T0)); T0 .*= 0.5 / maximum(abs, T0)
problem = SpectralProblem(p, 1; symbol = (λ, _, _) -> (λ,), nonlinear! = (dU, U, ctx, _, t) -> (dU[1] .= U[1] .- U[1] .^ 3))
energy(T) = (g = gradient(p, analyze(p, T)); integrate(p, δ^2 / 2 .* (g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) .+ (1 .- T .^ 2) .^ 2 ./ 4))
sol = solve(problem, (T0,), (0.0, tf); dt = 0.1, saveat = 2.0)
E = [energy(u[1]) for u in sol.u]
println("free energy ", round.(E; digits = 4)); @assert all(diff(E) .< 0)
T = sol.u[end][1]; c = analyze(p, T)
println("T in ", extrema(T))

tail(x) = sqrt(sum(abs2, x) / sum(abs2, c))
println("root of the energy share of the last 8 wavenumbers ", tail(c[:, end-7:end]))

field(X, Y, Z) = evaluate(p, c, X, Y, Z)
pos(r, θ, φ) = ((R0 + r * cos(θ)) * cos(φ), (R0 + r * cos(θ)) * sin(φ), r * sin(θ))
points, faces = Point3f[], TriangleFace{Int}[]
function patch!(grid)                                          # one mesh, so that faces are depth-sorted together
    offset, (m, n) = length(points), size(grid)
    append!(points, Point3f.(vec(grid)))
    for j in 1:n-1, i in 1:m-1
        q = offset + i + (j - 1) * m
        push!(faces, TriangleFace(q, q + 1, q + m + 1), TriangleFace(q, q + m + 1, q + m))
    end
end
cut = (-0.75π, -0.25π)                                         # removed quarter, towards the viewer
patch!([pos(1.0, θ, φ) for θ in range(0, 2π, 97), φ in range(cut[2], cut[1] + 2π, 321)])
for φ in cut
    patch!([pos(r, θ, φ) for r in range(0, 1, 33), θ in range(0, 2π, 97)])
end
values_ = field(Float64.(getindex.(points, 1)), Float64.(getindex.(points, 2)), Float64.(getindex.(points, 3)))

ink, muted = colorant"#0b0b0b", colorant"#52514e"
map_ = cgrad([colorant"#104281", colorant"#2a78d6", colorant"#efefef", colorant"#e34948", colorant"#8f1f1f"])
set_theme!(Theme(textcolor = ink, fontsize = 15, backgroundcolor = colorant"#ffffff"))
fig = Figure(size = (1180, 560))
Label(fig[1, 1:3], "Allen–Cahn pattern in a solid ring, t = 12"; fontsize = 20, halign = :left, tellwidth = false)
ax = Axis3(fig[2, 1]; aspect = :data, azimuth = -π / 2, elevation = 0.7, viewmode = :fitzoom, protrusions = 0, title = "A quarter cut away", titlefont = :regular)
hidedecorations!(ax); hidespines!(ax)
light = normalize([-0.5, -0.5, 1.0])                          # the colour itself carries T: shade by at most 35 %
wall_normals = vec([[cos(θ) * cos(φ), cos(θ) * sin(φ), sin(θ)] for θ in range(0, 2π, 97), φ in range(cut[2], cut[1] + 2π, 321)])
shade = [i <= length(wall_normals) ? 0.825 + 0.175 * dot(wall_normals[i], light) : 1.0 for i in eachindex(points)]
rgb = RGBf.(get(map_, (values_ .+ 1) ./ 2))
mesh!(ax, copy(points), copy(faces); color = [RGBf(s * q.r, s * q.g, s * q.b) for (s, q) in zip(shade, rgb)], shading = NoShading)
flat = Axis(fig[2, 2]; aspect = DataAspect(), title = "Cut through the mid-plane, Z = 0", titlefont = :regular, xlabel = "X / a", ylabel = "Y / a",
    xticks = -3:1.5:3, yticks = -3:1.5:3, backgroundcolor = :transparent, xgridvisible = false, ygridvisible = false,
    xticklabelcolor = muted, yticklabelcolor = muted)
hidespines!(flat, :t, :r)
empty!(points); empty!(faces)
patch!([((R0 + x) * cos(φ), (R0 + x) * sin(φ), 0.0) for x in range(-1, 1, 81), φ in range(0, 2π, 481)])
mesh!(flat, [Point2f(q[1], q[2]) for q in points], faces; colormap = map_, colorrange = (-1, 1), shading = NoShading,
    color = field(Float64.(getindex.(points, 1)), Float64.(getindex.(points, 2)), zeros(length(points))))
Colorbar(fig[2, 3]; colormap = map_, colorrange = (-1, 1), label = "T", ticks = -1:0.5:1, height = Relative(0.7))
colsize!(fig.layout, 1, Relative(0.53))
path = "docs/figures/solid_torus.png"
save(path, fig; px_per_unit = 1.5); println("saved ", filesize(path) ÷ 1000, " KB")
