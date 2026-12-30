# Figures from bench/results/ferrite_validation.json plus one heat solve on the blob.
#   julia --project=bench -t 8 bench/ferrite/figures.jl

using CairoMakie, JSON3
include(joinpath(@__DIR__, "..", "meshes.jl"))
include(joinpath(@__DIR__, "problems.jl"))
using .FerriteRef

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
results = JSON3.read(read(joinpath(ROOT, "bench", "results", "ferrite_validation.json"), String))
mkpath(joinpath(ROOT, "docs", "figures"))

styles = [("P1", "#257de0", :circle), ("P2", "#f47230", :rect), ("P2-flat", "#00b894", :utriangle)]

fig = Figure(size = (1000, 420))
panels = [
    (fig[1, 1], "poisson", :ndofs, "Poisson: error against unknowns", "unknowns"),
    (fig[1, 2], "heat CN, 400 steps", :time, "Heat (CN, 400 steps): error against solve time", "factor + step time [s]"),
]
for (position, problem, xfield, title, xlabel) in panels
    ax = Axis(position; title, xlabel, ylabel = "relative L² error", xscale = log10, yscale = log10,
        xgridcolor = (:black, 0.08), ygridcolor = (:black, 0.08))
    for (label, color, marker) in styles
        rows = [r for r in results.spatial if r.problem == problem && r.element == label]
        isempty(rows) || scatterlines!(ax, [r[xfield] for r in rows], [r.error for r in rows];
            color, marker, markersize = 10, linewidth = 2, label)
    end
    if xfield === :ndofs
        n = [1e3, 1e5]
        for (slope, y0, text) in ((-1.0, 0.08, "h²"), (-1.5, 1.5e-4, "h³"))
            y = y0 .* (n ./ 1e3) .^ slope
            lines!(ax, n, y; color = :gray50, linestyle = :dash, linewidth = 1)
            text!(ax, n[2], y[2]; text, color = :gray40, fontsize = 12)
        end
    end
    axislegend(ax; position = :lb, framevisible = false)
end
save(joinpath(ROOT, "docs", "figures", "ferrite_sphere_convergence.png"), fig; px_per_unit = 1)

mesh_blob = bumpy_blob(5)
check_mesh(mesh_blob)
fem = assemble_surface(mesh_blob)
u0 = nodal(fem, p -> sin(4p[1]) * sin(4p[2]) + sin(4p[3]) / 2)
times = (0.0, 0.01, 0.04)
states = [t == 0 ? u0 : solve_heat(fem, u0; T = t, dt = t / 100).u for t in times]

vertices = [Point3f(p) for p in mesh_blob.vertices]
faces = [mesh_blob.triangles[i][j] for i in eachindex(mesh_blob.triangles), j in 1:3]
limit = maximum(abs, u0)
fig = Figure(size = (1100, 400), figure_padding = (10, 10, 10, 30))
local plt
for (i, (t, u)) in enumerate(zip(times, states))
    ax = Axis3(fig[1, i]; title = "heat on bumpy blob, t = $t", aspect = :data, azimuth = 0.3π, elevation = 0.15π,
        viewmode = :fitzoom, protrusions = 0)
    hidedecorations!(ax)
    hidespines!(ax)
    global plt = mesh!(ax, vertices, faces; color = vertex_values(fem, u), colorrange = (-limit, limit),
        colormap = ["#1757ac", "#257de0", "#efefef", "#ec4647", "#a82a2b"])
end
Colorbar(fig[1, 4], plt; label = "u")
save(joinpath(ROOT, "docs", "figures", "ferrite_blob_heat.png"), fig; px_per_unit = 1)

foreach(f -> println(f, "  ", filesize(joinpath(ROOT, "docs", "figures", f)) ÷ 1024, " KiB"),
    ("ferrite_sphere_convergence.png", "ferrite_blob_heat.png"))
