# Mesh-to-sphere map figures. Run: julia --project=bench -t 8 examples/meshmap_demo.jl

using ModesOnManifolds, CairoMakie, LinearAlgebra, Printf
using FFTW  # CPU transforms; not a dependency of ModesOnManifolds

include(joinpath(@__DIR__, "..", "bench", "meshes.jl"))

const FIGURES = joinpath(@__DIR__, "..", "docs", "figures")
mkpath(FIGURES)

points_matrix(points) = [points[i][k] for i in eachindex(points), k in 1:3]

function map_figure(mesh)
    V = points_matrix(mesh.vertices)
    S = permutedims(spherical_parameterisation(mesh.vertices, mesh.triangles))
    F = points_matrix(mesh.triangles)
    # The map is only defined up to rotation: turn the sphere to face the mesh.
    R = svd(V' * S)
    S = S * (R.V * R.U')
    color = [sin(4x) * cos(3y) + sin(3z) for (x, y, z) in mesh.vertices]
    fig = Figure(size = (900, 460))
    for (column, (title, positions)) in enumerate((("bumpy blob mesh", V), ("its conformal image on the sphere", S)))
        ax = Axis3(fig[1, column]; title, aspect = :data, azimuth = 0.3π, elevation = 0.15π)
        mesh!(ax, positions, F; color, colormap = :viridis, shading = NoShading)
        gap = Point3f(NaN)
        edges = [q for t in mesh.triangles for q in (Point3f.(Tuple(positions[i, :]) for i in (t..., t[1]))..., gap)]
        lines!(ax, edges; color = (:black, 0.25), linewidth = 0.3)
        hidedecorations!(ax)
        hidespines!(ax)
    end
    save(joinpath(FIGURES, "meshmap_blob.png"), fig; px_per_unit = 1)
end

function distortion_figure(cases)
    fig = Figure(size = (900, 620))
    for (row, (name, mesh)) in enumerate(cases)
        angles = Axis(fig[row, 1]; title = "$name: corner angle error", xlabel = "degrees", ylabel = "density")
        areas = Axis(fig[row, 2]; title = "$name: area ratio mesh / sphere", xlabel = "log10 ratio")
        for (label, balance, color) in (("before balancing", false, :darkorange), ("after balancing", true, :steelblue))
            S = spherical_parameterisation(mesh.vertices, mesh.triangles; balance)
            q = parameterisation_quality(mesh.vertices, mesh.triangles, S)
            @printf("%-16s %-18s angle %.3f/%.3f deg, contrast %.1f, p1/p99 %.2f/%.2f, flipped %d\n",
                name, label, q.angle_mean, q.angle_max, q.area_contrast, q.area_percentiles..., q.flipped)
            cap = row == 1 ? 1.0 : 3.0
            hist!(angles, min.(q.angles, cap); bins = range(0, cap, 50), normalization = :pdf, color = (color, 0.5), label)
            hist!(areas, log10.(q.area_ratios); bins = 60, normalization = :pdf, color = (color, 0.5), label)
        end
        axislegend(areas; position = :rt)
    end
    Label(fig[3, 1:2], "Angle errors above the axis limit are collected in the last bin."; fontsize = 12)
    save(joinpath(FIGURES, "meshmap_distortion.png"), fig; px_per_unit = 1)
end

map_figure(bumpy_blob(4))
distortion_figure((("bumpy blob", bumpy_blob(5)), ("spheroid 1:1:3", ellipsoid(5; a = 1.0, b = 1.0, c = 3.0))))
