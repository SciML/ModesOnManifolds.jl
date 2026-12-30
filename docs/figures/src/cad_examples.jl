# Source of docs/figures/cad_examples.png: from an STL file to a heat equation on the surface and
# in the solid, for a smooth bent bar and a stepped shaft with sharp edges, both generated.
# From the root of the repository:
#
#     julia --project=bench -t 4 -e "$(cat docs/figures/src/cad_examples.jl)"
#

using CairoMakie
include(joinpath(pwd(), "bench", "cad", "shapes.jl"))

fig = Figure(size = (1000, 900))
for (row, (name, part)) in enumerate(("Bent bar" => bar(4, z -> 0.06z^2, 6.0), "Stepped shaft" => shaft(48)))
    path = write_stl(joinpath(mktempdir(), "part.stl"), part...)

    (; surface, report, embedding) = surface_from_mesh(path; maxdegree = 32)
    @printf("%s: geometry error %.1e, degree %d, %d sharp mesh edges, area contrast %.0f\n", name,
        report.geometry_error, report.degree, report.sharp_edges, report.area_contrast)

    # Heat on the surface from a hot end.
    z = surface.positions[3]
    hot = @. exp(-4 * (z - $(maximum(z)))^2)
    u = surface_imex(surface, (hot,), (0.0, 1.0); dt = 0.02, diffusion = (0.3,)).u[1]
    @printf("    surface heat content: %.8f at t = 0, %.8f at t = 1\n", surface_integrate(surface, hot), surface_integrate(surface, u))

    # The same in the solid, with insulated walls.
    (; solid) = solid_from_mesh(embedding; L = 24, boundary = :neumann)
    Z = solid.positions[3]
    inside = solid_imex(solid, ((@. exp(-4 * (Z - $(maximum(Z)))^2)),), (0.0, 1.0); dt = 0.05, diffusion = (0.3,)).u[1]
    @printf("    solid volume %.5f, wall temperature %.3f to %.3f\n", solid_integrate(solid, one.(Z)), extrema(inside[:, :, end])...)

    V, F = clean_mesh(read_mesh(path)...)
    left = Axis3(fig[row, 1]; title = "$name: $(size(F, 2)) facets", aspect = :data, azimuth = 1.7π, elevation = 0.1π)
    mesh!(left, V', F'; color = :gray85, shading = NoShading)
    wireframe!(left, Makie.GeometryBasics.Mesh(Point3f.(eachcol(V)), [Makie.GeometryBasics.TriangleFace(f...) for f in eachcol(F)]); color = (:black, 0.5), linewidth = 0.4)
    right = Axis3(fig[row, 2]; title = "Fitted surface, temperature at t = 1", aspect = :data, azimuth = 1.7π, elevation = 0.1π)
    # Repeating the first longitude closes the seam.
    closed(q) = hcat(q, q[:, 1])
    shown = surface!(right, map(closed, surface.positions)...; color = closed(u), colormap = :viridis, shading = NoShading)
    Colorbar(fig[row, 3], shown)
    foreach(hidedecorations!, (left, right))
end
save("docs/figures/cad_examples.png", fig)
