# Gray–Scott patterns growing on a surface given only as a triangle mesh.
#   julia --project=bench -t 4 examples/readme_animation.jl [output directory]
# Writes blob_pattern.gif, blob_pattern.mp4 and four stills (default: docs/readme).

using ModesOnManifoldsCore, CairoMakie, LinearAlgebra, Printf

include(joinpath(@__DIR__, "..", "bench", "meshes.jl"))

# --- simulation (quoted in docs/ARRAYS.md) ---
function simulate(mesh, times; L = 96)
    p = plan(SphereDomain(L; oversample = 2))
    m = sphere_map(p, mesh.vertices, mesh.triangles; bandlimit = 48)   # mesh -> sphere
    S = ParametricSurface(p, m.X, m.Y, m.Z)                            # its metric
    reaction!(dU, (u, v), ctx, params, t) =                            # Gray–Scott
        (dU[1] .= 0.035 .* (1 .- u) .- u .* v .^ 2; dU[2] .= u .* v .^ 2 .- 0.095 .* v)
    problem = surface_problem(S, 2; diffusion = (1.6e-4, 0.8e-4), reaction!)
    x, y, z = cartesian_nodes(p)                                       # eight initial spots
    spot(k, h = 1 - (2k - 1) / 8, r = sqrt(1 - h^2)) =
        exp.(-60 .* ((x .- r * cos(2.4k)) .^ 2 .+ (y .- r * sin(2.4k)) .^ 2 .+ (z .- h) .^ 2))
    seed = 0.5 .* min.(sum(spot, 1:8), 1)
    sol = solve(problem, (1 .- seed, seed), (0.0, times[end]); dt = 1.0, saveat = times)
    frames = [grid_to_mesh(p, m, analyze(p, v)) for (u, v) in sol.u]   # back to the mesh
    return frames, S, m
end
# --- end of simulation ---

const BACKGROUND = RGBf(0.035, 0.04, 0.065)
const PALETTE = cgrad([RGBf(0.12, 0.16, 0.34), RGBf(0.2, 0.28, 0.55), RGBf(0.1, 0.55, 0.6),
    RGBf(0.95, 0.75, 0.4), RGBf(1.0, 0.95, 0.85)], [0.0, 0.3, 0.55, 0.8, 1.0])

# CairoMakie has no depth buffer, so project here: rotate about the vertical axis,
# keep the faces turned towards the viewer and draw them back to front.
function view_of(V, F, values, angle; tilt = 0.35)
    spin = [cos(angle) -sin(angle) 0; sin(angle) cos(angle) 0; 0 0 1]
    # rows of `camera`: screen right, screen up, towards the viewer
    camera = [1 0 0; 0 sin(tilt) cos(tilt); 0 -cos(tilt) sin(tilt)]
    P = camera * spin * V
    normals = zero(P)
    front = Tuple{Float64, Int}[]
    for (t, f) in enumerate(F)
        a, b, c = (P[:, i] for i in f)
        n = cross(b - a, c - a)
        foreach(i -> normals[:, i] .+= n, f)
        n[3] > 0 && push!(front, (a[3] + b[3] + c[3], t))
    end
    faces = [F[t][k] for (_, t) in sort!(front), k in 1:3]
    light = normalize([-0.4, 0.55, 0.75])
    colors = map(eachindex(values)) do i
        n = normalize(normals[:, i])
        shade = 0.5 + 0.6 * max(0, dot(n, light))
        rim = 0.35 * (1 - clamp(n[3], 0, 1))^3              # keeps the outline readable
        c = PALETTE[clamp(values[i] / 0.36, 0, 1)]
        RGBf(min(1, shade * c.r + 0.5rim), min(1, shade * c.g + 0.7rim), min(1, shade * c.b + rim))
    end
    return Point2f.(P[1, :], P[2, :]), faces, colors
end

function draw(V, F, values, angle; size = 960, radius)
    fig = Figure(; size = (size, size), figure_padding = 0, backgroundcolor = BACKGROUND)
    ax = Axis(fig[1, 1]; backgroundcolor = BACKGROUND, aspect = DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    points, faces, colors = view_of(V, F, values, angle)
    mesh!(ax, points, faces; color = colors, shading = NoShading)
    limits!(ax, -radius, radius, -radius, radius)
    return fig
end

function main(outdir; frames = 150, hold = 24, fps = 15, T = 5000.0)
    mkpath(outdir)
    mesh = bumpy_blob(6; amplitude = 1.6)
    simulate(bumpy_blob(3), [1.0])                                   # compile before timing
    growing = frames - hold
    times = [T * (k / (growing - 1))^1.6 for k in 0:(growing - 1)]   # early growth is fast
    elapsed = @elapsed (values, S, m) = simulate(mesh, times)
    @printf "simulation: %.1f s (%d saved states, %d vertices, %d triangles)\n" elapsed length(values) length(mesh.vertices) length(mesh.triangles)
    @printf "map: angle %.3f/%.3f deg, contrast %.2f, smoothing %.1e / %.1e\n" m.quality.angle_mean m.quality.angle_max m.quality.area_contrast m.smoothing.max m.smoothing.rms
    @printf "area: spectral surface %.5f, mesh %.5f\n" surface_area(S) total_area(mesh)
    @printf "v at the end: %.3f .. %.3f\n" extrema(values[end])...

    V = [v[k] for k in 1:3, v in mesh.vertices]
    radius = 1.03 * maximum(norm, mesh.vertices)
    stills = round.(Int, (0.12, 0.3, 0.6, 1.0) .* frames)
    mktempdir() do dir
        rendering = @elapsed for k in 1:frames
            fig = draw(V, mesh.triangles, values[min(k, growing)], 2π * (k - 1) / frames; radius)
            file = joinpath(dir, @sprintf("frame%04d.png", k))
            save(file, fig; px_per_unit = 1)
            i = findfirst(==(k), stills)
            i === nothing || cp(file, joinpath(outdir, "still_$i.png"); force = true)
        end
        @printf "rendering %d frames: %.1f s\n" frames rendering
        encode(dir, outdir, fps)
    end
end

function encode(dir, outdir, fps; gif_width = 420)
    ffmpeg = CairoMakie.Makie.FFMPEG_jll.ffmpeg()
    input = joinpath(dir, "frame%04d.png")
    mp4, gif = joinpath(outdir, "blob_pattern.mp4"), joinpath(outdir, "blob_pattern.gif")
    run(`$ffmpeg -loglevel error -y -framerate $fps -i $input -vf scale=720:720:flags=lanczos -c:v libx264 -crf 22 -pix_fmt yuv420p $mp4`)
    filter = "scale=$gif_width:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];" *
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    run(`$ffmpeg -loglevel error -y -framerate $fps -i $input -vf $filter $gif`)
    foreach(f -> @printf("%s: %.2f MB\n", f, filesize(f) / 1e6), (gif, mp4))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(get(ARGS, 1, joinpath(@__DIR__, "..", "docs", "readme")))
end
