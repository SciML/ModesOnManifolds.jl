# Source of docs/figures/surface_flow.png: decaying turbulence on a bumpy surface given as a mesh.
# From the root of the repository:
#
#     julia --project=bench -t 4 -e "$(cat docs/figures/src/surface_flow.jl)" gpu
#

using ModesOnManifoldsCore, CairoMakie, Printf, Random
if "gpu" in ARGS
    using CUDA
    CUDA.allowscalar(false)
end

# Freely decaying turbulence on a bumpy closed surface given as a triangle mesh.
include(joinpath(pwd(), "bench", "meshes.jl"))
function surface_turbulence(L, dt, ArrayType; ν = 5e-4, tend = 20.0, band = 8:14, seed = 2)
    mesh = bumpy_blob(5)
    p = plan(SphereDomain(L; oversample = 2), ArrayType)
    mapped = sphere_map(p, mesh.vertices, mesh.triangles; bandlimit = 24)
    S = ParametricSurface(p, mapped.X, mapped.Y, mapped.Z)
    K = gauss_curvature(S)
    @printf("bumpy surface, L = %d, %s: area factor %.2f to %.2f, conformality defect %.1e, curvature %.2f to %.2f, ∫K/4π - 1 = %.1e\n",
        L, nameof(ArrayType), extrema(area_factor(S))..., conformality_defect(S), extrema(K)..., surface_integrate(S, K) / 4π - 1)
    rng = MersenneTwister(seed)
    modes = [l in band && m <= l ? complex(randn(rng), m == 0 ? 0.0 : randn(rng)) : 0.0im for l in 0:L, m in 0:L]
    w0 = synthesize(p, copyto!(similar(analyze(p, area_factor(S))), modes))
    w0 ./= sqrt(2surface_flow_energy(S, w0) / surface_area(S))      # rms speed 1
    stepper = ETDStepper(surface_vorticity_problem(S; viscosity = ν), dt)
    u = to_coefficients(p, (w0,))
    every, steps = round(Int, 0.05 / dt), round(Int, tend / dt)
    history, frames = NTuple{4,Float64}[], []
    step!(stepper, copy(u), 0.0)    # compile
    seconds = @elapsed for k in 0:steps
        if k % every == 0
            flow = surface_flow(S, synthesize(p, u[:, :, 1]))
            speed2 = sum(c -> c .^ 2, flow.velocity)
            enstrophy = surface_integrate(S, flow.vorticity .^ 2) / 2
            push!(history, (k * dt, surface_integrate(S, speed2) / 2, enstrophy, ν * (2enstrophy - 2surface_integrate(S, K .* speed2))))
            isfinite(history[end][2]) || error("the run blew up at t = $(k * dt)")
            k in (0, steps ÷ 4, steps) && push!(frames, (k * dt, Array(analyze(p, flow.vorticity))))
        end
        k < steps && step!(stepper, u, k * dt)
    end
    t, E, Z, loss = ntuple(i -> getindex.(history, i), 4)
    h = t[2] - t[1]
    dissipated = h / 3 * (loss[1] + loss[end] + 4sum(loss[2:2:end-1]) + 2sum(loss[3:2:end-2]))
    @printf("%d steps of %g in %.1f s with diagnostics\n%6s %10s %10s\n", steps, dt, seconds, "t", "energy", "enstrophy")
    foreach(i -> @printf("%6.1f %10.5f %10.3f\n", t[i], E[i], Z[i]), unique([1:length(t)÷8:length(t); length(t)]))
    @printf("energy lost %.8f, viscous dissipation %.8f (Simpson, every %g)\n", E[1] - E[end], dissipated, h)
    @printf("share of the enstrophy at t = %g in the last tenth of the degrees: %.1e\n", tend,
        sum(abs2, frames[end][2][end-L÷10:end, :]) / sum(abs2, frames[end][2]))
    q = plan(SphereDomain(L; oversample = 2))
    θ, φ = [θ for θ in range(0, π, 300), _ in 1:600], [φ for _ in 1:300, φ in range(0, 2π, 600)]
    shape = map(c -> evaluate(q, analyze(q, Array(c)), θ, φ), S.positions)
    return (; shape, frames = [(time, evaluate(q, a, θ, φ)) for (time, a) in frames], t, E, Z)
end

r = surface_turbulence(127, 0.005, "gpu" in ARGS ? CuArray : Array)
diverging = cgrad(["#0e3d7e", "#338ced", "#efefef", "#dc3c3d", "#6e1414"])
fig = Figure(size = (1200, 700), backgroundcolor = :white, fontsize = 15, textcolor = "#191919")
for (column, (time, ω)) in enumerate(r.frames)
    cell = fig[1, column] = GridLayout()
    Label(cell[1, 1:2], "Vorticity at t = $(round(Int, time))"; halign = :left)
    ax = Axis3(cell[2, 1]; aspect = :data, azimuth = 0.25π, elevation = 0.2π, protrusions = 0, viewmode = :fitzoom)
    hidedecorations!(ax)
    hidespines!(ax)
    top = sort(vec(abs.(ω)))[round(Int, 0.995 * length(ω))]     # each time has its own scale
    surface!(ax, r.shape...; color = ω, colormap = diverging, colorrange = (-top, top), shading = NoShading)
    Colorbar(cell[2, 2]; colormap = diverging, limits = (-top, top), width = 10)
end
bottom = fig[2, 1:3] = GridLayout()
for (column, title, values) in ((1, "Kinetic energy", r.E), (2, "Enstrophy", r.Z))
    ax = Axis(bottom[1, column]; title, titlealign = :left, titlefont = :regular, xlabel = "time",
        limits = (0, r.t[end], 0, nothing), xgridvisible = false, ygridcolor = "#ebebeb")
    lines!(ax, r.t, values; color = "#257de0", linewidth = 2)
end
rowsize!(fig.layout, 2, Relative(0.28))
Label(fig[0, 1:3], "Decaying two-dimensional turbulence on a bumpy closed surface, from a triangle mesh"; fontsize = 19, halign = :left)
save("docs/figures/surface_flow.png", fig; px_per_unit = 1.5)
