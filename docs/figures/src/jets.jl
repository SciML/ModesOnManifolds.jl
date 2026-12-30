# Source of docs/figures/jets.png: decaying turbulence on a rotating sphere.
# From the root of the repository:
#
#     julia --project=bench -t 4 -e "$(cat docs/figures/src/jets.jl)"
#

using ModesOnManifoldsCore, CairoMakie, Printf, Random

# Freely decaying turbulence on a sphere rotating at Ω. The inverse cascade stops at the
# Rhines scale, where eddies turn into Rossby waves, and leaves alternating zonal jets.
function jets(L, dt; Ω = 100.0, tend = 40.0, band = (L ÷ 4):(L ÷ 3), seed = 1)
    p = plan(SphereDomain(L; oversample = 3 // 2))
    rng = MersenneTwister(seed)
    λ = laplacian_eigenvalues(p)
    ω0 = [l in band && m <= l ? complex(randn(rng), m == 0 ? 0.0 : randn(rng)) : 0.0im for l in 0:L, m in 0:L]
    mean_square(v) = sum(c -> integrate(p, abs2.(c)), v) / 4π
    velocity(ω) = synthesize_vector(p, vorticity_velocity(p, ω))
    ω0 ./= sqrt(mean_square(velocity(ω0)))      # rms speed 1
    νh = 200 / (L * (L + 1))^4                  # damps the smallest scale at the rate 200
    prob = vorticity_problem(p; viscosity = λ -> -νh .* λ .^ 4, rotation = Ω)
    stepper, u = ETDStepper(prob, dt), reshape(copy(ω0), L + 1, L + 1, 1)
    every, steps = round(Int, 0.1 / dt), round(Int, tend / dt)
    times, zonal, energy, zonal_share, enstrophy = Float64[], Vector{Float64}[], Float64[], Float64[], Float64[]
    seconds = @elapsed for k in 0:steps
        if k % every == 0
            vθ, vφ = velocity(u[:, :, 1])
            mean_wind = vec(sum(vφ; dims = 2)) ./ size(vφ, 2)
            push!(times, k * dt)
            push!(zonal, mean_wind)
            push!(energy, mean_square((vθ, vφ)) / 2)
            push!(zonal_share, integrate(p, mean_wind .^ 2 .* one.(vφ)) / 8π / energy[end])
            push!(enstrophy, mean_square((synthesize(p, u[:, :, 1]),)) / 2)
            isfinite(energy[end]) || error("the run blew up at t = $(k * dt)")
        end
        k < steps && step!(stepper, u, k * dt)
    end
    @printf("jets: L = %d, Ω = %g, dt = %g, %d steps in %.0f s\n", L, Ω, dt, steps, seconds)
    @printf("%6s %10s %10s %14s %14s\n", "t", "energy", "enstrophy", "zonal share", "max mean wind")
    for k in unique([1; 11; 51; 101:100:length(times); length(times)])
        @printf("%6.1f %10.4f %10.2f %14.3f %14.3f\n", times[k], energy[k], enstrophy[k], zonal_share[k], maximum(abs, zonal[k]))
    end
    latitude = 90 .- rad2deg.(vec(nodes(p)[1]))
    longitude = rad2deg.(vec(nodes(p)[2]))
    wind = zonal[end]
    signs = count(i -> wind[i] * wind[i+1] < 0, 1:length(wind)-1)
    @printf("sign changes of the final mean wind between the poles: %d; Rhines wavenumber √(Ω/U) = %.1f\n", signs, sqrt(Ω / sqrt(2energy[end])))
    return (; Ω, longitude, latitude, times, wind = reduce(hcat, zonal), initial = synthesize(p, ω0), final = synthesize(p, u[:, :, 1]))
end

r = jets(127, 0.004)
diverging = cgrad(["#0e3d7e", "#338ced", "#efefef", "#dc3c3d", "#6e1414"])
ink, muted = "#191919", "#666666"
fig = Figure(size = (1200, 860), backgroundcolor = :white, fontsize = 15, textcolor = ink)
ticks = (-60:30:60, ["60°S", "30°S", "0°", "30°N", "60°N"])
axis(where, title; kw...) = Axis(where; title, titlealign = :left, titlefont = :regular, yticks = ticks,
    limits = (nothing, (-90, 90)), xgridvisible = false, ygridvisible = false, xtickcolor = muted, ytickcolor = muted, kw...)
# Latitudes ascend for heatmap!.
map_of(u) = permutedims(reverse(u; dims = 1))
south = reverse(r.latitude)
for (column, field, title) in ((1, r.initial, "Vorticity at t = 0"), (2, r.final, "Vorticity at t = $(round(Int, r.times[end]))"))
    ax = axis(fig[1, column][1, 1], title; xticks = (0:90:270, ["0°", "90°E", "180°", "90°W"]))
    top = sort(vec(abs.(field)))[round(Int, 0.995 * length(field))]
    h = heatmap!(ax, r.longitude, south, map_of(field); colormap = diverging, colorrange = (-top, top))
    Colorbar(fig[1, column][1, 2], h; width = 10)
end
ax = axis(fig[2, 1][1, 1], "Zonal-mean eastward wind"; xlabel = "time")
top = maximum(abs, r.wind)
h = heatmap!(ax, r.times, south, map_of(r.wind); colormap = diverging, colorrange = (-top, top))
Colorbar(fig[2, 1][1, 2], h; width = 10)
ax = axis(fig[2, 2], "Zonal-mean eastward wind at t = $(round(Int, r.times[end]))"; xlabel = "speed (initial rms speed = 1)")
vlines!(ax, 0; color = "#c2c2c2", linewidth = 1)
lines!(ax, r.wind[:, end], r.latitude; color = "#257de0", linewidth = 2)
Label(fig[0, 1:2], "Decaying turbulence on a sphere rotating at Ω = $(round(Int, r.Ω)) organises into zonal jets";
    fontsize = 19, halign = :left)
save("docs/figures/jets.png", fig; px_per_unit = 1.5)
