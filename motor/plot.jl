# Plain check plot of the cogging torque: motor/results/comparison.png.
using CairoMakie, JSON3
data = JSON3.read(read(joinpath(@__DIR__, "results", "motor.json"), String))
angles, reference = Float64.(data.fine_angles), Float64.(data.fine_reference)
fig = Figure(size = (900, 700))
top = Axis(fig[1, 1]; ylabel = "cogging torque, N m/m", title = "Coarse meshes, linear iron")
bottom = Axis(fig[2, 1]; ylabel = "minus reference, N m/m", xlabel = "rotor angle, degrees")
for (key, label, color) in (("fine_moving_1_1", "moving band", "#f47230"), ("fine_sliding_1_1", "sliding band", "#00b894"), ("fine_block_1_1", "block, 80 orders", "#257de0"))
    T = Float64.(data[key])
    lines!(top, angles, T; label, color)
    lines!(bottom, angles, T .- reference; color)
end
lines!(top, angles, reference; label = "reference", color = :gray, linestyle = :dash)
axislegend(top; position = :lt)
save(joinpath(@__DIR__, "results", "comparison.png"), fig)
