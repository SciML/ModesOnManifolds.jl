# A strongly anisotropic cylinder (k_z/k_r = 100, H/R = 7) in weak convection on its side
# and top, standing on a warm plate: first with the package's own stepper, then with the
# exported linear system inside an implicit loop that also solves for the plate.
# Run: julia --project=bench -t 4 examples/cylinder_examples.jl

using ModesOnManifolds, CairoMakie, LinearAlgebra, Printf
using FFTW  # CPU transforms; not a dependency of ModesOnManifolds

R, H = 0.5, 3.5
k_r, k_z, c = 2.0, 200.0, 3.0
h_side, h_base, h_top = 0.01 * k_r / R, 5 * k_z / H, 0.05 * k_z / H
p = plan(CylinderDomain(4, 14, 20; radius = R, height = H, k_r, k_z, heat_capacity = c, h_side, h_base, h_top))

# 1. A plate with a warm off-centre spot that oscillates in time.
r, _, θ = nodes(p)
spot = exp.(-6 .* ((r .* cos.(θ) ./ R .- 0.3) .^ 2 .+ (r .* sin.(θ) ./ R) .^ 2))[:, 1, :]
base(t) = 1 .+ sin(20t) .* spot
T = cylinder_imex(p, zero(p.grid), (0.0, 0.3); dt = 0.001, base)
@printf("contact with an oscillating spot: T in [%.4f, %.4f] at t = 0.3\n", extrema(T)...)

# 2. The plate is a lumped heat capacity with its own heater, coupled to the cylinder by the
# flow through the base. Implicit Euler for (x, θ_plate): the cylinder block is diagonal, so
# it is eliminated and one scalar equation is left.
sys = modal_system(p; orders = 0)          # a uniform plate drives order 0 only
flow = face_flow(sys, :base)
b = wall_operator(sys, :base) * ones(length(flow.base))
C_plate, heater = 2.0, 30.0
centre = temperature_operator(sys, (zeros(3), H .* [0.0, 0.5, 1.0], zeros(3)))

function coupled(tf, n)
    τ = tf / n
    x, plate, lost = zeros(length(sys)), 0.0, 0.0
    leak = face_flow(sys, :side).state .+ face_flow(sys, :top).state
    gain = 1 ./ (1 .- τ .* sys.D)
    history = [(0.0, plate, centre * x)]
    for k in 1:n
        # x = gain (x_old + τ b plate);  C (plate - old)/τ = heater + state'x + (sum of data) plate
        coupling = flow.state' * (gain .* b) * τ + sum(flow.base)
        plate = (C_plate / τ * plate + heater + flow.state' * (gain .* x)) / (C_plate / τ - coupling)
        x = gain .* (x .+ τ .* b .* plate)
        lost += τ * leak' * x
        push!(history, (k * τ, plate, centre * x))
    end
    stored = heat_operator(sys)' * x + C_plate * plate
    return history, stored, lost
end
history, stored, lost = coupled(1.0, 400)
@printf("coupled plate: %d states, plate %.4f, axis at base, middle, top %.4f %.4f %.4f at t = 1\n", length(sys), history[end][2], history[end][3]...)
@printf("heat supplied %.4f, stored %.4f, lost through side and top %.4f, imbalance %.1e\n", heater, stored, lost, heater - stored - lost)

fig = Figure(size = (900, 430))
axis = Axis(fig[1, 1]; title = "Oscillating warm spot, section θ = 0, t = 0.3", xlabel = "x / R", ylabel = "z / H")
a = analyze(p, T)
xs, zs = range(-1, 1, 81), range(0, 1, 121)
section = evaluate(p, a, [R * x for x in xs, z in zs], zeros(81, 121), [H * z for x in xs, z in zs])
map_ = heatmap!(axis, xs, zs, section; colormap = :viridis)
Colorbar(fig[1, 2], map_; label = "T")
axis = Axis(fig[1, 3]; title = "Heated plate coupled to the cylinder", xlabel = "t", ylabel = "T")
times = first.(history)
lines!(axis, times, getindex.(history, 2); label = "plate", color = :black)
for (i, name) in enumerate(("axis, base", "axis, middle", "axis, top"))
    lines!(axis, times, [state[3][i] for state in history]; label = name)
end
axislegend(axis; position = :rb)
path = joinpath(@__DIR__, "..", "docs", "figures", "cylinder.png")
save(path, fig; px_per_unit = 1.2)
@printf("saved cylinder.png, %d KB\n", filesize(path) ÷ 1000)
