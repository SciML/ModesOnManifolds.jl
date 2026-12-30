# Finite element rotor and stator joined by the block, against the closed-form field and torque
# of the slotless machine (Zhu, Howe & Chan 2002), and the same with the two bands.
include("motor.jl")

# Equations (15a), (15b), (17) of the paper, radial magnetisation, harmonic k = n p.
function zhu(k, Rr, Rm, Rs, μr, B, r)
    amplitude = B / μr * k / (k^2 - 1) * ((k - 1) + 2 * (Rr / Rm)^(k + 1) - (k + 1) * (Rr / Rm)^(2k)) /
        ((μr + 1) / μr * (1 - (Rr / Rs)^(2k)) - (μr - 1) / μr * ((Rm / Rs)^(2k) - (Rr / Rm)^(2k)))
    return amplitude * ((r / Rs)^(k - 1) * (Rm / Rs)^(k + 1) + (Rm / r)^(k + 1))
end

# Irons are boundaries with H_θ = 0. The current sits in a thin layer at the bore.
m = Machine(; r_core = 0.030, r_magnet = 0.040, r_bore = 0.048, pairs = 4, magnet_arc = 0.75)
layer, amplitude, α = 0.0002, 4.0e4 / 0.0002, 0.2137
sheet_material(m, r, θ) = r > m.r_bore - layer ? SLOT + mod1(ceil(Int, θ * 48 / 2π), 48) : AIR
# The paper fills the space between the magnets with unmagnetised magnet material.
function filled_rotor(m, r, θ)
    material = rotor_material(m, r, θ)
    return material == AIR && r < m.r_magnet ? BLANK : material
end
# The sheet is constant over each of 48 slots: its harmonic of order p has the factor sinc.
currents = [-amplitude * cos(m.pairs * (2π * (k - 1 / 2) / 48 - α)) for k in 1:48]
B1(r) = zhu(m.pairs, m.r_core, m.r_magnet, m.r_bore, m.μ_magnet, 2 * m.remanence * m.magnet_arc * sinc(m.magnet_arc / 2), r)
winding = sinc(m.pairs / 48)
harmonics = m.pairs .* (1:2:81)
Br(r, θ) = sum(zhu(k, m.r_core, m.r_magnet, m.r_bore, m.μ_magnet, 2 * m.remanence * m.magnet_arc * sinc(k / m.pairs * m.magnet_arc / 2), r) * cos(k * (θ - α)) for k in harmonics)

function run_slotless(refine, degree, kind)
    rotor = subdivide([m.r_core, m.r_magnet, 0.042], [6refine, 2refine])
    stator = subdivide([0.044, m.r_bore - layer, m.r_bore], [3refine, 1])
    model = Model(m, rotor, stator, 128refine, 144refine; degree, materials = (filled_rotor, sheet_material), fixed_outer = false)
    method = kind == :block ? SpectralGap(model, 72refine) : kind == :moving ? MovingBand(model) : SlidingBand(model)
    u = solve_position(model, method, α; currents, pin = 1).u
    magnets_only = solve_position(model, method, α; currents = 0 .* currents, pin = 1).u
    θ = 2π .* ((0:499) .+ 0.31) ./ 500
    exact = Br.(0.043, θ)
    return ndofs(model), norm(radial_flux_density(method, magnets_only, α, 0.043, θ) .- exact) / norm(exact), torque(method, u, α)
end

# Current layer as a sheet at its mean radius, with the field there; the error is O(layer²).
rc = m.r_bore - layer / 2
exact = rc * layer * amplitude * rc * B1(rc) * winding * π
println("closed-form torque $exact N m/m")
for (kind, degree) in ((:block, 1), (:block, 2), (:moving, 1), (:sliding, 1)), refine in (1, 2, 4)
    degree == 2 && refine == 4 && continue
    n, field, T = run_slotless(refine, degree, kind)
    @printf("%-7s degree %d refine %d dofs %6d  Br error %.2e  torque %.6f  error %.2e\n", kind, degree, refine, n, field, T, abs(T / exact - 1))
end
