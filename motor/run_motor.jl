# Validation of the block on a slotted machine: finite element rotor and stator joined by the
# spectral block, by a moving band and by a sliding band as in FEMM. Writes
# motor/results/motor.json, which plot.jl reads.
include("motor.jl")
using JSON3, Test
BLAS.set_num_threads(4)

const deg = π / 180
const pitch = 30.0                 # slot pitch and cogging period, degrees
const load_density = 6.0e6         # peak current density over the whole slot, A/m²
results = Dict{String, Any}()
relative_rms(a, b) = norm(a .- b) / norm(b)
loaded(model) = α -> slot_currents(model.machine, load_density, α)
half_orders(model) = length(model.rotor) ÷ (2 * model.degree)     # half the elements of the coarser circle
build(kind, model; orders = half_orders(model)) = kind == "block" ? SpectralGap(model, orders) : kind == "moving" ? MovingBand(model) : SlidingBand(model)

println("== 1. Virtual work of the whole linear machine")
none = zeros(12)
let model = motor_model()
    fixed = slot_currents(model.machine, load_density, 0.0)      # currents held while α varies
    c = condense(model, [(none, 1.0), (fixed, 0.0)])
    s = build("block", model)
    weights = [1.0, 1.0]
    # Π = min(energy - load) = -load'u/2 plus a constant, and T = -dΠ/dα.
    Π(α) = -dot(c.loads * weights, solve_position(c, s, α, weights)[circle_dofs(model)]) / 2
    for α in (0.07, 0.2, 0.31)
        T = torque(s, solve_position(c, s, α, weights), α)
        h = 1.0e-3
        difference = -(8 * (Π(α + h) - Π(α - h)) - (Π(α + 2h) - Π(α - 2h))) / 12h
        @printf("α = %.2f  torque %.8f  -dΠ/dα %.8f  relative difference %.1e\n", α, T, difference, abs(T / difference - 1))
        @test T ≈ difference rtol = 1.0e-7
    end
end

println("\n== 2. Mesh noise in the cogging torque, linear iron, steps of 0.05 degrees")
steps = 600
fine = (0:(steps - 1)) .* (pitch * deg / steps)
harmonic(T, j) = abs(2 / steps * sum(T .* cis.(-12 .* j .* fine)))        # of order 12 j in α
function noise(T)
    s = [harmonic(T, j) for j in 1:(steps ÷ 2 - 1)]
    high = findall(j -> 12j >= 240, eachindex(s))
    return norm(s[high]), 12 * high[argmax(s[high])]
end
results["fine_angles"] = collect(fine) ./ deg
reference_model = motor_model(; degree = 2)
fine_curve(c, method) = [torque(method, solve_position(c, method, α, [1.0]), α) for α in fine]
reference_fine = fine_curve(condense(reference_model, [(none, 1.0)]), build("block", reference_model; orders = 160))
results["fine_reference"] = reference_fine
@printf("quadratic elements, 160 orders: peak %.4f, amplitude of orders >= 240: %.1e\n", maximum(abs, reference_fine), noise(reference_fine)[1])
table = []
for (refine, layers) in ((1, 1), (2, 1), (1, 0), (2, 0))
    model = motor_model(; refine, gap_layers = layers)
    c = condense(model, [(none, 1.0)])
    complete = fine_curve(c, build("block", model; orders = 480))
    for M in (30, 40, 60, 80, 120, 160, 240, 480)
        M > 160refine && M < 480 && continue
        T = M == 480 ? complete : fine_curve(c, build("block", model; orders = M))
        push!(table, (; refine, layers, method = "block", orders = M, dofs = ndofs(model), truncation = relative_rms(T, complete), rms = relative_rms(T, reference_fine), noise = noise(T)[1], order = noise(T)[2]))
        M == half_orders(model) && (results["fine_block_$(refine)_$(layers)"] = T)
    end
    for kind in ("moving", "sliding")
        T = fine_curve(c, build(kind, model))
        results["fine_$(kind)_$(refine)_$(layers)"] = T
        push!(table, (; refine, layers, method = kind, orders = 0, dofs = ndofs(model), truncation = 0.0, rms = relative_rms(T, reference_fine), noise = noise(T)[1], order = noise(T)[2]))
    end
end
results["noise"] = table
println("refine layers  method orders   dofs  truncation  rms error  amplitude of orders >= 240 (largest at)")
for t in table
    @printf("%6d %6d %7s %6d %6d  %.1e     %.2e   %.1e N m/m (%d)\n", t...)
end

# One layer of elements at the circles: truncation falls until half the coarser node count, and
# up to there no mesh ripple appears.
for refine in (1, 2)
    kept = [t for t in table if t.refine == refine && t.layers == 1 && t.method == "block" && t.orders <= 80refine]
    @test issorted([t.truncation for t in kept]; rev = true) && last(kept).truncation < 0.02
    @test all(t -> t.noise < 1.0e-6, kept)
end

println("\n== 3. Saturating iron: cogging and loaded torque over one slot pitch")
angles = collect(range(0, pitch; length = 101)) .* deg
results["angles"] = angles ./ deg
# Two references that share nothing in the gap.
references = Dict{String, Any}()
for (name, kind, options) in (("block_q2", "block", (; refine = 2, degree = 2)), ("moving_l4", "moving", (; refine = 4)), ("sliding_l4", "sliding", (; refine = 4)), ("block_q1", "block", (; refine = 1, degree = 2)))
    model = motor_model(; iron = saturating, options...)
    method = build(kind, model; orders = kind == "block" ? 2 * half_orders(model) : 0)
    cogging = torque_curve(model, method, angles)
    load = torque_curve(model, method, angles; currents = loaded(model))
    B = radial_flux_density(method, solve_position(model, method, 7.5deg).u, 7.5deg, 0.0245, circle_angles(1440) .+ 1.0e-4)
    references[name] = (; dofs = ndofs(model), cogging = cogging.torques, load = load.torques, B)
    @printf("%-10s dofs %6d  peak cogging %.4f  loaded mean %.4f  ripple %.4f  peak iron B %.3f T  %.3f s per position\n", name, ndofs(model), maximum(abs, cogging.torques), mean(load.torques[1:(end - 1)]), maximum(load.torques) - minimum(load.torques), peak_iron_flux_density(model, load.u), median(load.seconds))
end
results["references"] = references
fineload, finecog = references["block_q2"].load, references["block_q2"].cogging
for name in ("moving_l4", "sliding_l4", "block_q1")
    r = references[name]
    @printf("%-10s against block_q2: cogging %.2e  loaded %.2e  air-gap Br %.2e (relative rms)\n", name, relative_rms(r.cogging, finecog), relative_rms(r.load, fineload), relative_rms(r.B, references["block_q2"].B))
end

runs = []
for refine in (1, 2), layers in (1, 0), kind in ("block", "moving", "sliding")
    layers == 0 && kind != "block" && continue
    model = motor_model(; iron = saturating, refine, gap_layers = layers)
    method = build(kind, model; orders = layers == 1 ? half_orders(model) : 3 * half_orders(model) ÷ 2)
    cogging = torque_curve(model, method, angles)
    load = torque_curve(model, method, angles; currents = loaded(model))
    B = radial_flux_density(method, solve_position(model, method, 7.5deg).u, 7.5deg, 0.0245, circle_angles(1440) .+ 1.0e-4)
    row = (;
        refine, layers, kind, orders = kind == "block" ? length(method.gap.orders) - 1 : 0, dofs = ndofs(model), cogging = cogging.torques, load = load.torques, B,
        cogging_error = relative_rms(cogging.torques, finecog), load_error = relative_rms(load.torques, fineload),
        B_error = relative_rms(B, references["block_q2"].B), seconds = median(load.seconds), iterations = mean(load.iterations), load.phases,
    )
    push!(runs, row)
    @printf(
        "refine %d layers %d %-7s orders %3d dofs %6d | rms error cogging %.2e loaded %.2e Br %.2e | mean torque %.3f ripple %.3f | %.4f s per position, %.1f iterations, assembly %.4f gap %.4f solve %.4f\n",
        refine, layers, kind, row.orders, row.dofs, row.cogging_error, row.load_error, row.B_error, mean(load.torques[1:(end - 1)]), maximum(load.torques) - minimum(load.torques),
        row.seconds, row.iterations, load.phases...
    )
end
results["runs"] = runs

println("\n== 4. Time per rotor position, linear iron, cogging")
linear = []
for refine in (1, 2)
    model = motor_model(; refine)
    preparation = @elapsed c = condense(model, [(none, 1.0)])
    for kind in ("block", "moving", "sliding")
        method = build(kind, model)
        full = median(torque_curve(model, method, angles).seconds)
        condensed = median([@elapsed(torque(method, solve_position(c, method, α, [1.0]), α)) for α in angles])
        push!(linear, (; refine, kind, dofs = ndofs(model), circles = length(circle_dofs(model)), full, condensed, preparation))
        @printf("refine %d %-7s dofs %6d, on circles %4d: full system %.4f s, condensed %.4f s after %.2f s once\n", refine, kind, ndofs(model), length(circle_dofs(model)), full, condensed, preparation)
    end
end
results["linear"] = linear

println("\n== 5. One factorisation of the tangent matrix, linear iron: dense gap block or modal unknowns")
sizes = []
for refine in (1, 2)
    model = motor_model(; refine)
    K, load = allocate_matrix(model.dh, model.ch), zeros(ndofs(model))
    assemble_bodies!(K, load, model, zeros(ndofs(model)), none)
    n, α = ndofs(model), 0.1
    function report(name, A, factorise, exact)
        F = factorise(A)
        u = (F \ [-load; zeros(size(A, 1) - n)])[1:n]
        error_ = norm(u - exact) / norm(exact)
        seconds = median(@elapsed(factorise(A)) for _ in 1:9)
        filled = F isa SparseArrays.CHOLMOD.Factor ? nnz(F) : nnz(F.L) + nnz(F.U)
        push!(sizes, (; refine, name, unknowns = size(A, 1), entries = nnz(A), filled, seconds, error = error_))
        @printf("refine %d %-42s unknowns %6d entries %7d in factors %8d  %.4f s  difference %.1e\n", refine, name, size(A, 1), nnz(A), filled, seconds, error_)
        return error_
    end
    symmetric(f) = A -> f(Symmetric(A))
    for M in (40refine, 80refine)
        s = SpectralGap(model, M)
        dense = copy(add_gap!(s, gap_operator(s, α), K, zeros(n), zeros(n)))
        exact = cholesky(Symmetric(dense)) \ -load
        report("$M orders, dense block, Cholesky", dense, symmetric(cholesky), exact)
        report("$M orders, dense block, LU", dense, lu, exact)
        @test report("$M orders, fluxes, LDLt", flux_system(s, K, α), symmetric(ldlt), exact) < 1.0e-10
        @test report("$M orders, fluxes, LU", flux_system(s, K, α), lu, exact) < 1.0e-10
        both = amplitude_flux_system(s, K, α)
        report("$M orders, amplitudes and fluxes, LU", both, lu, exact)
        k = (n + 1):size(both, 1)
        @test K - both[1:n, k] * (Matrix(both[k, k]) \ Matrix(both[k, 1:n])) ≈ dense rtol = 1.0e-12
    end
    for (name, method) in (("moving band", MovingBand(model)), ("sliding band", SlidingBand(model)))
        A = K + gap_operator(method, α)
        report("$name, Cholesky", A, symmetric(cholesky), cholesky(Symmetric(A)) \ -load)
        report("$name, LU", A, lu, cholesky(Symmetric(A)) \ -load)
    end
end
results["factorisations"] = sizes
open(io -> JSON3.write(io, results), joinpath(@__DIR__, "results", "motor.json"), "w")
println("load average at the end: ", Sys.loadavg())
