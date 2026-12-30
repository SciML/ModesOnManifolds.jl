# Why a Hall current J = ẑ × D in the conducting ball loses order with both schemes. Variants
# change one property at a time; autonomous ones are compared with a matrix exponential, those
# with a ramp with a fine step. Run: julia --project=lib/ModesOnManifoldsCore/test -t 4 bench/order_reduction/hall_current.jl [L]

using ModesOnManifoldsCore, LinearAlgebra, Printf
const M = ModesOnManifoldsCore
const SCHEMES = ("Cox–Matthews" => SpectralETDRK4(), "Krogstad" => SpectralETDRK4K())
const T = 3.0
const STEPS = (12, 24, 48, 96, 192, 384)

L = isempty(ARGS) ? 24 : parse(Int, ARGS[1])
p = CavityPlan(L; oversample = 3 // 2)
θ, φ, r = nodes(p)
electric(ctx) = to_grid(ctx.plan, ctx.a)[1:3]
function hall!(J, D, w)
    J[1] .= .-w .* sin.(θ) .* D[3]
    J[2] .= .-w .* cos.(θ) .* D[3]
    J[3] .= w .* (cos.(θ) .* D[2] .+ sin.(θ) .* D[1])
end
# J = ẑ (x·D) + x (ẑ·D): symmetric, with a tangential part on the wall like ẑ × D.
function symmetric!(J, D)
    J[1] .= r .* (2 .* cos.(θ) .* D[1] .- sin.(θ) .* D[2])
    J[2] .= .-r .* sin.(θ) .* D[1]
    J[3] .= 0
end
ramp(t) = sin(π * t / 2T)^8

damped(prob, ν) = SpectralProblem(p, 6; prob.nonlinear!, symbol = function (λ, ds, q)
    k = (p.electric_k, p.electric_k, p.magnetic_k, p.magnetic_k, p.electric_k, p.electric_k)
    S = prob.symbol(λ, ds, q)
    ntuple(i -> ntuple(j -> i == j ? S[i][j] .- ν .* k[i] .^ 2 : S[i][j], 6), 6)
end)

# The state has m = 1 only, and every variant keeps it: exact solution from the matrix of that block.
function exact(prob, u0)
    s = ETDStepper(prob, 1.0)
    A = M.linear_part(prob)
    index = [CartesianIndex(l, 2, n, i) for i in 1:5 for n in axes(u0, 3) for l in 2:(L + 1)]
    v, out = zero(u0), zero(u0)
    B = zeros(ComplexF64, length(index), length(index))
    for (c, I) in enumerate(index)
        fill!(v, 0); v[I] = 1
        M.nonlinear_term!(out, s, v, 0.0)
        M.addmul!(out, A, v)
        B[:, c] .= out[index]
    end
    u = zero(u0)
    u[index] .= exp(T .* B) * u0[index]
    return u
end

function run_to(prob, u0, n, alg)
    s, u = ETDStepper(prob, T / n; alg), copy(u0)
    foreach(k -> step!(s, u, (k - 1) * T / n), 1:n)
    return u
end

u0 = M.new_state(p, 6)
u0[2:4, 2, 1, [1, 4]] .= 1
weights = sqrt.(reshape((0:L) .* (1:(L + 1)), :, 1, 1, 1))
size_(u) = norm(weights .* u)
problem(f!) = maxwell_problem(p; current! = (J, ctx, q, t) -> f!(J, electric(ctx), t))
hall = problem((J, D, t) -> hall!(J, D, 1.0))
variants = (
    ("ẑ × D", hall, true),
    ("(1 - r²)² ẑ × D, zero on the wall", problem((J, D, t) -> hall!(J, D, (1 .- r .^ 2) .^ 2)), true),
    ("symmetric, tangential on the wall", problem((J, D, t) -> symmetric!(J, D)), true),
    ("ẑ × D, modes damped by k²/100", damped(hall, 0.01), true),
    ("ramp(t) ẑ × D, starts smoothly", problem((J, D, t) -> hall!(J, D, ramp(t))), false),
)
@printf("L = %d, k_max = %.1f, relative energy-norm errors for dt = %s\n", L, maximum(p.magnetic_k), join((@sprintf("%.4f", T / n) for n in STEPS), " "))
for (label, prob, autonomous) in variants
    reference = autonomous ? exact(prob, u0) : run_to(prob, u0, 3072, SpectralETDRK4K())
    for (scheme, alg) in SCHEMES
        e = [size_(run_to(prob, u0, n, alg) .- reference) / size_(reference) for n in STEPS]
        @printf("  %-36s %-12s %s | %s\n", label, scheme, join((@sprintf("%.1e", v) for v in e), " "), join((@sprintf("%.2f", o) for o in log2.(e[1:(end - 1)] ./ e[2:end])), " "))
    end
    flush(stdout)
end
run(`uptime`)
