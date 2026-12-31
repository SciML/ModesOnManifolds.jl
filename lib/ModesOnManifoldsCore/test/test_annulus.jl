module AnnulusTests

using Test, ModesOnManifoldsCore, LinearAlgebra, Random
using JLArrays: JLArrays, JLArray
JLArrays.allowscalar(false)

const ν0 = 1 / (4π * 1.0e-7)
relative(a, b) = norm(a .- b) / norm(b)

# Irregular, non-matching rings, given in a shuffled order as a mesh would.
function rings(rng, nr, ns)
    ring(n) = shuffle(rng, 2π .* ((0:(n - 1)) .+ 0.6 .* rand(rng, n)) ./ n)
    return ring(nr), ring(ns)
end

@testset "closed-form Dirichlet-to-Neumann map" begin
    r1, r2 = 0.8, 1.3
    for m in (0, 1, 3, 12)
        # u = r^m - c r^-m (or ln r) has known values and derivatives on both circles.
        u, du = m == 0 ? (log, r -> 1.0) : (r -> r^m - 0.3 / r^m, r -> m * (r^m + 0.3 / r^m))
        d, c = airgap_dtn(m, r1, r2)
        @test [d c; c d] * [u(r1), u(r2)] ≈ [-du(r1), du(r2)] rtol = 1.0e-12
        @test annulus_dtn(AnnulusDomain(m, 24; r1, r2), m) ≈ [d c; c d] rtol = 1.0e-10
    end
    @test all(isfinite, airgap_dtn(5000, 1.0, 1.02))
end

@testset "spectral annulus" begin
    d = AnnulusDomain(6, 24; r1 = 0.7, r2 = 1.6, h_inner = Inf, h_outer = 0)
    exact(r, θ) = (r^3 - 0.2 / r^3) * cos(3θ) + r^2 * exp(r / 2) * sin(2θ) + log(r)
    flux(r, θ) = 3 * (r^2 + 0.2 / r^4) * cos(3θ) + (2r + r^2 / 2) * exp(r / 2) * sin(2θ) + 1 / r
    source(r, θ) = (5 / 2 * r + r^2 / 4) * exp(r / 2) * sin(2θ)     # Δ of the second term
    for A in (Array, JLArray)
        p = plan(d, A)
        r, θ = nodes(p)
        f = source.(r, θ)
        u = solve_poisson(p, f, (; inner = vec(exact.(0.7, θ)), outer = vec(flux.(1.6, θ))))
        @test Array(u) ≈ Array(exact.(r, θ)) rtol = 1.0e-10
        a = analyze(p, exact.(r, θ))
        @test Array(analyze(p, synthesize(p, a))) ≈ Array(a) rtol = 1.0e-10
        @test integrate(p, r .* 0 .+ 1) ≈ π * (1.6^2 - 0.7^2) rtol = 1.0e-12
    end
    # Finite h on both walls, and a shift.
    h1, h2, shift = 0.7, 2.0, 1.3
    p = plan(AnnulusDomain(6, 24; r1 = 0.7, r2 = 1.6, h_inner = h1, h_outer = h2))
    r, θ = nodes(p)
    inner, outer = vec(h1 .* exact.(0.7, θ) .- flux.(0.7, θ)), vec(h2 .* exact.(1.6, θ) .+ flux.(1.6, θ))
    @test solve_poisson(p, source.(r, θ) .- shift .* exact.(r, θ), (; inner, outer); shift) ≈ exact.(r, θ) rtol = 1.0e-10
    # Insulated walls keep constants; the slowest mode with zero walls is a Bessel cross product.
    @test maximum(laplacian_eigenvalues(plan(AnnulusDomain(3, 12)))) == 0
    λ = laplacian_eigenvalues(plan(AnnulusDomain(0, 24; r1 = 1, r2 = 2, h_inner = Inf, h_outer = Inf)))
    @test sqrt(-maximum(λ)) ≈ 3.123030919595 rtol = 1.0e-9        # J0(x)Y0(2x) = J0(2x)Y0(x)
end

@testset "prescribed harmonics against the closed form" begin
    r1, r2, α = 0.05, 0.053, 0.37
    # A = Σ (a r^m + b r^-m) cos(mθ - δ), scaled to unit size at r2.
    modes = ((2, 1.0, 0.4, 0.3), (7, -0.5, 0.2, 1.1), (10, 0.2, 0.7, -0.6))
    A(r, θ) = sum(a * (r / r2)^m * cos(m * θ - δ) + b * (r1 / r)^m * sin(m * θ + δ) for (m, a, b, δ) in modes)
    Br(r, θ) = sum(m * (-a * (r / r2)^m * sin(m * θ - δ) + b * (r1 / r)^m * cos(m * θ + δ)) for (m, a, b, δ) in modes) / r
    Bθ(r, θ) = -sum(m * (a * (r / r2)^m * cos(m * θ - δ) - b * (r1 / r)^m * sin(m * θ + δ)) for (m, a, b, δ) in modes) / r
    points = range(0, 2π; length = 400)[1:(end - 1)]
    exact_torque = ν0 * r2^2 * sum(Br.(r2, points) .* Bθ.(r2, points)) * 2π / 399
    errors = map((120, 240)) do n
        θr, θs = 2π .* (0:(n - 1)) ./ n .+ 0.01, 2π .* (0:(n + 7)) ./ (n + 8)
        elements(k) = mod1.(permutedims([1:2:(k - 1) 3:2:(k + 1) 2:2:k]), k)     # end, end, middle
        gap = AirGap(θr, θs, r1, r2; orders = 40, rotor_elements = elements(n), stator_elements = elements(n + 8))
        ur, us = A.(r1, θr .+ α), A.(r2, θs)
        field = airgap_field(gap, ur, us, α, 0.0515, points)
        [relative(field.A, A.(0.0515, points)), relative(field.Br, Br.(0.0515, points)),
            relative(field.Bθ, Bθ.(0.0515, points)), abs(airgap_torque(gap, ur, us, α) / exact_torque - 1)]
    end
    @info "quadratic boundary elements, relative errors of A, Br, Bθ, torque" errors
    @test all(errors[2] .< 2.0e-3)
    @test all(errors[1] ./ errors[2] .> 7)      # at least third order
end

@testset "algebraic properties" begin
    rng = Xoshiro(1)
    θr, θs = rings(rng, 37, 52)
    r1, r2, α = 0.025, 0.0258, 0.2345
    # Far more orders than nodes: positive semidefinite without a stability limit.
    for orders in (8, 40, 400)
        gap = AirGap(θr, θs, r1, r2; orders)
        K = airgap_matrix(gap, α)
        @test K ≈ K' rtol = 1.0e-14
        @test norm(K * ones(89)) < 1.0e-11 * norm(K)
        @test minimum(eigvals(Symmetric(Matrix(K)))) > -1.0e-12 * opnorm(K)
        @test airgap_matrix(gap, α + 2π) ≈ K rtol = 1.0e-11
        @test airgap_matrix(AirGap(θr .+ 0.1, θs, r1, r2; orders), α - 0.1) ≈ K rtol = 1.0e-11

        ur, us = randn(rng, 37), randn(rng, 52)
        fr, fs = airgap_flux(gap, ur, us, α)
        @test [fr; fs] ≈ K * [ur; us] rtol = 1.0e-12
        operator = AirGapOperator(gap, α)
        @test size(operator) == size(K) && mul!(zeros(89), operator, [ur; us]) ≈ [fr; fs]
        @test AirGapOperator(gap, α; derivative = 1) * [ur; us] ≈ airgap_matrix(gap, α; derivative = 1) * [ur; us] rtol = 1.0e-12
        @test abs(sum(fr) + sum(fs)) < 1.0e-12 * (norm(fr, 1) + norm(fs, 1))
        @test airgap_energy(gap, ur, us, α) ≈ dot([ur; us], K * [ur; us]) / 2 rtol = 1.0e-12

        for n in 1:2
            dK = airgap_matrix(gap, α; derivative = n)
            h = 1.0e-3 / orders
            difference = (airgap_matrix(gap, α + h; derivative = n - 1) .- airgap_matrix(gap, α - h; derivative = n - 1)) ./ 2h
            @test difference ≈ dK rtol = 1.0e-5
            @test vcat(airgap_flux(gap, ur, us, α; derivative = n)...) ≈ dK * [ur; us] rtol = 1.0e-12
        end

        # Virtual work, and the Maxwell stress on circles at the edges and inside the gap.
        torque = airgap_torque(gap, ur, us, α)
        @test torque ≈ -dot([ur; us], airgap_matrix(gap, α; derivative = 1) * [ur; us]) / 2 rtol = 1.0e-11
        for r in (r1, 0.0252, 0.0254, r2)
            @test airgap_stress_torque(gap, ur, us, α, r) ≈ torque rtol = 1.0e-9
        end
        h = 1.0e-3 / orders
        slope = (airgap_torque(gap, ur, us, α + h) - airgap_torque(gap, ur, us, α - h)) / 2h
        @test airgap_torque(gap, ur, us, α; derivative = 1) ≈ slope rtol = 1.0e-4
    end

    # The reluctivity belongs to the block, so both torques scale with it.
    softer = AirGap(θr, θs, r1, r2; orders = 40, reluctivity = 3.0)
    @test airgap_stress_torque(softer, randn(Xoshiro(3), 37), randn(Xoshiro(4), 52), α, 0.0252) ≈
        airgap_torque(softer, randn(Xoshiro(3), 37), randn(Xoshiro(4), 52), α) rtol = 1.0e-9

    # The same torque from the stress integrated numerically from the field.
    gap = AirGap(θr, θs, r1, r2; orders = 40)
    ur, us = randn(rng, 37), randn(rng, 52)
    θ = 2π .* (0:199) ./ 200
    field = airgap_field(gap, ur, us, α, 0.0255, θ)
    @test ν0 * 0.0255^2 * sum(field.Br .* field.Bθ) * 2π / 200 ≈ airgap_torque(gap, ur, us, α) rtol = 1.0e-10

    # One mesh step of a uniform rotor ring is a renumbering of its nodes.
    uniform = AirGap(2π .* (0:35) ./ 36, θs, r1, r2; orders = 60)
    turned, still = airgap_matrix(uniform, 2π / 36), airgap_matrix(uniform, 0.0)
    order = [mod1.((1:36) .+ 1, 36); 37:88]
    @test turned ≈ still[order, order] rtol = 1.0e-11

    @test_throws ArgumentError AirGap([0.0, 1.0, 1.0, 3.0], θs, r1, r2; orders = 4)
    @test_throws ArgumentError AirGap(θr, θs, r2, r1; orders = 4)
end

@testset "sectors" begin
    r1, r2, α, S = 0.05, 0.052, 0.13, 4
    for antiperiodic in (false, true)
        θr, θs = (2π / S) .* ((0:8) .+ 0.2) ./ 9, (2π / S) .* (0:11) ./ 12
        ur, us = sin.(3 .* (0:8)), cos.(2 .* (0:11))
        sector = AirGap(θr, θs, r1, r2; orders = 50, sectors = S, antiperiodic)
        sign = antiperiodic ? -1 : 1
        expand(x, step) = reduce(vcat, [x .* (step == 0 ? sign^k : 1) .+ k * step for k in 0:(S - 1)])
        full = AirGap(expand(θr, 2π / S), expand(θs, 2π / S), r1, r2; orders = 50)
        fr, fs = airgap_flux(sector, ur, us, α)
        gr, gs = airgap_flux(full, expand(ur, 0), expand(us, 0), α)
        @test expand(fr, 0) ≈ gr rtol = 1.0e-11
        @test expand(fs, 0) ≈ gs rtol = 1.0e-11
        for quantity in (airgap_energy, airgap_torque)
            @test quantity(sector, ur, us, α) ≈ quantity(full, expand(ur, 0), expand(us, 0), α) rtol = 1.0e-11
        end
        @test airgap_stress_torque(sector, ur, us, α, 0.051) ≈ airgap_torque(sector, ur, us, α) rtol = 1.0e-9
        θ = [0.1, 2.0, 5.0]
        @test airgap_field(sector, ur, us, α, 0.051, θ).Br ≈ airgap_field(full, expand(ur, 0), expand(us, 0), α, 0.051, θ).Br rtol = 1.0e-11
    end
end

@testset "batches of angles on another backend" begin
    rng = Xoshiro(2)
    θr, θs = rings(rng, 30, 41)
    host = AirGap(θr, θs, 0.05, 0.051; orders = 25)
    α = 2π .* rand(rng, 5)
    ur, us = randn(rng, 30, 5), randn(rng, 41, 5)
    for T in (Float64, Float32)
        gap = AirGap(θr, θs, 0.05, 0.051; orders = 25, ArrayType = JLArray, T)
        move(x) = JLArray(T.(x))
        rtol = T == Float64 ? 1.0e-12 : 1.0e-3
        for derivative in 0:1
            fr, fs = airgap_flux(gap, move(ur), move(us), move(α); derivative)
            @test fr isa JLArray{T}
            for k in 1:5
                gr, gs = airgap_flux(host, ur[:, k], us[:, k], α[k]; derivative)
                @test Array(fr)[:, k] ≈ gr rtol = rtol
                @test Array(fs)[:, k] ≈ gs rtol = rtol
            end
        end
        @test Array(airgap_torque(gap, move(ur), move(us), move(α))) ≈ [airgap_torque(host, ur[:, k], us[:, k], α[k]) for k in 1:5] rtol = rtol
        @test Array(airgap_matrix(gap, T(α[1]))) ≈ airgap_matrix(host, α[1]) rtol = rtol
    end
end

@testset "trace matrices" begin
    # Fourier coefficients of a hat function in closed form.
    n, M = 24, 70
    θ, h = 2π .* (0:(n - 1)) ./ n .+ 0.05, 2π / n
    orders = airgap_orders(M)
    hat(m) = m == 0 ? h / sqrt(2π) : h * sinc(m * h / 2π)^2 / sqrt(π)
    exact = [hat.(orders) .* cos.(orders .* θ'); hat.(orders) .* sin.(orders .* θ')]
    @test circle_trace(θ, orders) ≈ exact rtol = 1.0e-13

    # The caller's quadrature: Gauss points on each element, linear shape functions.
    function rule(points)
        x, w = ModesOnManifoldsCore.gausslegendre(points)
        t, W = Float64[], zeros(points * n, n)
        for e in 1:n, q in 1:points
            push!(t, θ[e] + h * (x[q] + 1) / 2)
            W[length(t), [e, mod1(e + 1, n)]] .= w[q] * h / 2 .* ((1 - x[q]) / 2, (1 + x[q]) / 2)
        end
        return t, W
    end
    half = airgap_orders(n ÷ 2)
    error_(points) = norm(circle_trace(rule(points)..., half) .- circle_trace(θ, half)) / norm(circle_trace(θ, half))
    errors = error_.(1:6)
    @info "relative error of the trace matrix for 1 to 6 Gauss points per element, orders up to n/2" errors
    @test issorted(errors; rev = true) && errors[1] > 0.05 && errors[4] < 1.0e-4 && errors[6] < 1.0e-8

    # A cell-centre rule is wrong, and the balance of fluxes does not show it.
    poor = AirGap(circle_trace(rule(1)..., half), circle_trace(rule(1)..., half), half, 1.0, 1.05; reluctivity = 1.0)
    good = AirGap(θ, θ, 1.0, 1.05; orders = n ÷ 2, reluctivity = 1.0)
    ur, us = cos.(5 .* θ), sin.(5 .* θ)
    fr, fs = airgap_flux(poor, ur, us, 0.1)
    @test abs(sum(fr) + sum(fs)) < 1.0e-12 * norm(fr, 1)
    @test abs(airgap_torque(poor, ur, us, 0.1) / airgap_torque(good, ur, us, 0.1) - 1) > 0.1
end

@testset "exported arrays reproduce the block, and two current sheets in empty space" begin
    # Sheets K cos(pθ) on the rotor circle and K cos(pθ - δ) on the stator circle, vacuum
    # everywhere. The torque has a closed form; the bodies are the known maps of empty space.
    μ0, r1, r2, p, δ = 1 / ν0, 0.050, 0.052, 3, 0.6
    K_rotor, K_stator, α = 3.0e4, 2.0e4, 0.1234
    exact = π / 2 * μ0 * K_rotor * K_stator * r2^2 * (r1 / r2)^(p + 1) * sin(δ - p * α)
    errors = map((90, 180)) do n
        θr, θs = 2π .* ((0:(n - 1)) .+ 0.3 .* sin.(1:n)) ./ n, 2π .* (0:(n + 29)) ./ (n + 30)
        gap = AirGap(θr, θs, r1, r2; orders = 45)
        ports = airgap_ports(gap)
        @test all(x -> x isa Array{Float64}, (ports.B_rotor, ports.B_stator, ports.g_self, ports.g_mutual))
        body(θ) = (B = circle_trace(θ, 0:400); B' * (repeat((0:400) .* ν0, 2) .* B))
        load(θ, r, K, phase) = sqrt(π) * r * K .* (circle_trace(θ, [p])' * [cos(phase), sin(phase)])
        K = airgap_matrix(gap, α) .+ [body(θr) zeros(n, n + 30); zeros(n + 30, n) body(θs)]
        u = (K .+ tr(K) / size(K, 1)^2) \ [load(θr, r1, K_rotor, 0.0); load(θs, r2, K_stator, δ)]
        ur, us = u[1:n], u[(n + 1):end]

        # The equations of the docstring, written out with real arrays only.
        m, C, S = ports.orders, eachindex(ports.orders), length(ports.orders) .+ eachindex(ports.orders)
        qr, qs, c, s = ports.B_rotor * ur, ports.B_stator * us, cos.(ports.orders .* α), sin.(ports.orders .* α)
        a, b = c .* qr[C] .- s .* qr[S], s .* qr[C] .+ c .* qr[S]
        hs = [ports.g_self .* qs[C] .+ ports.g_mutual .* a; ports.g_self .* qs[S] .+ ports.g_mutual .* b]
        hr = [
            ports.g_self .* qr[C] .+ ports.g_mutual .* (c .* qs[C] .+ s .* qs[S])
            ports.g_self .* qr[S] .+ ports.g_mutual .* (c .* qs[S] .- s .* qs[C])
        ]
        fr, fs = airgap_flux(gap, ur, us, α)
        @test ports.B_rotor' * hr ≈ fr rtol = 1.0e-9
        @test ports.B_stator' * hs ≈ fs rtol = 1.0e-9
        # The inverse relation for m > 0, turned into the stator frame.
        k = 2:length(m)
        inverse(own, other) = (ports.g_self[k] .* own .- ports.g_mutual[k] .* other) ./ (ports.reluctivity .* m[k]) .^ 2
        hr_turned = [c .* hr[C] .- s .* hr[S] s .* hr[C] .+ c .* hr[S]]
        @test inverse(hs[C][k], hr_turned[k, 1]) ≈ qs[C][k] rtol = 1.0e-9
        @test inverse(hr_turned[k, 2], hs[S][k]) ≈ b[k] rtol = 1.0e-9
        @test hs[1] ≈ -hr[1] rtol = 1.0e-9
        torque = ports.sectors * sum(m .* ports.g_mutual .* (qs[C] .* b .- qs[S] .* a))
        @test torque ≈ airgap_torque(gap, ur, us, α) rtol = 1.0e-11
        abs(torque / exact - 1)
    end
    @info "current sheets: closed-form torque and relative errors" exact errors
    @test errors[2] < 1.0e-4 && errors[1] / errors[2] > 3.5
end

@testset "hand-off example: one antiperiodic pole from the exported arrays" begin
    # One pole of four between meshes with 40 and 60 nodes per pole, assembled by hand from `airgap_ports`.
    S, n_r, n_s, r1, r2 = 4, 40, 60, 0.024 + 0.001 / 3, 0.025 - 0.001 / 3
    θr, θs = (2π / S) .* (0:(n_r - 1)) ./ n_r, (2π / S) .* (0:(n_s - 1)) ./ n_s
    gap = AirGap(θr, θs, r1, r2; orders = 80, sectors = S, antiperiodic = true)
    ports = airgap_ports(gap)
    function from_arrays(ur, us, α)
        C, S_ = eachindex(ports.orders), length(ports.orders) .+ eachindex(ports.orders)
        g, k, c, s = ports.g_self, ports.g_mutual, cos.(ports.orders .* α), sin.(ports.orders .* α)
        qr, qs = ports.B_rotor * ur, ports.B_stator * us
        a, b = c .* qr[C] .- s .* qr[S_], s .* qr[C] .+ c .* qr[S_]
        hs = [g .* qs[C] .+ k .* a; g .* qs[S_] .+ k .* b]
        hr = [g .* qr[C] .+ k .* (c .* qs[C] .+ s .* qs[S_]); g .* qr[S_] .+ k .* (c .* qs[S_] .- s .* qs[C])]
        return ports.B_rotor' * hr, ports.B_stator' * hs, ports.sectors * sum(ports.orders .* k .* (qs[C] .* b .- qs[S_] .* a))
    end
    rng = Xoshiro(3)
    ur, us = randn(rng, n_r), randn(rng, n_s)
    fr, fs, torque = from_arrays(ur, us, 0.37)
    @test fr ≈ airgap_flux(gap, ur, us, 0.37)[1] rtol = 1.0e-10
    @test fs ≈ airgap_flux(gap, ur, us, 0.37)[2] rtol = 1.0e-10
    @test torque ≈ airgap_torque(gap, ur, us, 0.37) rtol = 1.0e-10

    u_r, u_s, δ, α, m = 0.01, 0.012, 0.3, 0.1, 2
    fr, fs, torque = from_arrays(u_r .* cos.(m .* θr), u_s .* cos.(m .* θs .- δ), α)
    @test fr[1] ≈ -4450.1855 rtol = 1.0e-7
    @test fs[1] ≈ 2556.3001 rtol = 1.0e-7
    @test torque ≈ 4398.775 rtol = 1.0e-7
    @test π * ports.reluctivity * m^2 * u_r * u_s * sin(δ - m * α) / sinh(m * log(r2 / r1)) ≈ 4402.0425 rtol = 1.0e-7

    # The caller's quadrature on one sector: the repeated end node enters with a minus sign.
    x, w = ModesOnManifoldsCore.gausslegendre(12)
    h, t, W = 2π / S / n_r, Float64[], zeros(12n_r, n_r)
    for e in 1:n_r, q in 1:12
        push!(t, θr[e] + h * (x[q] + 1) / 2)
        W[length(t), e] += w[q] * h / 2 * (1 - x[q]) / 2
        W[length(t), mod1(e + 1, n_r)] += (e == n_r ? -1 : 1) * w[q] * h / 2 * (1 + x[q]) / 2
    end
    @test circle_trace(t, W, ports.orders; sectors = S) ≈ ports.B_rotor rtol = 1.0e-12
end

# Slotless machine with surface magnets between irons of infinite permeability: Zhu, Howe &
# Chan, IEEE Trans. Magn. 38(1), 229-238 (2002), equations (15a), (15b) and (17), for radial
# magnetisation and n p != 1.
function zhu_harmonic(k, Rr, Rm, Rs, μr, Bremanent, r)
    A3 = k
    amplitude = Bremanent / μr * k / (k^2 - 1) *
        ((A3 - 1) + 2 * (Rr / Rm)^(k + 1) - (A3 + 1) * (Rr / Rm)^(2k)) /
        ((μr + 1) / μr * (1 - (Rr / Rs)^(2k)) - (μr - 1) / μr * ((Rm / Rs)^(2k) - (Rr / Rm)^(2k)))
    fr = (r / Rs)^(k - 1) * (Rm / Rs)^(k + 1) + (Rm / r)^(k + 1)
    fθ = -(r / Rs)^(k - 1) * (Rm / Rs)^(k + 1) + (Rm / r)^(k + 1)
    return amplitude * fr, amplitude * fθ
end

@testset "slotless surface-magnet machine" begin
    # The machine of section IV of the paper, pole arc 0.8. The magnet ring is a spectral
    # annulus with the magnetisation current as source; its Dirichlet-to-Neumann map, put on
    # the nodes of the inner circle, stands in for a finite element rotor.
    pairs, Rr, Rm, Rs, μr, Bremanent, arc = 4, 0.030, 0.040, 0.048, 1.05, 1.2, 0.8
    harmonics = pairs .* (1:2:9)
    remanence(k) = 2 * Bremanent * arc * sinpi(k / pairs * arc / 2) / (k / pairs * arc * π / 2)

    ring = AnnulusDomain(maximum(harmonics), 20; r1 = Rr, r2 = Rm, h_outer = Inf)
    p = plan(ring)
    r, θ = nodes(p)
    # Δu = -μr μ0 J, and J = -(1/μr μ0) (1/r) ∂θ(B_remanent).
    source = -sum(k .* remanence(k) .* sin.(k .* θ) ./ r for k in harmonics)
    ringfield = solve_poisson(p, source)
    # Load of a test function that is 1 on the magnet surface: from the identity ∮ r ∂u/∂n w = ∫ f w
    # with the harmonic w that is insulated at Rr.
    w(k) = @. ((r / Rr)^k + (Rr / r)^k) / ((Rm / Rr)^k + (Rr / Rm)^k)
    ringload(k) = -integrate(p, source .* w(k) .* sin.(k .* θ)) / π / (μr * 4π * 1.0e-7)
    function ring_stiffness(k)
        G = annulus_dtn(ring, k)
        return (G[2, 2] - G[1, 2]^2 / G[1, 1]) * ν0 / μr
    end

    sheet, δ, α = 4.0e4, 0.5, 0.21           # stator current sheet, A/m, at the bore
    function machine(n)
        θr, θs = 2π .* (0:(n - 1)) ./ n, 2π .* (0:(n + 9)) ./ (n + 10)
        gap = AirGap(θr, θs, Rm, Rs; orders = 60)
        all_orders = 0:(4n)
        B = circle_trace(θr, all_orders)
        stiffness = [k == 0 ? 0.0 : k <= ring.M ? ring_stiffness(k) : k * ν0 / μr for k in all_orders]
        Kr = B' * (repeat(stiffness, 2) .* B)
        load = zeros(length(all_orders) * 2)
        load[length(all_orders) .+ harmonics .+ 1] .= sqrt(π) .* ringload.(harmonics)
        Bs = circle_trace(θs, all_orders)
        current = zeros(length(all_orders) * 2)
        current[pairs + 1], current[length(all_orders) + pairs + 1] = sqrt(π) * Rs * sheet .* (cos(δ), sin(δ))
        K = airgap_matrix(gap, α)
        K[1:n, 1:n] .+= Kr
        rhs = [B' * load; Bs' * current]
        # Constants are in the kernel: fix the mean.
        u = (K .+ tr(K) / size(K, 1)^2) \ rhs
        return gap, u[1:n], u[(n + 1):end], (K, rhs, u)
    end

    points = range(0, 2π; length = 721)[1:(end - 1)]
    r0 = 0.0405
    open_circuit(f) = sum(zhu_harmonic(k, Rr, Rm, Rs, μr, remanence(k), r0)[f] .* (f == 1 ? cos : sin).(k .* (points .- α)) for k in harmonics)
    # Lorentz force: the sheet K ẑ feels K B_r θ̂ per area, and the rotor the reaction to it.
    # The magnets alone give no torque without slots, nor does the sheet alone.
    Bbore = zhu_harmonic(pairs, Rr, Rm, Rs, μr, remanence(pairs), Rs)[1]
    exact_torque = -Rs^2 * sheet * Bbore * π * cos(pairs * α - δ)

    errors = map((160, 320)) do n
        gap, ur, us, (K, rhs, u) = machine(n)
        @test norm(K * u .- rhs) < 1.0e-9 * norm(rhs)
        torque = airgap_torque(gap, ur, us, α)
        @test airgap_stress_torque(gap, ur, us, α, r0) ≈ torque rtol = 1.0e-9
        # The field of the magnets alone.
        n_all = length(rhs)
        magnets = (K .+ tr(K) / n_all^2) \ [rhs[1:n]; zeros(n_all - n)]
        field = airgap_field(gap, magnets[1:n], magnets[(n + 1):end], α, r0, points)
        [relative(field.Br, open_circuit(1)), relative(field.Bθ, open_circuit(2)), abs(torque / exact_torque - 1)]
    end
    @info "slotless machine, relative errors of Br, Bθ, torque" exact_torque errors
    @test all(errors[2] .< 5.0e-3)
    @test all(errors[1] ./ errors[2] .> 3.5)      # second order, linear boundary elements
end

end
