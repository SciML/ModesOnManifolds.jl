# `test/test_sphere.jl --cuda` runs the suite on CuArray instead (bench environment).
include(joinpath(@__DIR__, "jlarray_fft_shim.jl"))

module SphereTests

using Test, Random, ModesOnManifolds, FFTW, JLArrays

JLArrays.allowscalar(false)

const USE_CUDA = "--cuda" in ARGS
USE_CUDA && @eval using CUDA
USE_CUDA && CUDA.allowscalar(false)

host(x) = Array(x)
maxabs(x) = maximum(abs, host(x))

function random_coefficients(L; seed = 1, T = Float64)
    rng = Xoshiro(seed)
    a = randn(rng, Complex{T}, L + 1, L + 1) .* [l >= m for l in 0:L, m in 0:L]
    a[:, 1] .= real.(a[:, 1])
    return a
end

function unit_coefficient(L, l, m, value = 1)
    a = zeros(ComplexF64, L + 1, L + 1)
    a[l + 1, m + 1] = value
    return a
end

# ∫ x^i y^j z^k over the unit sphere
function monomial_integral(i, j, k)
    any(isodd, (i, j, k)) && return 0.0
    ff(n) = prod(n:-2:1; init = 1.0)
    return 4π * ff(i - 1) * ff(j - 1) * ff(k - 1) / ff(i + j + k + 1)
end

function suite(AT, kernels)
    make(L; oversample = 1, T = Float64) = plan(SphereDomain(L; oversample), AT, T; kernels)

    @testset "round trip L = $L" for L in (0, 1, 2, 16, 64)
        p = make(L)
        a = AT(random_coefficients(L))
        u = synthesize(p, a)
        @test u isa AT{Float64, 2}
        b = analyze(p, u)
        @test maxabs(b - a) < 1.0e-10
        @test maxabs(synthesize(p, b) - u) < 1.0e-10
        @test synthesize(p, a) == u          # scratch buffers carry no state over
    end

    @testset "closed forms" begin
        L = 4
        p = make(L)
        x, y, z = cartesian_nodes(p)
        check(u, expected) = @test maxabs(analyze(p, u) - AT(expected)) < 1.0e-13
        check(one.(z), unit_coefficient(L, 0, 0, sqrt(4π)))
        check(z, unit_coefficient(L, 1, 0, sqrt(4π / 3)))
        check(x, unit_coefficient(L, 1, 1, -sqrt(2π / 3)))     # Condon-Shortley sign
        check(y, unit_coefficient(L, 1, 1, sqrt(2π / 3) * im))
        check(x .* y, unit_coefficient(L, 2, 2, -im / (4 * sqrt(15 / 32π))))
        check(x .* z, unit_coefficient(L, 2, 1, -1 / (2 * sqrt(15 / 8π))))
    end

    @testset "orthonormality and eigenfunctions" begin
        L = 8
        p = make(L)
        w = host(quadrature_weights(p))
        fields, norms, λ = Matrix{Float64}[], Float64[], Float64[]
        eigen_error = divgrad_error = 0.0
        for m in 0:L, l in m:L, value in (m == 0 ? (1,) : (1, im))
            a = AT(unit_coefficient(L, l, m, value))
            u = synthesize(p, a)
            push!(fields, host(u))
            push!(norms, m == 0 ? 1 : 2)
            push!(λ, -l * (l + 1))
            eigen_error = max(eigen_error, maxabs(synthesize(p, laplacian(p, analyze(p, u))) .+ l * (l + 1) .* u))
            divgrad_error = max(divgrad_error, maxabs(divergence(p, gradient(p, a)) .+ l * (l + 1) .* a))
        end
        gram = [sum(w .* f .* g) for f in fields, g in fields]
        @test length(fields) == (L + 1)^2
        @test maximum(abs, gram - [i == j ? norms[i] : 0.0 for i in eachindex(norms), j in eachindex(norms)]) < 1.0e-10
        @test eigen_error < 1.0e-10
        @test divgrad_error < 1.0e-10
        @test host(laplacian_eigenvalues(p)) == [l >= m ? -l * (l + 1) : 0 for l in 0:L, m in 0:L]
        @test host(derivative_symbols(p).∂φ) == [l >= m ? im * m : 0 for l in 0:L, m in 0:L]
    end

    @testset "quadrature, L = $L, oversample = $q" for (L, q) in ((4, 1), (4, 2), (7, 3 // 2))
        p = make(L; oversample = q)
        x, y, z = cartesian_nodes(p)
        @test integrate(p, one.(z)) ≈ 4π
        degree = Int(2q * L)
        err = maximum(
            abs(integrate(p, x .^ i .* y .^ j .* z .^ k) - monomial_integral(i, j, k))
                for i in 0:degree for j in 0:(degree - i) for k in 0:(degree - i - j)
        )
        @test err < 1.0e-12
    end

    @testset "gradient and divergence" begin
        L = 12
        p = make(L)
        θ, φ = nodes(p)
        x, y, z = cartesian_nodes(p)
        u = @. x * y + z^3 + x
        fx, fy, fz = y .+ 1, x, 3 .* z .^ 2
        vθ = @. fx * cos(θ) * cos(φ) + fy * cos(θ) * sin(φ) - fz * sin(θ)
        vφ = @. -fx * sin(φ) + fy * cos(φ)
        gθ, gφ = gradient(p, analyze(p, u))
        @test maxabs(gθ - vθ) < 1.0e-9
        @test maxabs(gφ - vφ) < 1.0e-9
        # Δ(xy) = -6xy, Δ(z³) = -12 z³ + 6z, Δx = -2x
        Δu = @. -6 * x * y - 12 * z^3 + 6 * z - 2 * x
        @test maxabs(divergence(p, (vθ, vφ)) - analyze(p, Δu)) < 1.0e-9
        # rigid rotation about z is divergence free
        @test maxabs(divergence(p, (zero(z), sin.(θ) .* one.(φ)))) < 1.0e-12

        a = AT(random_coefficients(L))
        @test maxabs(divergence(p, gradient(p, a)) - laplacian(p, a)) < 1.0e-10
        b = AT(random_coefficients(64))
        q = make(64)
        @test maxabs(divergence(q, gradient(q, b)) - laplacian(q, b)) / maxabs(laplacian(q, b)) < 1.0e-12
    end

    @testset "evaluate" begin
        L = 32
        p = make(L)
        a = AT(random_coefficients(L))
        θ, φ = nodes(p)
        @test maxabs(evaluate(p, a, θ .+ 0 .* φ, φ .+ 0 .* θ) - synthesize(p, a)) < 1.0e-10
        x, y, z = cartesian_nodes(p)
        @test maxabs(evaluate(p, a, x, y, z) - synthesize(p, a)) < 1.0e-10

        # scattered points, poles included, against a closed form
        points = randn(Xoshiro(2), 3, 200)
        points ./= sqrt.(sum(abs2, points; dims = 1))
        points[:, 1] .= (0, 0, 1)
        points[:, 2] .= (0, 0, -1)
        px, py, pz = AT(points[1, :]), AT(points[2, :]), AT(points[3, :])
        f(x, y, z) = x * y + z^3 + x
        c = analyze(p, f.(x, y, z))
        @test maxabs(evaluate(p, c, px, py, pz) - f.(px, py, pz)) < 1.0e-12
    end

    @testset "dealiasing, degree $q" for q in (2, 3)
        L = 16
        p, fine = make(L; oversample = (q + 1) // 2), make(L; oversample = 5)
        a = AT(random_coefficients(L))
        exact = host(analyze(fine, synthesize(fine, a) .^ q))
        computed = host(analyze(p, synthesize(p, a) .^ q))
        @test maximum(abs, computed - exact) / maximum(abs, exact) < 1.0e-13
    end

    @testset "Float32" begin
        L = 64
        p = make(L; T = Float32)
        a = AT(random_coefficients(L; T = Float32))
        u = synthesize(p, a)
        @test eltype(u) === Float32
        b = analyze(p, u)
        @test eltype(b) === ComplexF32
        @test maxabs(b - a) < 1.0f-4
        @test eltype(first(gradient(p, a))) === Float32
        @test eltype(divergence(p, gradient(p, a))) === ComplexF32
        reference = synthesize(make(L), AT(ComplexF64.(host(a))))
        @test maxabs(u .- reference) / maxabs(reference) < 1.0e-6
        # Against nodes in Float64: rounding φ to Float32 alone moves a degree-L field more than this.
        θ, φ = nodes(make(L))
        @test maxabs(evaluate(p, a, θ .+ 0 .* φ, φ .+ 0 .* θ) - u) / maxabs(u) < 1.0f-5
    end
    return nothing
end

if !USE_CUDA

@testset "sphere: Array" begin
    suite(Array, :auto)
end

@testset "sphere: Array, generic kernels" begin
    suite(Array, :generic)
end

@testset "sphere: Array, KernelAbstractions kernels" begin
    suite(Array, :kernel)
end

@testset "sphere: JLArray" begin
    suite(JLArray, :auto)
end

@testset "sphere: JLArray, generic kernels" begin
    suite(JLArray, :generic)
end

@testset "sphere: large L" begin
    @testset "round trip L = 256" begin
        p = plan(SphereDomain(256))
        a = random_coefficients(256)
        u = synthesize(p, a)
        @test maxabs(analyze(p, u) - a) < 1.0e-10
        @test maxabs(synthesize(p, analyze(p, u)) - u) < 1.0e-10
    end
    @testset "round trip L = 1024" begin
        p = plan(SphereDomain(1024; oversample = 1))
        a = random_coefficients(1024)
        b = analyze(p, synthesize(p, a))
        err = maxabs(b - a)
        @info "L = 1024 round trip" err
        @test err < 1.0e-8
    end
end

# A function barrier so that `@allocated` sees only the transforms.
allocations(p, a, u) = (@allocated(analyze!(a, p, u)), @allocated(synthesize!(u, p, a)))

@testset "sphere: threading, views, allocations" begin
    L = 64
    serial = plan(SphereDomain(L); threaded = false)
    threaded = plan(SphereDomain(L); threaded = true)
    a = random_coefficients(L)
    u = synthesize(serial, a)
    @test synthesize(threaded, a) == u
    @test analyze(threaded, u) == analyze(serial, u)

    b, v = similar(a), copy(u)
    allocations(serial, b, v)
    @test allocations(serial, b, v) == (0, 0)
    allocations(threaded, b, v)
    @info "threaded allocations (analyze!, synthesize!), bytes" Threads.nthreads() allocations(threaded, b, v)

    big = plan(SphereDomain(256); threaded = false)
    c = random_coefficients(256)
    w = synthesize(big, c)
    d = similar(c)
    allocations(big, d, w)
    @test allocations(big, d, w) == (0, 0)

    fields = zeros(size(u)..., 2)
    states = zeros(ComplexF64, L + 1, L + 1, 2)
    states[:, :, 2] .= a
    synthesize!(view(fields, :, :, 2), serial, view(states, :, :, 2))
    @test fields[:, :, 2] == u
    analyze!(view(states, :, :, 1), serial, view(fields, :, :, 2))
    @test maxabs(states[:, :, 1] - a) < 1.0e-12

    @test_throws DimensionMismatch analyze!(b, serial, zeros(3, 3))
    @test_throws DimensionMismatch synthesize!(v, serial, zeros(ComplexF64, 3, 3))
end

else

    @info "CUDA device" CUDA.name(CUDA.device())

    @testset "sphere: CuArray" begin
        suite(CuArray, :auto)
    end

    @testset "sphere: CuArray, generic kernels" begin
        suite(CuArray, :generic)
    end

    @testset "sphere: CuArray, large L = $L" for (L, q, tol) in ((256, 1, 1.0e-10), (1024, 1, 1.0e-8))
        p = plan(SphereDomain(L; oversample = q), CuArray)
        a = CuArray(random_coefficients(L))
        u = synthesize(p, a)
        err = maxabs(analyze(p, u) - a)
        @info "CuArray round trip" L err
        @test err < tol
        host_plan = plan(SphereDomain(L; oversample = q))
        synthesis = maxabs(Array(u) - synthesize(host_plan, Array(a))) / maxabs(u)
    analysis = maxabs(Array(analyze(p, u)) - analyze(host_plan, Array(u))) / maxabs(a)
    gradients = maximum(maxabs(Array(g) - h) / maxabs(h) for (g, h) in zip(gradient(p, a), gradient(host_plan, Array(a))))
    @info "CuArray against CPU, relative max difference" L synthesis analysis gradients
    @test synthesis < 1.0e-12
    @test analysis < 1.0e-11
    @test gradients < 1.0e-10
    end

end

end
