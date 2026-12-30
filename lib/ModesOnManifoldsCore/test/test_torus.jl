using Test, ModesOnManifoldsCore, JLArrays, FFTW, LinearAlgebra, Random
JLArrays.allowscalar(false)

include("jlarray_fft_shim.jl")

maxmod(x) = maximum(abs, x)

const TORI = [
    ("1D", TorusDomain((3.0,), (32,)), (3,)),
    ("1D odd", TorusDomain((2π,), (27,)), (4,)),
    ("2D box", TorusDomain((2π, 1.5), (32, 24)), (3, -2)),
    ("2D hexagonal", TorusDomain([1.0 0.5; 0.0 sqrt(3) / 2], (32, 32)), (2, -5)),
    ("3D skewed", TorusDomain([1.0 0.2 0.1; 0.0 1.3 0.3; 0.0 0.0 0.9], (16, 12, 15)), (2, -3, 4)),
    ("4D skewed", TorusDomain([1.0 0.2 0.0 0.1; 0.0 1.3 0.3 0.0; 0.0 0.0 0.9 0.2; 0.3 0.0 0.0 1.1], (8, 9, 6, 10)), (2, -3, 1, 4)),
    ("5D", TorusDomain((2π, 1.0, 1.5, 2.0, 3.0), (8, 7, 6, 5, 6)), (1, -2, 2, 1, -1)),
    ("6D", TorusDomain(ntuple(i -> 1.0 + i / 10, 6), (6, 6, 6, 6, 6, 6)), (1, -1, 2, 1, -2, 1)),
    ("7D", TorusDomain(ntuple(_ -> 2π, 7), (4, 5, 4, 3, 4, 5, 4)), (1, -1, 1, 1, -1, 1, 1)),
]

# Per-mode definition of the multipliers, to check the broadcast-built tables.
function reference_tables(domain)
    n, d = domain.n, length(domain.n)
    dual = 2π * inv(domain.lattice)'
    modes = CartesianIndices(ntuple(i -> i == 1 ? n[1] ÷ 2 + 1 : n[i], d))
    freq(I, i) = I[i] - 1 <= n[i] ÷ 2 ? I[i] - 1 : I[i] - 1 - n[i]
    nyquist(I, i) = 2 * abs(freq(I, i)) == n[i]
    λ = map(modes) do I
        signs = Iterators.product(ntuple(i -> nyquist(I, i) ? (-1, 1) : (1,), d)...)
        -sum(s -> sum(abs2, dual * [s[i] * freq(I, i) for i in 1:d]), signs) / length(signs)
    end
    k = map(I -> dual * [nyquist(I, i) ? 0 : freq(I, i) for i in 1:d], modes)
    return λ, ntuple(j -> im .* getindex.(k, j), d)
end

allocations(f!::F, out, p, in) where {F} = (f!(out, p, in); @allocated f!(out, p, in))

@testset "torus $(nameof(ArrayType))" for ArrayType in (Array, JLArray)
    @testset "$name" for (name, domain, m) in TORI
        p = plan(domain, ArrayType)
        d = length(domain.n)
        rng = MersenneTwister(1)
        u = ArrayType(randn(rng, gridsize(p)))
        a = analyze(p, u)
        @test size(a) == coeffsize(p) == (domain.n[1] ÷ 2 + 1, domain.n[2:end]...)
        @test maxmod(synthesize(p, a) .- u) < 1e-10
        @test Array(u) == randn(MersenneTwister(1), gridsize(p))
        a_copy = Array(a)
        synthesize(p, a)
        @test Array(a) == a_copy

        # Multipliers must keep the half-spectrum that of a real field, Nyquist included.
        for symbol in (laplacian_eigenvalues(p), derivative_symbols(p)...)
            b = symbol .* a
            @test maxmod(analyze(p, synthesize(p, b)) .- b) < 1e-9 * maxmod(b)
        end

        λ, symbols = reference_tables(domain)
        @test maxmod(Array(laplacian_eigenvalues(p)) .- λ) < 1e-12 * maxmod(λ)
        @test all(j -> maxmod(Array(derivative_symbols(p)[j] .* one.(laplacian_eigenvalues(p))) .- symbols[j]) < 1e-12 * sqrt(maxmod(λ)), 1:d)
        @test all(j -> maxmod(im .* wavenumbers(p)[j] .- derivative_symbols(p)[j]) == 0, 1:d)

        full(x) = x .+ fill!(similar(u), 0)
        points = map(full, nodes(p))
        @test maxmod(evaluate(p, a, points...) .- synthesize(p, a)) < 1e-10

        k = 2π * (inv(domain.lattice)' * collect(m))
        phase = reduce((s, j) -> s .+ k[j] .* nodes(p)[j], 2:d; init = k[1] .* nodes(p)[1])
        wave = cos.(phase .+ 0.3)
        c = analyze(p, wave)
        @test maxmod(synthesize(p, laplacian(p, c)) .+ sum(abs2, k) .* wave) < 1e-10 * sum(abs2, k)
        g = gradient(p, c)
        @test length(g) == d
        for j in 1:d
            @test maxmod(g[j] .+ k[j] .* sin.(phase .+ 0.3)) < 1e-10 * norm(k)
        end
        @test maxmod(divergence(p, g) .- laplacian(p, c)) < 1e-10 * sum(abs2, k)
        v = ntuple(j -> j == 1 ? wave : zero(wave), d)
        @test maxmod(synthesize(p, divergence(p, v)) .+ k[1] .* sin.(phase .+ 0.3)) < 1e-10 * norm(k)

        @test integrate(p, fill!(similar(u), 1)) ≈ abs(det(domain.lattice))
        @test abs(integrate(p, wave)) < 1e-13 * max(10, abs(det(domain.lattice)))

        offset = map((x, j) -> x[1:min(end, 50)] .+ 0.01 * j, map(vec, points), ntuple(identity, d))
        exact = cos.(reduce((s, j) -> s .+ k[j] .* offset[j], 2:d; init = k[1] .* offset[1]) .+ 0.3)
        @test maxmod(evaluate(p, c, offset...) .- exact) < 1e-10
    end

    @testset "4D heat and Allen-Cahn" begin
        p = plan(TorusDomain(ntuple(_ -> 2π, 4), (8, 8, 8, 8)), ArrayType)
        x = nodes(p)
        u0 = 0.6 .* sin.(x[1]) .* cos.(x[2]) .+ 0.2 .* cos.(x[3] .+ x[4])
        @test size(u0) == (8, 8, 8, 8)
        heat = SpectralProblem(p, 1; symbol = (λ, ds, q) -> (0.3λ,))
        u = solve(heat, (u0,), (0.0, 0.5); dt = 0.5).u[end][1]
        exact = 0.6 * exp(-0.3) .* sin.(x[1]) .* cos.(x[2]) .+ 0.2 * exp(-0.3) .* cos.(x[3] .+ x[4])
        @test maxmod(u .- exact) < 1e-12

        reaction!(dU, U, ctx, q, t) = (dU[1] .= U[1] .- U[1] .^ 3)
        allen_cahn = SpectralProblem(p, 1; symbol = (λ, ds, q) -> (0.09λ,), nonlinear! = reaction!)
        at(dt) = solve(allen_cahn, (u0,), (0.0, 1.0); dt).u[end][1]
        reference = at(0.005)
        errors = [maxmod(at(dt) .- reference) for dt in (0.2, 0.1, 0.05)]
        orders = log2.(errors[1:end-1] ./ errors[2:end])
        @info "4D Allen-Cahn $ArrayType errors=$(repr(errors)) orders=$(repr(orders))"
        @test all(o -> abs(o - 4) < 0.4, orders)
    end

    @testset "Float32" begin
        p = plan(TorusDomain((2π, 2π), (32, 32)), ArrayType, Float32)
        u = ArrayType(randn(Float32, 32, 32))
        a = analyze(p, u)
        @test eltype(a) == ComplexF32 && eltype(synthesize(p, a)) == Float32
        @test eltype(laplacian_eigenvalues(p)) == Float32
        @test maxmod(synthesize(p, a) .- u) < 1e-4
    end

    @testset "oversample" begin
        p = plan(TorusDomain((2π,), (48,); oversample = 3 // 2), ArrayType)
        x = nodes(p)[1]
        low, high = cos.(15 .* x), cos.(16 .* x)
        @test maxmod(synthesize(p, analyze(p, low .+ high)) .- low) < 1e-12
    end

    @testset "Poisson" begin
        domain = TorusDomain([1.0 0.5; 0.0 sqrt(3) / 2], (48, 48))
        p = plan(domain, ArrayType)
        x, y = nodes(p)
        k = 2π * inv(domain.lattice)'
        phase(m) = (k*m)[1] .* x .+ (k*m)[2] .* y
        u = sin.(phase([1, 2])) .+ 0.5 .* cos.(phase([-3, 1]))
        f = -sum(abs2, k * [1, 2]) .* sin.(phase([1, 2])) .-
            0.5 * sum(abs2, k * [-3, 1]) .* cos.(phase([-3, 1]))
        @test maxmod(solve_poisson(p, f) .- u) < 1e-10
        shifted = @test_logs (:warn,) solve_poisson(p, f .+ 1)
        @test maxmod(shifted .- u) < 1e-10
    end
end

# Backends other than FFTL compose more than three dimensions on device arrays.
# `fft = AbstractFFTs` reaches the JLArray stand-in, which has no such limit.
@testset "composed FFT equals the single plan, d = $d" for d in 4:7
    n = ntuple(i -> 3 + i % 3, d)
    u = randn(MersenneTwister(d), n)
    domain = TorusDomain(ntuple(_ -> 2π, d), n)
    @test maxmod(Array(analyze(plan(domain, JLArray; fft = FFTW.AbstractFFTs), JLArray(u))) .- analyze(plan(domain), u)) < 1e-12
end

@testset "torus transforms allocate nothing" begin
    for (name, domain, _) in TORI
        p = plan(domain)
        u = randn(gridsize(p))
        a = analyze(p, u)
        @test allocations(analyze!, a, p, u) == 0
        @test allocations(synthesize!, u, p, a) == 0
    end
end
