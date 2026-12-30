# julia --project=test -t 4 examples/torus_examples.jl
using ModesOnManifolds
using FFTW  # any AbstractFFTs backend will do; FFTW is GPL, so it is not a dependency

p = plan(TorusDomain((2π, 2π), (64, 64)))
x, y = nodes(p)

# Heat: u_t = κΔu. Linear, so one step of any length is exact.
heat = SpectralProblem(p, 1; symbol = (λ, ds, κ) -> (κ * λ,), params = 0.1)
u0 = @. exp(cos(x) + sin(y))
u = solve(heat, (u0,), (0.0, 1.0); dt = 1.0).u[end][1]
println("heat:       max u ", maximum(u0), " -> ", maximum(u))

# Allen-Cahn: u_t = ε²Δu + u - u³.
allen_cahn = SpectralProblem(p, 1;
    symbol = (λ, ds, ε) -> (ε^2 * λ,),
    nonlinear! = (dU, U, ctx, ε, t) -> (dU[1] .= U[1] .- U[1] .^ 3),
    params = 0.1)
u = solve(allen_cahn, (0.1 .* sin.(2x) .* cos.(3y),), (0.0, 10.0); dt = 0.1).u[end][1]
println("Allen-Cahn: range ", extrema(u))

# Wave: u_t = v, v_t = c²Δu. A block symbol is written as a tuple of rows.
wave = SpectralProblem(p, 2; symbol = (λ, ds, c) -> ((0, 1), (c^2 * λ, 0)), params = 1.0)
u0 = @. exp(-8 * ((x - π)^2 + (y - π)^2))
u, v = solve(wave, (u0, zero(u0)), (0.0, 2.0); dt = 2.0).u[end]
println("wave:       max u ", maximum(u))

# Gray-Scott: two fields with their own diffusivities.
function reaction!(dU, (u, v), ctx, (; F, k), t)
    @. dU[1] = F * (1 - u) - u * v^2
    @. dU[2] = u * v^2 - (F + k) * v
end
square = plan(TorusDomain((128.0, 128.0), (128, 128)))
X, Y = nodes(square)
gray_scott = SpectralProblem(square, 2;
    symbol = (λ, ds, q) -> (q.Du * λ, q.Dv * λ), nonlinear! = reaction!,
    params = (Du = 0.16, Dv = 0.08, F = 0.035, k = 0.06))
patch = @. (abs(X - 64) < 6) & (abs(Y - 64) < 4)
u, v = solve(gray_scott, (1 .- 0.5 .* patch, 0.25 .* patch), (0.0, 4000.0); dt = 2.0).u[end]
println("Gray-Scott: range of v ", extrema(v))

# The same equations on a torus of any dimension; symbols are ds.∂x, ds.∂y, ds.∂z, ds.∂x4, ...
hyper = plan(TorusDomain(ntuple(_ -> 2π, 4), (16, 16, 16, 16)))
x = nodes(hyper)
allen_cahn = SpectralProblem(hyper, 1;
    symbol = (λ, ds, ε) -> (ε^2 * λ,),
    nonlinear! = (dU, U, ctx, ε, t) -> (dU[1] .= U[1] .- U[1] .^ 3),
    params = 0.3)
u = solve(allen_cahn, (0.5 .* sin.(x[1]) .* cos.(x[2] .+ x[3]) .* cos.(x[4]),), (0.0, 2.0); dt = 0.1).u[end][1]
println("4D Allen-Cahn: range ", extrema(u))

# Off-grid values of the spectral interpolant.
a = analyze(hyper, u)
println("4D value at (1, 2, 3, 4): ", evaluate(hyper, a, [1.0], [2.0], [3.0], [4.0])[1])
