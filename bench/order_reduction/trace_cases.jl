# Which explicit terms lose order: wall value varying in time, zero, constant in time.
include("common.jl")

function study(p, name)
    d = ndims(quadrature_weights(p)); x = cartesian_nodes(p); r² = nodes(p)[d] .^ 2 .* one.(x[1])
    profile(D) = 1 .- 2 * (D + 2) / (D + 4) .* r² .+ D / (D + 4) .* r² .^ 2
    Δprofile(D) = 4D * (D + 2) / (D + 4) .* (r² .- 1)
    A = ((1 .- r²) .* (0.6 .+ 0.5 .* x[1]), -2d * 0.6 .- (2d + 4) * 0.5 .* x[1])
    B = (0.6 .* profile(d) .+ 0.5 .* x[1] .* profile(d + 2), 0.6 .* Δprofile(d) .+ 0.5 .* x[1] .* Δprofile(d + 2))
    Nm = (0.3 .* r² .* (2 .- r²) .+ 0.25 .* (3 .- r²) .* x[1], 0.3 .* (4d .- 4 * (d + 2) .* r²) .- 0.25 * (2d + 4) .* x[1])
    null = (zero(r²), zero(r²))
    # u = w0 + cos(t) w1; reaction ρ(u - u³); source makes it exact
    function case(w0, w1, ρ)
        exact(t) = w0[1] .+ cos(t) .* w1[1]
        source(t) = (e = exact(t); .-sin(t) .* w1[1] .- κ .* (w0[2] .+ cos(t) .* w1[2]) .- ρ .* (e .- e .^ 3))
        function f!(dU, U, c, q, t)
            dU[1] .= ρ .* (U[1] .- U[1] .^ 3) .+ source(t)
        end
        return SpectralProblem(p, 1; symbol = (λ, ds, _) -> (κ .* λ,), nonlinear! = f!), exact
    end
    println(name, " coefs ", coeffsize(p), ", h λmax at n=128: ", round(κ / 128 * maximum(abs, laplacian_eigenvalues(p)); digits = 1))
    if isinf(p.domain.α)
        report("A trace varies in time", case(null, A, 1.0)...)
        report("B trace vanishes", case(null, B, 1.0)...)
        report("C trace nonzero, constant in time", case(A, B, 1.0)...)
        report("D trace varies, no reaction (N = source)", case(null, A, 0.0)...)
    else
        report("N normal derivative of trace varies", case(null, Nm, 1.0)...)
    end
end
study(plan(BallDomain(6; degree = 24)), "BallPlan Dirichlet degree 24")
study(plan(BallDomain(6; degree = 48)), "BallPlan Dirichlet degree 48")
study(plan(HyperballDomain(4, 6; degree = 48)), "B^4 Dirichlet degree 48")
study(plan(BallDomain(6; degree = 48, boundary = :neumann)), "BallPlan Neumann degree 48")
