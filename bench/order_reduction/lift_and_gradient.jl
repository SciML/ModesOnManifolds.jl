# Wall value varying in time: as it is, with the wall value lifted, and with a gradient term.
include("common.jl")

for (name, p) in (("BallPlan deg 40", plan(BallDomain(6; degree = 40))), ("B^4 deg 40", plan(HyperballDomain(4, 6; degree = 40))))
    d = ndims(quadrature_weights(p)); x = cartesian_nodes(p); r = nodes(p)[d]; r² = r .^ 2 .* one.(x[1])
    println(name)
    # w = (1 - r²)(0.6 + 0.4 r² + 0.5 x1): Δw is not harmonic, so the lifted solution v is not zero
    # Δ[(1-r²)(0.6+0.4r²)] = Δ[0.6 - 0.2 r² - 0.4 r⁴]
    w = (1 .- r²) .* (0.6 .+ 0.4 .* r² .+ 0.5 .* x[1])
    Δw = -0.4d .- 1.6 * (d + 2) .* r² .- (d + 2) .* x[1]
    println("  check Δw: ", maximum(abs, solve_poisson(p, Δw .* one.(r²)) .- w))
    ex(t) = cos(t) .* w
    src(t) = (e = ex(t); .-sin(t) .* w .- κ .* cos(t) .* Δw .- e .+ e .^ 3)
    P = problem(p, κ, (dU, U, c, q, t) -> dU[1] .= U[1] .- U[1] .^ 3 .+ src(t))
    report("A trace varies", P, ex)
    Hg = harmonic_extension(p, -κ .* copy(selectdim(Δw, d, size(Δw, d)))); z = solve_poisson(p, .-Hg ./ κ)
    println("  size of v = u - z: ", maximum(abs, w .- z))
    PL = problem(p, κ, (dU, U, c, q, t) -> (u = U[1] .+ cos(t) .* z; dU[1] .= u .- u .^ 3 .+ src(t) .- cos(t) .* Hg .+ sin(t) .* z))
    report("E lifted", PL, ex; z)
    # advection-like term c x·∇u = c r ∂r u, whose trace depends on the solution
    Dw = -0.4 .* r² .- 1.6 .* r² .^ 2 .+ 0.5 .* x[1] .- 1.5 .* r² .* x[1]
    adv(t) = (e = ex(t); .-sin(t) .* w .- κ .* cos(t) .* Δw .- 0.5 .* cos(t) .* Dw)
    rad(c) = r .* gradient(c.plan, c.a[1])[1]
    println("  check r∂r w: ", maximum(abs, r .* gradient(p, analyze(p, w))[1] .- Dw))
    PH = problem(p, κ, (dU, U, c, q, t) -> dU[1] .= 0.5 .* rad(c) .+ adv(t))
    report("H N contains 0.5 x·∇u", PH, ex)
end
