# Wall value varying in time, without and with a gradient term, on the cylinder and the solid torus.
include("common.jl")

R = 2.5
for (name, p) in (("Cylinder, fixed side, insulated ends", plan(CylinderDomain(2, 40, 20; height = 2.0, k_r = κ, h_side = Inf))), ("SolidTorus, fixed wall", plan(SolidTorusDomain(40, 2; major_radius = R, k_r = κ, h_side = Inf))))
    if p isa M.CylinderPlan
        r, z, θ = nodes(p); one_ = one.(r .+ z .+ θ)
        c = cos.(π .* z ./ 2)
        w = (1 .- r .^ 2) .* (0.6 .+ 0.3 .* c) .* one_
        Δw = (-4 .* (0.6 .+ 0.3 .* c) .- (1 .- r .^ 2) .* (π / 2)^2 .* 0.3 .* c) .* one_
    else
        r, θ, φ = nodes(p); one_ = one.(r .+ θ .+ φ); h = 1 .+ r .* cos.(θ) ./ R
        w = (1 .- r .^ 2) .* one_
        Δw = (-4 .- 2 .* r .* cos.(θ) ./ (R .* h)) .* one_
    end
    b = analyze(p, κ .* Δw); λ = laplacian_eigenvalues(p); b .= ifelse.(λ .== 0, 0, b ./ λ)
    println(name, "; check Δw: ", maximum(abs, synthesize(p, b) .- w))
    ex(t) = cos(t) .* w
    src(t) = (e = ex(t); .-sin(t) .* w .- κ .* cos(t) .* Δw .- e .+ e .^ 3)
    P = problem(p, 1, (dU, U, c, q, t) -> dU[1] .= U[1] .- U[1] .^ 3 .+ src(t))
    report("A trace varies", P, ex)
    x∇w = p isa M.CylinderPlan ? -2 .* r .^ 2 .* (0.6 .+ 0.3 .* c) .* one_ : -2 .* r .^ 2 .* one_
    println("  check r∂r w: ", maximum(abs, r .* gradient(p, analyze(p, w))[1] .- x∇w))
    P = problem(p, 1, (dU, U, c, q, t) -> dU[1] .= 0.5 .* r .* gradient(c.plan, c.a[1])[1] .- sin(t) .* w .- cos(t) .* (κ .* Δw .+ 0.5 .* x∇w))
    report("H N contains 0.5 r∂u/∂r", P, ex)
end
