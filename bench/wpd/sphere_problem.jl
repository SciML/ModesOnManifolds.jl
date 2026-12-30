# Manufactured Allen-Cahn on the unit sphere, u_t = ε² Δu + u - u³ + S, the case of
# bench/compare_sphere.jl: a front whose position oscillates.
include(joinpath(@__DIR__, "..", "compare", "cases.jl"))
const SPHERE = (name = "allencahn_sphere", T = 2.0, ν = AC_EPS^2)
sphere_exact(p) = ac_mms(p, SPHERE.T)
