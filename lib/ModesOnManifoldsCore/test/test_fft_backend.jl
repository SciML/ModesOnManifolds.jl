using Test, ModesOnManifoldsCore, JLArrays, FFTW, LinearAlgebra, Random

# FFTL is a dependency and the default on every array type. The other test files
# load FFTW, so the first part runs in a process without it.
const FFTL_ONLY = raw"""
using ModesOnManifoldsCore, JLArrays
JLArrays.allowscalar(false)

for domain in (TorusDomain((2π, 2π), (8, 6)), TorusDomain(ntuple(_ -> 2π, 4), (4, 4, 4, 4)),
        SphereDomain(7), CylinderDomain(2, 4, 4)), ArrayType in (Array, JLArray)
    p = plan(domain, ArrayType)
    u = synthesize(p, analyze(p, ArrayType(randn(gridsize(p)))))
    error = maximum(abs, Array(synthesize(p, analyze(p, u))) .- Array(u))
    println(error < 1e-10 ? "ok" : "$(typeof(domain)) $ArrayType: $error")
end
println([id.name for id in keys(Base.loaded_modules) if occursin(r"FFTW|MKL", id.name)])
"""

@testset "no other FFT library needed" begin
    project = dirname(Base.active_project())
    output = readlines(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $FFTL_ONLY`)
    @test output == [fill("ok", 8); "String[]"]
end

@testset "fft = FFTW agrees with the default: $(typeof(domain))" for domain in (
        TorusDomain((2π, 2π), (16, 12)), TorusDomain(ntuple(_ -> 2π, 4), (4, 6, 4, 5)),
        SphereDomain(15), CylinderDomain(2, 6, 6))
    default, fftw = plan(domain), plan(domain; fft = FFTW)
    u = randn(Xoshiro(1), gridsize(default))
    a = analyze(default, u)
    @test a ≈ analyze(fftw, u)
    @test synthesize(default, a) ≈ synthesize(fftw, a)
end
