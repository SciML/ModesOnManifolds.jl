r = dirname(Base.find_package("FFTL"))
ext = joinpath(r, "..", "ext")
for f in ("FFTLGPUArraysExt.jl", "FFTLKernelAbstractionsExt.jl")
    println("=================== ", f); println(read(joinpath(ext, f), String))
end
println("=================== ka.jl (head)")
for (i, l) in enumerate(eachline(joinpath(r, "ka.jl")))
    (i <= 140 || occursin(r"^function|^struct|^mutable|region|error\(|throw|ndims|inplace|Atomix|workspace|synchronize", l)) && println(i, ": ", l)
end
println("=================== ka_real.jl")
for (i, l) in enumerate(eachline(joinpath(ext, "ka_real.jl")))
    occursin(r"^function|^struct|^mutable|region|error\(|throw|synchronize|buffer|work", l) && println(i, ": ", l)
end
