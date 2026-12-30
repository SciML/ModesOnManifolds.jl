import FFTL, AbstractFFTs
using LinearAlgebra
root = dirname(Base.find_package("FFTL"))
for f in ("interface.jl", "real.jl")
    for (i, l) in enumerate(eachline(joinpath(root, f)))
        occursin(r"function plan_rfft|function plan_brfft|^plan_rfft|^plan_brfft|flags|num_threads|set_num_threads|timelimit", l) && println(f, ":", i, ": ", l)
    end
end
for kw in ((; flags = 0), (; num_threads = 1), (; threads = 1))
    try
        FFTL.plan_rfft(zeros(16); kw...); println("accepted ", kw)
    catch e
        println("rejected ", kw, ": ", first(sprint(showerror, e), 120))
    end
end
using Pkg
deps = Pkg.dependencies()
uuid = only(u for (u, p) in deps if p.name == "FFTL")
seen = Set{Base.UUID}()
walk(u) = u in seen || (push!(seen, u); foreach(walk, values(deps[u].dependencies)))
walk(uuid)
println("FFTL dependency tree: ", sort([deps[u].name * (deps[u].version === nothing ? "" : " " * string(deps[u].version)) for u in seen]))
println("JLLs: ", sort([deps[u].name for u in seen if endswith(deps[u].name, "_jll")]))
