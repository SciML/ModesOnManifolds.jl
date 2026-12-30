# The vector calculus tests on a GPU: every test set of test/test_vector.jl that is written
# for an array type, with CuArray in place of (Array, JLArray). The other test sets are for
# the host and are left out.
# Check `nvidia-smi` first and choose a free GPU with CUDA_VISIBLE_DEVICES.
#   julia --project=bench -t 4 bench/gpu_vector_tests.jl

using CUDA
CUDA.allowscalar(false)
println(CUDA.name(CUDA.device()), ", free ", round(CUDA.free_memory() / 2^30; digits = 1), " GiB")
CUDA.free_memory() > 0.99 * CUDA.total_memory() || error("another process is using this GPU")

const FILE = joinpath(@__DIR__, "..", "lib", "ModesOnManifoldsCore", "test", "test_vector.jl")
const SELECTED = String[]

on_gpu(x) = x
function on_gpu(x::Expr)
    x.head === :module && return Expr(:module, x.args[1:2]..., Expr(:block, :(using CUDA: CuArray), on_gpu(x.args[3]).args...))
    is_testset(e) = e isa Expr && e.head === :macrocall && e.args[1] === Symbol("@testset")
    x.head in (:block, :toplevel) || return x
    kept = filter(e -> !is_testset(e) || occursin("(Array, JLArray)", string(e.args[end].args[1])), x.args)
    return Expr(x.head, map(kept) do e
        is_testset(e) || return on_gpu(e)
        push!(SELECTED, string(e.args[3]))
        loop = e.args[end]                      # for ArrayType in (Array, JLArray)
        return Expr(:macrocall, e.args[1:end-1]..., Expr(:for, :(ArrayType = (CuArray,)), loop.args[2]))
    end...)
end

include(on_gpu, FILE)
println(length(SELECTED), " test sets ran on CuArray")
length(SELECTED) >= 12 || error("test/test_vector.jl has changed: expected at least 12 test sets over (Array, JLArray)")
