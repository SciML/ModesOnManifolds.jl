# The generated `nonlinear!`: a tuple of steps, each one broadcast or transform
# on preallocated arrays.

struct FieldValue
    index::Int
end
struct Time end
struct ParameterValue
    index::Int
end

argument(a::FieldValue, U, t, q) = U[a.index]
argument(::Time, U, t, q) = t
argument(a::ParameterValue, U, t, q) = q[a.index]
argument(a::AbstractArray, U, t, q) = a

struct Kernel{F,A<:Tuple}
    f::F
    arguments::A
end

function (k::Kernel)(out, U, t, q)
    out .= k.f.(map(a -> argument(a, U, t, q), k.arguments)...)
    return out
end

# `symbols` maps each symbol that may occur in `expression` to what supplies it.
function Kernel(expression, symbols)
    v = number(expression)
    v === nothing || return Kernel(Returns(v), (Time(),))
    present = Symbolics.get_variables(expression)
    used = [s for s in symbols if any(q -> isequal(q, unwrap(s.first)), present)]
    f = Symbolics.build_function(expression, first.(used)...; expression = Val(false))
    return Kernel(drop_expr(f), Tuple(last.(used)))
end

coefficients(source::Int, ctx) = ctx.a[source]
coefficients(source::AbstractArray, ctx) = source

struct Multiply{M,W,G,S}       # dest = synthesis of multiplier .* coefficients
    multiplier::M
    work::W
    dest::G
    source::S
end
function run!(s::Multiply, dU, U, ctx, t, q)
    s.work .= s.multiplier .* coefficients(s.source, ctx)
    synthesize!(s.dest, ctx.plan, s.work)
    return nothing
end

struct Gradient{G<:Tuple,S}    # core `gradient` allocates its result
    dest::G
    source::S
end
function run!(s::Gradient, dU, U, ctx, t, q)
    foreach(copyto!, s.dest, gradient(ctx.plan, coefficients(s.source, ctx)))
    return nothing
end

struct WalledGradient{G<:Tuple}    # of a field whose wall value is given
    dest::G
    lift::G
    source::Int
end
function run!(s::WalledGradient, dU, U, ctx, t, q)
    foreach(copyto!, s.dest, gradient(ctx.plan, ctx.a[s.source]))
    wall_lift_gradient!(s.lift, ctx.plan, ctx.walls[s.source])
    foreach((v, w) -> v .+= w, s.dest, s.lift)
    return nothing
end

struct SurfaceGradient{G<:Tuple,S}
    dest::G
    source::S
end
function run!(s::SurfaceGradient, dU, U, ctx, t, q)
    foreach(copyto!, s.dest, surface_gradient(ctx.surface, coefficients(s.source, ctx)))
    return nothing
end

struct SurfaceLaplacian{G,S}
    dest::G
    source::S
end
function run!(s::SurfaceLaplacian, dU, U, ctx, t, q)
    s.dest .= surface_laplacian(ctx.surface, coefficients(s.source, ctx))
    return nothing
end

struct Intermediate{K,G,C}
    kernel::K
    grid::G
    spectrum::C
end
function run!(s::Intermediate, dU, U, ctx, t, q)
    s.kernel(s.grid, U, t, q)
    analyze!(s.spectrum, ctx.plan, s.grid)
    return nothing
end

struct WeakDivergence{K<:Tuple,G<:Tuple,D}
    kernels::K
    flux::G
    dest::D
end
function run!(s::WeakDivergence, dU, U, ctx, t, q)
    map((kernel, F) -> kernel(F, U, t, q), s.kernels, s.flux)
    synthesize!(s.dest, ctx.plan, divergence(ctx.plan, s.flux))
    return nothing
end

struct Output{K}
    index::Int
    kernel::K
end
run!(s::Output, dU, U, ctx, t, q) = (s.kernel(dU[s.index], U, t, q); nothing)

struct Pointwise{S<:Tuple}
    steps::S
end

# Arguments are spelled out: long varargs are not specialised on and would allocate.
run_all!(::Tuple{}, dU::D, U::G, ctx::C, t::T, q::Q) where {D,G,C,T,Q} = nothing
function run_all!(steps::Tuple, dU::D, U::G, ctx::C, t::T, q::Q) where {D,G,C,T,Q}
    run!(first(steps), dU, U, ctx, t, q)
    return run_all!(Base.tail(steps), dU, U, ctx, t, q)
end

(p::Pointwise)(dU, U, ctx, params, t) = run_all!(p.steps, dU, U, ctx, t, params)

# Fourier multiplier of an operator monomial, on the backend. Derived from
# `derivative_symbols` (zero at the Nyquist index) except for even powers on a
# rectangular torus, which must agree with `λ` there.
function multiplier(p, domain, m::Monomial)
    λ = laplacian_eigenvalues(p)
    out = copyto!(similar(λ, Complex{eltype(λ)}), complex.(λ) .^ m[1])
    symbols = values(derivative_symbols(p))
    length(m) == 1 + length(symbols) || throw(DimensionMismatch("monomial $m for $(length(symbols)) derivatives"))
    model = model_of(domain)
    for (j, s) in enumerate(symbols)
        n = m[j+1]
        n == 0 && continue
        if iseven(n) && model isa FlatTorus && LinearAlgebra.isdiag(model.lattice)
            k = wavenumbers(p; nyquist = true)[j]
            out .*= (.-k .^ 2) .^ (n ÷ 2)
        else
            out .*= s .^ n
        end
    end
    return out
end

parameter_symbols(c) = Pair{Num,Any}[Num(x) => ParameterValue(i) for (i, x) in enumerate(c.parameters)]

function build_pointwise(c::Compiler, p, domain, outputs, coordinate_arrays)
    λ = laplacian_eigenvalues(p)
    T = eltype(λ)
    grid() = fill!(similar(λ, T, gridsize(p)), 0)
    spectrum() = fill!(similar(λ, Complex{T}), 0)

    symbols = Pair{Num,Any}[Num(x) => a for (x, a) in zip(c.coordinates, coordinate_arrays)]
    c.time === nothing || push!(symbols, Num(c.time) => Time())
    append!(symbols, parameter_symbols(c))
    steps = Any[]
    spectra = Pair{Auxiliary,Any}[]
    gradients = Dict{Any,Any}()

    function source_of(s)
        s isa Int && return s
        k = findfirst(x -> x.first == s, spectra)
        k === nothing || return spectra[k].second
        step = Intermediate(Kernel(s.expression, symbols), grid(), spectrum())
        push!(steps, step)
        push!(spectra, s => step.spectrum)
        return step.spectrum
    end

    for (prim, symbol) in c.primitives
        (; kind, monomial, component, source) = prim
        value = if kind === :multiplier && isidentity(monomial) && source isa Int
            FieldValue(source)
        elseif kind === :multiplier
            dest = grid()
            push!(steps, Multiply(multiplier(p, domain, monomial), spectrum(), dest, source_of(source)))
            dest
        elseif kind === :divergence
            step = WeakDivergence(Tuple(map(F -> Kernel(F, symbols), source.components)), ntuple(_ -> grid(), c.dimension), grid())
            push!(steps, step)
            step.dest
        elseif kind === :surface_laplacian
            dest = grid()
            push!(steps, SurfaceLaplacian(dest, source_of(source)))
            dest
        else
            n, Step = kind === :grad ? (c.dimension, Gradient) : (3, SurfaceGradient)
            key = (kind, source_of(source))
            dest = get!(gradients, key) do
                buffers = ntuple(_ -> grid(), n)
                walled = c.geometry === :walled && isfixed(c.walls, source)
                push!(steps, walled ? WalledGradient(buffers, map(similar, buffers), source) : Step(buffers, key[2]))
                buffers
            end
            dest[component]
        end
        push!(symbols, symbol => value)
    end
    for (i, expression) in outputs
        push!(steps, Output(i, Kernel(expression, symbols)))
    end
    return Pointwise(Tuple(steps))
end
