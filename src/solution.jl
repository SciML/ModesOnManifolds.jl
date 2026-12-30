# Results as `SciMLBase.PDETimeSeriesSolution` and `PDENoTimeSolution`, indexed
# and called as those of MethodOfLines are.

struct SpectralInterpolation end

const SpectralTimeSolution{T,N,S} = SciMLBase.PDETimeSeriesSolution{T,N,S,<:SpectralMetadata}
const SpectralSteadySolution{T,N,S} = SciMLBase.PDENoTimeSolution{T,N,S,<:SpectralMetadata}
const SpectralSolutions = Union{SpectralTimeSolution,SpectralSteadySolution}

is_grid_coordinates(prob) = length(prob.coordinates) == length(gridsize(prob.plan)) &&
    !(prob.domain isa WalledDomain && iscartesian(prob.domain, prob.coordinates))

# The nodes along one coordinate: a vector where the grid is a tensor grid.
function axis(prob, j)
    a = Array(coordinate_arrays(prob.plan, prob.domain, prob.surface, prob.coordinates)[j])
    is_grid_coordinates(prob) || return a
    full = zeros(eltype(a), gridsize(prob.plan)) .+ a
    line = full[ntuple(k -> k == j ? Colon() : 1, ndims(full))...]
    shape = ntuple(k -> k == j ? length(line) : 1, ndims(full))
    return all(full .≈ reshape(line, shape)) ? line : full
end

# Time goes where it stands among the arguments of the dependent variable.
function stack_times(fields, last_axis)
    n = ndims(fields[1])
    d = last_axis ? n + 1 : 1
    sz = size(fields[1])
    out = similar(fields[1], last_axis ? (sz..., length(fields)) : (length(fields), sz...))
    for (k, f) in enumerate(fields)
        selectdim(out, d, k) .= f
    end
    return out
end

time_last(prob, name) = (call = iscall(name) && operation(name) isa Differential ? arguments(name)[1] : name;
    isequal(arguments(call)[end], prob.time))

independent_variables(prob) = Num[Num(x) for x in (prob.time === nothing ? prob.coordinates : [prob.time; prob.coordinates])]
dependent_variables(prob) = Num[Num(u) for u in prob.names if !(operation(u) isa Differential)]

function SciMLBase.PDETimeSeriesSolution(sol, metadata::SpectralMetadata)
    prob = metadata.problem
    shape = size(prob.u0)
    grids = map(sol.u, sol.t) do u, t
        fields = to_grid(prob.plan, reshape(u, shape))
        ntuple(i -> add_lift!(fields[i], prob.plan, walls_of(prob, i, t)), length(fields))
    end
    umap = Dict(Num(name) => stack_times([g[i] for g in grids], time_last(prob, name))
        for (i, name) in enumerate(prob.names))
    t = collect(Float64, sol.t)
    ivs = independent_variables(prob)
    ivdomain = (t, ntuple(j -> axis(prob, j), length(prob.coordinates))...)
    dvs = dependent_variables(prob)
    interp = SpectralInterpolation()
    T = eltype(first(values(umap)))
    return SciMLBase.PDETimeSeriesSolution{T,length(dvs),typeof(umap),typeof(metadata),typeof(sol),Nothing,
        typeof(t),typeof(ivdomain),typeof(ivs),typeof(dvs),typeof(prob),typeof(sol.alg),typeof(interp),Nothing}(
        umap, sol, nothing, t, ivdomain, ivs, dvs, metadata, prob, sol.alg, interp, false, 0, sol.retcode, nothing)
end

function SciMLBase.PDENoTimeSolution(sol, metadata::SpectralMetadata)
    prob = metadata.problem
    umap = Dict(Num(name) => sol.u[i] for (i, name) in enumerate(prob.names))
    ivs = independent_variables(prob)
    ivdomain = ntuple(j -> axis(prob, j), length(prob.coordinates))
    dvs = dependent_variables(prob)
    interp = SpectralInterpolation()
    T = eltype(first(values(umap)))
    return SciMLBase.PDENoTimeSolution{T,length(dvs),typeof(umap),typeof(metadata),typeof(sol),typeof(ivdomain),
        typeof(ivs),typeof(dvs),typeof(prob),Nothing,typeof(interp),Nothing}(
        umap, sol, ivdomain, ivs, dvs, metadata, prob, nothing, interp, sol.retcode, nothing)
end

function solution_entry(sol, v)
    j = findfirst(x -> isequal(x, v), sol.ivs)
    j === nothing || return sol.ivdomain[j]
    haskey(sol.u, Num(v)) && return sol.u[Num(v)]
    fail("`$v` is not in this solution; have $(join([sol.ivs; collect(keys(sol.u))], ", "))")
end

for S in (:SpectralTimeSolution, :SpectralSteadySolution)
    @eval begin
        # `end` in `sol[u, inds...]` would ask the solution, not the field, for its axes.
        Base.lastindex(::$S, d::Integer) = fail("`end` cannot be resolved in `sol[u, inds...]`: index the field, `sol[u][end, :, :]`")
        Base.getindex(sol::$S, v::Num) = solution_entry(sol, v)
        Base.getindex(sol::$S, v::Num, inds...) = solution_entry(sol, v)[inds...]
    end
end

Base.length(sol::SpectralTimeSolution) = length(sol.t)
Base.size(sol::SpectralTimeSolution) = (length(sol.t),)
Base.ndims(::SpectralTimeSolution) = 1
Base.axes(sol::SpectralTimeSolution) = (Base.OneTo(length(sol.t)),)
Base.firstindex(::SpectralTimeSolution) = 1
Base.lastindex(sol::SpectralTimeSolution) = length(sol.t)

function describe(io, sol)
    steady = sol isa SpectralSteadySolution
    print(io, "PDESolution(retcode = $(sol.retcode), ", steady ? "steady" : "$(length(sol.t)) times",
        ", ", join(("$k: $(size(v))" for (k, v) in sol.u), ", "), ")")
end
Base.show(io::IO, sol::SpectralTimeSolution) = describe(io, sol)
Base.show(io::IO, sol::SpectralSteadySolution) = describe(io, sol)
Base.show(io::IO, ::MIME"text/plain", sol::SpectralTimeSolution) = describe(io, sol)
Base.show(io::IO, ::MIME"text/plain", sol::SpectralSteadySolution) = describe(io, sol)

"""
    sol(t, x, y; dv = u(t, x, y))        sol(x, y; dv = u(x, y))  if steady

Spectral evaluation, linear in time between saved steps. Vectors span a tensor
grid and `:` stands for the grid nodes; without `dv`, a vector over all dependent
variables. Ambient coordinates of a sphere are broadcast instead, and points of a
curved surface bound to `(x, y, z)` are given by their two model coordinates.
"""
(sol::SciMLBase.PDETimeSeriesSolution{T,N,S,D})(args::Vararg{Union{Num,Number,AbstractArray,Colon}};
    dv = nothing) where {T,N,S,D<:SpectralMetadata} = evaluate_solution(sol, args, dv)
(sol::SciMLBase.PDENoTimeSolution{T,N,S,D})(args::Vararg{Union{Num,Number,AbstractArray,Colon}};
    dv = nothing) where {T,N,S,D<:SpectralMetadata} = evaluate_solution(sol, args, dv)

function evaluate_solution(sol, args, dv)
    dv === nothing && return [evaluate_solution(sol, args, u) for u in sol.dvs]
    prob = sol.prob
    name = Num(unwrap(dv))
    haskey(sol.u, name) || fail("`$dv` is not a field of this solution; have $(join(keys(sol.u), ", "))")
    field = sol.u[name]
    steady = sol isa SpectralSteadySolution
    tensor = is_grid_coordinates(prob)
    nspace = tensor || prob.surface === nothing ? length(prob.coordinates) : 2
    length(args) == nspace + !steady || fail("expected $(steady ? "" : "a time and ")$nspace coordinates" *
        (tensor ? "" : " (of the model domain on a curved surface)"))
    space = map(steady ? args : Base.tail(args), ntuple(identity, nspace)) do a, j
        a isa Colon || return a
        tensor || fail("`:` needs a tensor grid")
        return sol.ivdomain[j+!steady]
    end

    local shape, points
    if tensor
        all(a -> a isa Union{Number,AbstractVector}, space) || fail("give numbers, vectors or `:`")
        lengths = map(length, space)
        shape = Tuple(length(a) for a in space if !(a isa Number))
        points = ntuple(j -> vec([space[j][I[j]] for I in CartesianIndices(lengths)]), nspace)
    else
        shape = Base.Broadcast.broadcast_shape(map(size, space)...)
        points = map(x -> vec(zeros(shape) .= x), space)
    end
    p = prob.plan
    i = findfirst(x -> isequal(x, unwrap(name)), prob.names)
    at(a, t) = reshape(Array(evaluate_at(prob, a, points, prob.domain, walls_of(prob, i, t))), shape)
    unwrap_scalar(x) = ndims(x) == 0 ? x[] : x
    steady && return unwrap_scalar(at(analyze(p, field), false))

    last_axis = time_last(prob, unwrap(name))
    d = last_axis ? ndims(field) : 1
    coefficients(k) = analyze(p, collect_slice(field, d, k))
    times = args[1] isa Colon ? sol.t : args[1]
    function at_time(t)
        first(sol.t) <= t <= last(sol.t) || fail("t = $t is outside [$(first(sol.t)), $(last(sol.t))]")
        length(sol.t) == 1 && return at(coefficients(1), t)
        k = clamp(searchsortedlast(sol.t, t), 1, length(sol.t) - 1)
        θ = (t - sol.t[k]) / (sol.t[k+1] - sol.t[k])
        a = coefficients(k)
        θ == 0 || (a .= (1 - θ) .* a .+ θ .* coefficients(k + 1))
        return at(a, t)
    end
    times isa Number && return unwrap_scalar(at_time(times))
    slices = map(at_time, times)
    return [slices[k][I] for k in eachindex(slices), I in CartesianIndices(shape)]
end

evaluate_at(prob, a, points, _, _) = evaluate(prob.plan, a, points...)
function evaluate_at(prob, a, points, Ω::WalledDomain, walls)
    names = iscartesian(Ω, prob.coordinates) ? cartesian_names(Ω) : polar_names(Ω)
    return evaluate(prob.plan, a, NamedTuple{names}(points), walls)
end

collect_slice(field, d, k) = copy(selectdim(field, d, k))
