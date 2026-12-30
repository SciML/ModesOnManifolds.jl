# Triangle meshes as CAD tools export them: STL and OBJ files, and the repairs needed
# before a mesh is one closed, outward-oriented shell. Vertices are 3 x nv, triangles
# 3 x nt and 1-based. CPU code.

export read_mesh, write_stl, clean_mesh, refine_mesh, mesh_genus

"""
    read_mesh(path) -> (vertices, triangles)

Read an STL (ASCII or binary) or OBJ file as it stands: STL facets share no vertices
until `clean_mesh` has welded them. OBJ polygons are cut into fans.
"""
function read_mesh(path::AbstractString)
    extension = lowercase(splitext(path)[2])
    extension == ".stl" && return _read_stl(read(path))
    extension == ".obj" && return _read_obj(path)
    throw(ArgumentError("cannot read \"$extension\" files; export the part as STL or OBJ"))
end

function _read_stl(bytes)
    # The size decides: binary headers may also start with "solid".
    count = length(bytes) >= 84 ? Int(ltoh(reinterpret(UInt32, bytes[81:84])[1])) : -1
    if length(bytes) == 84 + 50 * count
        V = zeros(3, 3 * count)
        for t in 1:count
            offset = 84 + 50 * (t - 1) + 12          # skip the facet normal
            V[:, (3t - 2):(3t)] .= reshape(ltoh.(reinterpret(Float32, bytes[(offset + 1):(offset + 36)])), 3, 3)
        end
    else
        text = String(copy(bytes))
        startswith(lstrip(text), "solid") || throw(ArgumentError("neither a binary nor an ASCII STL file"))
        coordinates = Float64[]
        for line in eachsplit(text, '\n')
            words = split(line)
            length(words) == 4 && lowercase(words[1]) == "vertex" &&
                append!(coordinates, parse.(Float64, words[2:4]))
        end
        length(coordinates) % 9 == 0 || throw(ArgumentError("ASCII STL file with an incomplete facet"))
        V = reshape(coordinates, 3, :)
    end
    isempty(V) && throw(ArgumentError("the STL file has no facets"))
    return V, reshape(collect(1:size(V, 2)), 3, :)
end

function _read_obj(path)
    coordinates, triangles = Float64[], Int[]
    for line in eachline(path)
        words = split(line)
        isempty(words) && continue
        if words[1] == "v"
            append!(coordinates, parse.(Float64, words[2:4]))
        elseif words[1] == "f"
            nv = length(coordinates) ÷ 3
            corners = map(words[2:end]) do word
                i = parse(Int, first(eachsplit(word, '/')))
                i < 0 ? nv + 1 + i : i
            end
            for k in 2:(length(corners) - 1)
                append!(triangles, (corners[1], corners[k], corners[k + 1]))
            end
        end
    end
    isempty(triangles) && throw(ArgumentError("the OBJ file has no faces"))
    return reshape(coordinates, 3, :), reshape(triangles, 3, :)
end

"`write_stl(path, vertices, triangles)`: binary STL, single precision."
function write_stl(path::AbstractString, vertices, triangles)
    V, F = _triples(Float64, vertices), _triples(Int, triangles)
    open(path, "w") do io
        write(io, zeros(UInt8, 80), htol(UInt32(size(F, 2))))
        for t in axes(F, 2)
            a, b, c = _corners(V, F, t)
            n = cross(collect(_sub(b, a)), collect(_sub(c, a)))
            write(io, htol.(Float32.(n ./ max(norm(n), floatmin()))))
            foreach(p -> write(io, htol.(Float32.(collect(p)))), (a, b, c))
            write(io, UInt16(0))
        end
    end
    return path
end

# Merge vertices with equal keys, keeping the first of each.
function _merge(V, F, keys)
    first_of = Dict{eltype(keys), Int}()
    index = [get!(first_of, key, length(first_of) + 1) for key in keys]
    kept = zeros(Int, length(first_of))
    for i in reverse(eachindex(index))
        kept[index[i]] = i
    end
    return V[:, kept], index[F]
end

# Merge every group of vertices linked by distances below `tol`.
function _merge_near(V, F, tol)
    parent = collect(axes(V, 2))
    root(i) = (while parent[i] != i; i = parent[i] = parent[parent[i]]; end; i)
    cell(i) = Tuple(floor.(Int, view(V, :, i) ./ tol))
    cells = Dict{NTuple{3, Int}, Vector{Int}}()
    for i in axes(V, 2)
        home = cell(i)
        for d in Iterators.product(-1:1, -1:1, -1:1), j in get(cells, home .+ d, ())
            norm(_sub(_column(V, i), _column(V, j))) <= tol && (parent[root(i)] = root(j))
        end
        push!(get!(cells, home, Int[]), i)
    end
    return _merge(V, F, root.(axes(V, 2)))
end

_collapsed(F, t) = F[1, t] == F[2, t] || F[2, t] == F[3, t] || F[3, t] == F[1, t]
_drop_collapsed(F) = F[:, [!_collapsed(F, t) for t in axes(F, 2)]]

# Undirected edge -> triangles on it.
function _edge_triangles(F)
    edges = Dict{Tuple{Int, Int}, Vector{Int}}()
    for t in axes(F, 2), k in 1:3
        push!(get!(edges, minmax(F[k, t], F[mod1(k + 1, 3), t]), Int[]), t)
    end
    return edges
end
_closed(F) = all(ts -> length(ts) == 2, values(_edge_triangles(F)))

# A facet with collinear corners but three distinct vertices closes a T-junction, so it
# cannot be dropped: swap its longest edge with the neighbour across it instead.
function _swap_flat_facets(V, F; tol = 1e-10)
    F = copy(F)
    lengths(t) = (c = _corners(V, F, t); ntuple(k -> norm(_sub(c[mod1(k + 1, 3)], c[k])), 3))
    for _ in 1:20
        flat = [t for t in axes(F, 2) if 2 * _area(_corners(V, F, t)) <= tol * maximum(lengths(t))^2]
        isempty(flat) && break
        edges, touched = _edge_triangles(F), Set{Int}()
        for t in flat
            t in touched && continue
            k = argmax(lengths(t))
            a, b, apex = F[k, t], F[mod1(k + 1, 3), t], F[mod1(k + 2, 3), t]
            others = filter(!=(t), edges[minmax(a, b)])
            (length(others) == 1 && !(others[1] in touched)) || continue
            s = others[1]
            opposite = only(setdiff(F[:, s], (a, b)))
            haskey(edges, minmax(apex, opposite)) && continue
            F[:, t] .= (a, opposite, apex)
            F[:, s] .= (opposite, b, apex)
            push!(touched, s, t)
        end
        isempty(touched) && break
    end
    return F
end

# Consistent orientation by flooding across edges; throws if there is none, or if the
# facets form several shells.
function _orient_facets(F)
    F, edges = copy(F), _edge_triangles(F)
    seen, stack = falses(size(F, 2)), [1]
    seen[1] = true
    directed(t, a, b) = any(k -> F[k, t] == a && F[mod1(k + 1, 3), t] == b, 1:3)
    while !isempty(stack)
        t = pop!(stack)
        for k in 1:3
            a, b = F[k, t], F[mod1(k + 1, 3), t]
            for s in edges[minmax(a, b)]
                s == t && continue
                if !seen[s]
                    directed(s, a, b) && (F[:, s] .= F[[2, 1, 3], s])
                    seen[s] = true
                    push!(stack, s)
                elseif directed(s, a, b)
                    throw(ArgumentError("the surface is not orientable"))
                end
            end
        end
    end
    all(seen) || throw(ArgumentError("the mesh has several shells ($(count(seen)) of $(length(seen)) facets are in the first); separate the parts"))
    return F
end

"`mesh_genus(triangles)`: number of holes of a closed connected mesh without unused vertices."
function mesh_genus(triangles)
    F = _triples(Int, triangles)
    euler = maximum(F) - length(_edge_triangles(F)) + size(F, 2)
    return (2 - euler) ÷ 2
end

_volume(V, F) = sum(t -> _orientation(_corners(V, F, t)), axes(F, 2)) / 6

"""
    clean_mesh(vertices, triangles; weld = nothing) -> (vertices, triangles)

One closed shell with outward facets and shared vertices, from a triangle soup.
Coincident vertices are welded exactly, and if that leaves gaps, within `weld`
(default 1e-6 of the bounding box diagonal). Facet normals in the file are ignored.
Throws if the result has gaps, edges with more than two facets, or several shells.
"""
function clean_mesh(vertices, triangles; weld = nothing)
    V, F = _triples(Float64, vertices), _triples(Int, triangles)
    all(isfinite, V) || throw(ArgumentError("the mesh has non-finite coordinates"))
    checkbounds(Bool, axes(V, 2), F) ||
        throw(ArgumentError("a facet refers to a vertex that does not exist"))
    V = V[:, vec(F)]                                  # drops unused vertices
    F = reshape(collect(axes(V, 2)), 3, :)
    V, F = _merge(V, F, [_column(V, i) .+ 0.0 for i in axes(V, 2)])
    F = _drop_collapsed(F)
    if weld !== nothing || !_closed(F)
        diagonal = norm(maximum(V; dims = 2) .- minimum(V; dims = 2))
        V, F = _merge_near(V, F, something(weld, 1e-6 * diagonal))
        F = _drop_collapsed(F)
    end
    isempty(F) && throw(ArgumentError("no facet is left after welding"))
    counts = [length(ts) for ts in values(_edge_triangles(F))]
    gaps, crowded = count(==(1), counts), count(>(2), counts)
    gaps + crowded == 0 || throw(ArgumentError(
        "the surface is not a closed manifold: $gaps edges with one facet (gaps), $crowded with more than two; repair it in the CAD tool, or try a larger `weld`"))
    F = _orient_facets(_swap_flat_facets(V, F))
    V, F = _merge(V[:, vec(F)], reshape(collect(1:length(F)), 3, :), vec(F))
    _volume(V, F) < 0 && (F = F[[2, 1, 3], :])
    return V, F
end

"""
    refine_mesh(vertices, triangles, longest) -> (vertices, triangles)

Bisect edges, longest first, until none exceeds `longest`. The surface is unchanged:
new vertices are edge midpoints, after the original ones.
"""
refine_mesh(vertices, triangles, longest::Real) = _bisected(vertices, triangles, longest)[1:2]

# Also returns, for each new vertex in order, the two that it lies between.
function _bisected(vertices, triangles, longest)
    points = _triples(Float64, vertices)
    V = [_column(points, i) for i in axes(points, 2)]
    F = [Tuple(f) for f in eachcol(_triples(Int, triangles))]
    longest > 0 || throw(ArgumentError("the edge length must be positive"))
    edge(f, k) = minmax(f[k], f[mod1(k + 1, 3)])
    # Ties are broken by index so that the longest edge is unique.
    rank((a, b)) = (norm(_sub(V[a], V[b])), a, b)
    parents = Tuple{Int, Int}[]
    while true
        owners = Dict{Tuple{Int, Int}, Vector{Int}}()
        for (t, f) in enumerate(F)
            e = argmax(rank, (edge(f, 1), edge(f, 2), edge(f, 3)))
            rank(e)[1] > longest && push!(get!(owners, e, Int[]), t)
        end
        isempty(owners) && break
        # Split the edges that are the longest of both their facets; the globally longest is one.
        for (e, ts) in owners
            length(ts) == 2 || continue
            push!(V, (V[e[1]] .+ V[e[2]]) ./ 2)
            push!(parents, e)
            m = length(V)
            for t in ts
                f = F[t]
                k = findfirst(k -> edge(f, k) == e, 1:3)
                a, b, c = f[k], f[mod1(k + 1, 3)], f[mod1(k + 2, 3)]
                F[t] = (a, m, c)
                push!(F, (m, b, c))
            end
        end
    end
    return reduce(hcat, collect.(V)), reduce(hcat, collect.(F)), parents
end
