include(joinpath(@__DIR__, "FEMBench.jl"))
using .FEMBench, JSON3, CairoMakie, Printf
using LinearAlgebra: BLAS

const ROOT = dirname(dirname(@__DIR__))
const RESULTS = joinpath(ROOT, "bench", "results", "fem_validation.json")
const FIGURE = joinpath(ROOT, "docs", "figures", "fem_convergence.png")
# The checkout on the benchmark machine is a plain copy without git metadata.
const COMMIT = "42bbb1c"
const TIGHT = 1.0e-9

square_values(f, grid) = hcat([f(p...) for p in grid.points])
sphere_values(f, grid) = hcat([f(a...) for a in grid.angles])
# L2 norm over the domain of all fields together; `symmetry` scales a hemisphere to the sphere.
l2(diff, grid; symmetry = 1) = sqrt(symmetry * sum(grid.weights .* sum(abs2, diff; dims = 2)))

const SQUARE, HEMISPHERE = square_grid(), hemisphere_grid()
const SIZES = Dict(1 => [8, 16, 32, 64, 128], 2 => [8, 16, 32, 64])
exact(f) = (; values = square_values(f, SQUARE), grid = SQUARE, symmetry = 1)
exact_sphere(f) = (; values = sphere_values(f, HEMISPHERE), grid = HEMISPHERE, symmetry = 2)

# name => (function, reference, geometry, transient, sizes)
function problems()
    wave_fields = hcat(
        square_values(FEMBench.wave_exact, SQUARE),
        square_values((x, y) -> -sqrt(2) * sin(sqrt(2) * FEMBench.WAVE_T) * cos(x) * cos(y), SQUARE)
    )
    selfref(f) = (; values = f(96; order = 2, points = SQUARE.points, reltol = TIGHT, reps = 1).values, grid = SQUARE, symmetry = 1)
    flat = "flat square [0,pi]^2, "
    sphere = "unit sphere (stereographic hemisphere, by symmetry)"
    selfsizes = Dict(1 => [8, 16, 32, 64], 2 => [8, 16, 32, 48])
    return [
        ("heat", heat, () -> exact(FEMBench.heat_exact), flat * "zero flux", true, SIZES),
        ("poisson", poisson, () -> exact(FEMBench.poisson_exact), flat * "u = 0", false, Dict(1 => [8, 16, 32, 64, 128, 256], 2 => [8, 16, 32, 64, 128])),
        ("wave", wave, () -> (; values = wave_fields, grid = SQUARE, symmetry = 1), flat * "zero flux", true, SIZES),
        ("allen_cahn_manufactured", allen_cahn, () -> exact(FEMBench.allen_cahn_exact), flat * "zero flux", true, SIZES),
        ("allen_cahn_free", allen_cahn_free, () -> selfref(allen_cahn_free), flat * "zero flux", true, selfsizes),
        ("gray_scott", gray_scott, () -> selfref(gray_scott), flat * "zero flux", true, selfsizes),
        ("heat_sphere", heat_sphere, () -> exact_sphere(FEMBench.heat_sphere_exact), sphere, true, SIZES),
        ("poisson_sphere", poisson_sphere, () -> exact_sphere(FEMBench.poisson_sphere_exact), sphere, false, SIZES),
    ]
end

function record(name, f, reference, geometry, transient, order, n)
    ref = reference
    error_of(r) = l2(r.values .- ref.values, ref.grid; ref.symmetry)
    args = (; order, points = ref.grid.points)
    reltol = nothing
    if transient
        # The loosest tolerance that leaves the spatial error unchanged to within 5%.
        tight = error_of(f(n; args..., reltol = TIGHT, reps = 1))
        reltol = TIGHT
        for candidate in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)
            error_of(f(n; args..., reltol = candidate, reps = 1)) <= 1.05 * tight && (reltol = candidate; break)
        end
    end
    r = transient ? f(n; args..., reltol) : f(n; args...)
    norm = startswith(name, "gray") || name == "wave" ? "L2 over domain, u and v together, at final time" :
        "L2 over domain at final time"
    name in ("allen_cahn_free", "gray_scott") && (norm *= "; self-convergence against P2 n=96, not an exact solution")
    startswith(name, "poisson") && (norm = "L2 over domain")
    solver = transient ? "DFBDF, sparse direct" : "NewtonRaphson, sparse direct"
    return Dict(
        :problem => name, :geometry => geometry, :method => "FiniteElementMethod.jl $COMMIT, P$order triangles, $solver",
        :element_order => order, :n => n, :dofs => r.dofs, :error => error_of(r), :norm => norm,
        :discretise_seconds => r.discretise_seconds, :solve_seconds => r.solve_seconds,
        :compile_seconds_in_timings => r.discretise_compile_seconds + r.solve_compile_seconds,
        :reltol => reltol, :abstol => reltol === nothing ? nothing : reltol / 100,
        :julia_threads => Threads.nthreads(), :blas_threads => BLAS.get_num_threads(),
        :loadavg_1min => Sys.loadavg()[1], :host => gethostname()
    )
end

function validate()
    records = []
    println("problem                  P    n    dofs      error    order  discretise_s    solve_s  reltol")
    for (name, f, reference, geometry, transient, sizes) in problems()
        ref = reference()
        for order in (1, 2)
            previous = nothing
            for n in sizes[order]
                r = record(name, f, ref, geometry, transient, order, n)
                rate = previous === nothing ? NaN : log(previous[:error] / r[:error]) / log(n / previous[:n])
                r[:observed_order] = isnan(rate) ? nothing : rate
                @printf(
                    "%-24s %d %4d %7d  %.3e  %5.2f  %12.4f %10.4f  %s\n", name, order, n, r[:dofs], r[:error], rate,
                    r[:discretise_seconds], r[:solve_seconds], r[:reltol] === nothing ? "-" : string(r[:reltol])
                )
                flush(stdout)
                push!(records, r)
                previous = r
                mkpath(dirname(RESULTS))
                open(io -> JSON3.pretty(io, records), RESULTS, "w")
            end
        end
    end
    return records
end

function figure(records)
    names = unique(r[:problem] for r in records)
    fig = Figure(size = (1400, 700))
    for (k, name) in enumerate(names)
        ax = Axis(
            fig[fld1(k, 4), mod1(k, 4)]; title = name, xlabel = "unknowns", ylabel = "L2 error",
            xscale = log10, yscale = log10
        )
        for (order, color) in ((1, :dodgerblue3), (2, :darkorange2))
            rows = filter(r -> r[:problem] == name && r[:element_order] == order, records)
            dofs, errors = [r[:dofs] for r in rows], [r[:error] for r in rows]
            scatterlines!(ax, dofs, errors; color, label = "P$order")
            # Optimal L2 rate in 2D: error ~ dofs^(-(p + 1) / 2).
            lines!(ax, dofs, errors[end] .* (dofs ./ dofs[end]) .^ (-(order + 1) / 2); color, linestyle = :dash, label = "slope -$(order + 1)/2")
        end
        k == 1 && axislegend(ax; position = :lb)
    end
    Label(fig[0, :], "FiniteElementMethod.jl $COMMIT: error against unknowns (allen_cahn_free and gray_scott are self-convergence)")
    mkpath(dirname(FIGURE))
    save(FIGURE, fig; px_per_unit = 1.5)
    return nothing
end

figure(validate())
