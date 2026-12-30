# FFT backend. `fft` is any module with `plan_rfft` and `plan_brfft` (plus
# `plan_fft!` and `plan_bfft!` for composed transforms). It is FFTL on every array
# type unless a plan is given another one, whatever else is loaded.

using FFTL: FFTL

# FFTW's planner keywords, which FFTL also takes on `Array` (its GPU plans do
# not). One thread by default: threaded plans allocate on every transform, and
# some transforms already run inside threaded loops.
planner_options(fft, ::Array; threads = 1, flags = nothing) =
    isdefined(fft, :MEASURE) ? (; num_threads = threads, flags = something(flags, fft.MEASURE)) : (;)
planner_options(fft, ::AbstractArray) = (;)

# Real forward and unnormalised backward plans along `dims`.
function real_plans(fft, grid, spec, dims; kwargs...)
    options = planner_options(fft, grid; kwargs...)
    return fft.plan_rfft(grid, dims; options...),
        fft.plan_brfft(spec, size(grid, first(dims)), dims; options...)
end
