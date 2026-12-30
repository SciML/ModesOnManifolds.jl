# JLArrays has no FFT. This stand-in runs FFTW on host copies, so on JLArray the
# tests cover everything except the FFT itself. CuArray gets CUFFT plans from
# AbstractFFTs. Defined in Main once, however many test files include this.
if !isdefined(Main, :JLArrayFFTShim)
    @eval Main module JLArrayFFTShim

    using FFTW, JLArrays
    using FFTW.AbstractFFTs: AbstractFFTs, LinearAlgebra

    struct HostFFT{P}
        plan::P
    end

    AbstractFFTs.plan_rfft(x::JLArray{<:AbstractFloat}, dims; kw...) = HostFFT(plan_rfft(Array(x), dims))
    AbstractFFTs.plan_brfft(x::JLArray{<:Complex}, n::Integer, dims; kw...) = HostFFT(plan_brfft(Array(x), n, dims))
    LinearAlgebra.mul!(y::JLArray, f::HostFFT, x::JLArray) = copyto!(y, f.plan * Array(x))

    AbstractFFTs.plan_fft!(x::JLArray{<:Complex}, dims) = HostFFT(plan_fft(Array(x), dims))
    AbstractFFTs.plan_bfft!(x::JLArray{<:Complex}, dims) = HostFFT(plan_bfft(Array(x), dims))
    # In-place transforms are applied with `*`.
    Base.:*(f::HostFFT, x::JLArray) = copyto!(x, f.plan * Array(x))

    end
end
