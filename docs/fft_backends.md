# FFT backends

FFTL.jl (MIT, pure Julia) is a dependency and does the Fourier transforms on
every array type, CPU and GPU. Nothing else has to be loaded.

Another backend is chosen per plan with the `fft` keyword, which takes a module:

| `fft =` | Transforms | Needs |
|---|---|---|
| `FFTL` (default) | FFTL | nothing |
| `FFTW` | FFTW, `Array` only; its C library is GPL | `using FFTW` |
| `CUDA.CUFFT` | cuFFT, `CuArray` only | `using CUDA` |
| `AbstractFFTs` | whatever the array type defines through AbstractFFTs | that package |

Loading FFTW or CUDA alone changes nothing. `plan` for `TorusDomain`,
`SphereDomain` and `CylinderDomain` takes the keyword; plans built on top of
those (ball, annulus, vector, hypersphere) always use FFTL.

Any module with `plan_rfft` and `plan_brfft` works. In more than three
dimensions on device arrays, backends other than FFTL are composed from blocks of
at most three and also need `plan_fft!` and `plan_bfft!`.

## FFTL on GPU compared with cuFFT

Measured on an A100 80GB (`bench/purefft/gpu_fftl_cufft.jl`, `gpu_app.jl`;
results in `bench/results/purefft_gpu*.json`):

- Speed of single real transforms in 2D to 4D: 0.8 to 1.3 times cuFFT's.
- Memory: FFTL plans hold work buffers, about 1 GB for a forward and backward
  pair at 4096², 256³ or 64⁴ in `Float64`. cuFFT used a few MB.
- The first plan of a size takes 3 to 13 s, because FFTL generates its kernels
  then.

FFTL on GPU has no in-place real transforms (the package does not use them) and
does not accept FFTW's planner keywords.

FFTA.jl 0.3.3 does not work as a backend: it has no in-place real transforms, and
real transforms in 1D and 2D only.
