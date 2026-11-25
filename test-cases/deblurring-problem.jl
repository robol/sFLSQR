# Deblurring and inpainting test problem used in the paper (Section 1 and Section 3.1):
# `house` test image (512 x 512), Gaussian PSF of size 31 x 31, two missing rectangles in the
# blurred image, white Gaussian noise (zero on the missing pixels).
#
# Requires test-cases/matrix-free.jl and test-cases/operators.jl, and the packages Images,
# TestImages, FFTW, Random, LinearAlgebra.

"""
    deblurring_inpainting_problem(; noise_level = 0.05, seed = 1) -> NamedTuple

Returns a named tuple with fields
 - `image`, `N` (image size), `nb` (size of the blurred image), `PSF`, `II` (missing pixels);
 - `A_direct`, `A_fft`: the same operator, with the loop-based convolution used in the first
   version of the paper and with FFTs, respectively;
 - `x_true`, `b_true`, `rhs` (noisy data), `δ` = ‖rhs - b_true‖₂ (for the discrepancy principle).
"""
function deblurring_inpainting_problem(; noise_level = 0.05, seed = 1)
    image = float64.(convert(Array{Gray}, testimage("house")))
    N = size(image, 1)

    k_psf = 15
    xx = exp.(-range(-2, 2, 2*k_psf + 1).^2)
    PSF = xx * xx'
    PSF = PSF / sum(PSF)
    nb = N - 2 * k_psf

    I1 = [ i + nb * j for i = 50:150 for j = 400:408 ]
    I2 = [ i + nb * j for i = 300:305 for j = 10:100 ]
    II = vcat(I1, I2)

    A_direct = blur_inpaint_operator(PSF, II, N; method = :direct)
    A_fft    = blur_inpaint_operator(PSF, II, N; method = :fft)

    x_true = vec(image)
    b_true = A_fft * x_true

    Random.seed!(seed)
    noise = randn(nb, nb); noise /= norm(noise)
    noise[II] .= 0
    rhs = b_true + vec(noise) * noise_level * norm(b_true)

    return (image = image, N = N, nb = nb, PSF = PSF, II = II, A_direct = A_direct, A_fft = A_fft,
            x_true = x_true, b_true = b_true, rhs = rhs, δ = norm(rhs - b_true))
end
