# Rank-2 test problem for blurring + inpainting: two Gaussian bumps, each of rank 1.
#
# Julia version of the MATLAB script extra_test.m (S. Gazzola), which uses IR Tools:
#   optbl = PRset('trueImage', X, 'CommitCrime', 'on', 'BlurLevel', 'medium');
#   [A1, b1, x] = PRblur(optbl);
#   A = @(xx,tflag) OPblurinpaint_pattern(xx, A1, rand_mask1, tflag);   % w = S .* (A1*x)
#   b = A_times_vec(A, x);  bn = PRnoise(b, 1e-1);
#
# IR Tools conventions reproduced here:
#  - PRblur, Gaussian PSF, BlurLevel 'medium': standard deviation 4 pixels on a 256 x 256 grid,
#    resized with the image (about 8 pixels for 512 x 512);
#  - default BC 'reflective' and CommitCrime 'on': the blurred image has the same size as the
#    unknown, and the image is extended by symmetric reflection outside its domain;
#  - OPblurinpaint_pattern: the missing pixels of the blurred image are set to zero (the data
#    vector has the same length as the unknown);
#  - PRnoise(b, NL): white Gaussian noise of norm NL * ||b||, added to ALL the entries of b,
#    including the missing pixels (where b = 0). Set noise_on_missing = false to add noise only
#    on the observed pixels.
#
# The inpainting mask used in the MATLAB script (rand_mask1 in mask.mat) is not available here:
# pattern_mask builds a random mask with missing pixels grouped in clusters. A mask exported
# from MATLAB, e.g. with writematrix(rand_mask1, 'mask.csv'), can be passed with mask_file.
#
# Requires test-cases/matrix-free.jl and test-cases/operators.jl (fft_blur_operators), and the
# packages FFTW, Random, LinearAlgebra, Statistics, DelimitedFiles.

using Random, LinearAlgebra, Statistics, DelimitedFiles, FFTW

"""
    two_bumps_image(N) -> Matrix

The N x N exact image of extra_test.m: X = 0.75 u1 v1' + 0.8 u2 v2' (rank 2), scaled so that
max(X) = 1, with u1 = v1 = exp(-((t - 0.35)/0.05)^2), u2 = exp(-((t - 0.8)/0.1)^2),
v2 = exp(-((t - 0.6)/0.2)^2), t = linspace(0, 1, N).
"""
function two_bumps_image(N::Integer)
    t = collect(range(0, 1, length = N))
    g(c, w) = exp.(-((t .- c) ./ w) .^ 2)
    X = 0.75 * g(0.35, 0.05) * g(0.35, 0.05)' + 0.8 * g(0.8, 0.1) * g(0.6, 0.2)'
    return X / maximum(X)
end

"""
    gaussian_psf(σ; h = ceil(Int, 4σ)) -> Matrix

Normalized (2h+1) x (2h+1) Gaussian PSF with standard deviation σ pixels, centered.
"""
function gaussian_psf(σ::Real; h::Integer = ceil(Int, 4σ))
    r = -h:h
    P = [exp(-(i^2 + j^2) / (2σ^2)) for i in r, j in r]
    return P / sum(P)
end

"""
    irtools_gauss_sigma(N; level = :medium) -> σ

Standard deviation (in pixels) of the Gaussian PSF of IR Tools' PRblur for an N x N image:
2, 4, 6 pixels on a 256 x 256 grid for 'mild', 'medium', 'severe', resized with the image.
"""
irtools_gauss_sigma(N::Integer; level::Symbol = :medium) =
    Dict(:mild => 2.0, :medium => 4.0, :severe => 6.0)[level] * (N - 1) / 255

# indices of the symmetric (half-sample) reflection of 1:N extended by h on each side
reflect_indices(N::Integer, h::Integer) =
    [ i < 1 ? 1 - i : (i > N ? 2N + 1 - i : i) for i in (1 - h):(N + h) ]

# adjoint of X -> X[idx, idx], with idx = reflect_indices(N, h): add the reflected borders of the
# (N+2h) x (N+2h) array Y back onto the N x N image. Block operations on whole rows/columns
# (a loop over single rows is slow in Julia, where arrays are stored by columns).
function fold_reflect(Y::AbstractMatrix, N::Integer, h::Integer)
    R = Y[h+1:h+N, :]                                   # N x (N+2h)
    if h > 0
        @views R[1:h, :] .+= Y[h:-1:1, :]
        @views R[N-h+1:N, :] .+= Y[N+2h:-1:N+h+1, :]
    end
    C = R[:, h+1:h+N]                                   # N x N
    if h > 0
        @views C[:, 1:h] .+= R[:, h:-1:1]
        @views C[:, N-h+1:N] .+= R[:, N+2h:-1:N+h+1]
    end
    return C
end

"""
    blur_reflexive_operators(PSF, N) -> forward, adjoint

Same-size blur of an N x N image with reflexive boundary conditions (as psfMatrix with BC
'reflexive' in IR Tools): the image is extended by symmetric reflection of width h = (p-1)/2,
and the valid part (N x N) of its correlation with the p x p PSF is taken. `adjoint` is the
exact transpose.
"""
function blur_reflexive_operators(PSF::AbstractMatrix, N::Integer)
    p = size(PSF, 1)
    h = (p - 1) ÷ 2
    h <= N || error("PSF too large for the image")
    idx = reflect_indices(N, h)
    F, Ft = fft_blur_operators(PSF, N + 2h)      # valid correlation: (N+2h) x (N+2h) -> N x N
    fwd = X -> F(X[idx, idx])
    adj = B -> fold_reflect(Ft(B), N, h)
    return fwd, adj
end

"""
    pattern_mask(N; missing_fraction = 0.5, corr = 3 * N / 256, seed = 1) -> BitMatrix

Random inpainting mask (true = observed pixel) with missing pixels grouped in clusters: a white
Gaussian field is smoothed by a Gaussian kernel of width `corr` pixels and thresholded so that a
fraction `missing_fraction` of the pixels is missing.
"""
function pattern_mask(N::Integer; missing_fraction::Real = 0.5, corr::Real = 3 * N / 256, seed::Integer = 1)
    rng = MersenneTwister(seed)
    W = randn(rng, N, N)
    h = ceil(Int, 3corr)
    K = zeros(N, N)
    for i in -h:h, j in -h:h
        K[mod(i, N) + 1, mod(j, N) + 1] += exp(-(i^2 + j^2) / (2corr^2))
    end
    S = real(ifft(fft(W) .* fft(K)))
    return S .> quantile(vec(S), missing_fraction)
end

"""
    load_mask(file, N) -> BitMatrix

Read a 0/1 mask (1 = observed) from a comma- or space-separated text file, e.g. exported from
MATLAB with writematrix(rand_mask1, 'mask.csv'). If the mask is n x n with N a multiple of n,
each pixel is replicated (e.g. a 256 x 256 mask for a 512 x 512 image).
"""
function load_mask(file::AbstractString, N::Integer)
    M = readdlm(file, endswith(file, ".csv") ? ',' : ' ') .> 0.5
    n = size(M, 1)
    size(M, 2) == n || error("the mask must be square")
    n == N && return BitMatrix(M)
    N % n == 0 || error("mask of size $n incompatible with image size $N")
    return BitMatrix(kron(M, ones(Bool, N ÷ n, N ÷ n)))
end

"""
    blur_inpaint_crime_operator(PSF, mask) -> MatrixFreeOperator

x -> vec(mask .* blur(X)) with the same-size reflexive blur, acting on vec(X), X of size N x N
(the analogue of OPblurinpaint_pattern in the MATLAB code). Its transpose is
y -> vec(blur'(mask .* Y)).
"""
function blur_inpaint_crime_operator(PSF::AbstractMatrix, mask::AbstractMatrix{Bool})
    N = size(mask, 1)
    F, Ft = blur_reflexive_operators(PSF, N)
    Mk = Float64.(mask)
    return MatrixFreeOperator{Float64}(
        N^2, N^2,
        x -> vec(Mk .* F(reshape(convert(Vector{Float64}, x), N, N))),
        y -> vec(Ft(Mk .* reshape(convert(Vector{Float64}, y), N, N)))
    )
end

"""
    lowrank_inpainting_problem(; N = 512, noise_level = 0.1, blur_level = :medium,
                                 missing_fraction = 0.5, mask_corr = 3 * N / 256,
                                 mask_file = nothing, noise_on_missing = true, seed = 1)

Returns a named tuple with fields `X` (exact image), `N`, `PSF`, `σ_psf`, `mask`, `A`
(MatrixFreeOperator), `x_true`, `b_true`, `rhs`, `δ` = ‖rhs - b_true‖₂, `noise_level`.
"""
function lowrank_inpainting_problem(; N::Integer = 512, noise_level::Real = 0.1, blur_level::Symbol = :medium,
                                      missing_fraction::Real = 0.5, mask_corr::Real = 3 * N / 256,
                                      mask_file = nothing, noise_on_missing::Bool = true, seed::Integer = 1)
    X = two_bumps_image(N)
    σ = irtools_gauss_sigma(N; level = blur_level)
    PSF = gaussian_psf(σ)
    mask = mask_file === nothing ? pattern_mask(N; missing_fraction = missing_fraction, corr = mask_corr, seed = seed) :
                                   load_mask(mask_file, N)
    A = blur_inpaint_crime_operator(PSF, mask)

    x_true = vec(X)
    b_true = A * x_true

    rng = MersenneTwister(seed + 12345)
    r = randn(rng, N^2)
    if !noise_on_missing
        r[.!vec(mask)] .= 0.0
    end
    noise = noise_level * norm(b_true) * r / norm(r)        # as PRnoise(b, noise_level)
    rhs = b_true + noise

    return (X = X, N = N, PSF = PSF, σ_psf = σ, mask = mask, A = A, x_true = x_true,
            b_true = b_true, rhs = rhs, δ = norm(noise), noise_level = noise_level)
end
