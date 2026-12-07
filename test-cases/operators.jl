using LinearAlgebra;
using DSP;
using Images;

function blur_in(PSF::Matrix{Float64}, A::Matrix)
    mA, nA = size(A)
    mP, nP = size(PSF)

    ((nP % 2 == 1) && (mP % 2 == 1)) || error("This function only support odd-size PSF")

    PSF_w = Int((nP - 1) / 2)
    PSF_h = Int((mP - 1) / 2)

    # Output 
    B = zeros(mA - 2 * PSF_h, nA - 2 * PSF_w)

    # Compute convolution
    for j = PSF_w + 1 : nA - PSF_w
        for i = PSF_h + 1 : mA - PSF_h
            x = 0.0
            for s = 1 : nP
                for k = 1 : mP
                    x += A[i - PSF_w + k - 1, j - PSF_h + s - 1] * PSF[k, s]
                end
            end
            B[i - PSF_w, j - PSF_h] = x
        end
    end

    return B
end

function blur_out(PSF::AbstractArray, A::Matrix)
    mA, nA = size(A)
    mP, nP = size(PSF)

    ((nP % 2 == 1) && (mP % 2 == 1)) || error("This function only support odd-size PSF")

    PSF_w = Int((nP - 1) / 2)
    PSF_h = Int((mP - 1) / 2)

    # Output 
    B = zeros(mA + 2 * PSF_h, nA + 2 * PSF_w)

    # Compute convolution
    for j = 1 - PSF_w : nA + PSF_w
        for i = 1 - PSF_h : mA + PSF_h
            x = 0.0
            for s = 1 : nP
                for k = 1 : mP
                    row = i - PSF_w + k - 1
                    col = j - PSF_h + s - 1
                    if row >= 1 && row <= mA && col >= 1 && col <= nA
                        x += A[row, col] * PSF[k, s]
                    end
                end
            end
            B[i + PSF_w, j + PSF_h] = x
        end
    end

    return B
end

function blur(PSF::AbstractArray, A::Matrix)
    if ndims(A) != 2
        error("Unsuppored color image")
    end

    return blur_in(PSF, A)

    mf = size(A, 1) + size(PSF, 1)
    nf = size(A, 2) + size(PSF, 2)

    B = zeros(mf, nf)

    offset_m = size(PSF, 1) - 1;
    offset_n = size(PSF, 2) - 1;

    conv!(B, PSF, convert(Matrix{Float64}, A), algorithm = :direct)

    # Cut out the border:
    return B[offset_m + 1: size(B, 1) - offset_m,
             offset_n + 1: size(B, 1) - offset_m]
end

function blur_and_subsample(PSF::Matrix, II::Array{Int}, A::Matrix)
    B = blur(PSF, A)
    B[II] .= 0.0 # Is it the same thing in practice projecting on B[I] == 0, or remove them?
    return B
end

function blur_and_subsample_T(PSF::Matrix, II::Array{Int}, B::Matrix)
    B[II] .= 0.0 # If we remove the entries above we should extend with zero, but since they are always there, 
                 # we can just enforce the zero pattern here.

    return blur_out(PSF[end:-1:1, end:-1:1], B)

    offset_m = size(PSF, 1) - 1;
    offset_n = size(PSF, 2) - 1;                
    A = zeros(2 * offset_m + size(B, 1), 2 * offset_n + size(B, 2))
    PSF_R = PSF[end : -1 : 1, end : -1 : 1]
    conv!(A, PSF_R, B, algorithm = :direct)

    return A[1 : size(A , 1) - offset_m - 1, 1 : size(A , 2) - offset_n - 1]
end

function low_rank_trunc(v, m, n, k)
    X = reshape(v, (m, n))
    F = svd(X)
    X = F.U[:, 1:k] * diagm(F.S[1:k]) * F.V[:, 1:k]'
    return reshape(X, m*n)
end

function low_rank_trunc_rmz(v, m, n, k)
    p = 10

    X = reshape(v, (m, n))
    Ω = randn(float(eltype(v)), n, k + p)

    F = qr(X * Ω)
    W = F.Q[:, 1:(k+p)]' * X
    FS = svd(W)
    X = ((F.Q[:, 1:(k+p)] * FS.U[:, 1:k]) * diagm(FS.S[1:k])) * FS.V[:, 1:k]';
    return reshape(X, m*n)
end

function low_rank_tucker_rmz(v, m, n, p, k)
    X = low_rank_trunc_rmz(v, m, n * p, k)
    X = low_rank_trunc_rmz(X, m, n * p, k)
    return X
end

# ---------------------------------------------------------------------------------------------
# FFT-based implementation of the same blurring operators.
#
# blur_in(PSF, X) is the "valid" correlation of the N x N image X with the p x p PSF, and 
# blur_out(PSF[end:-1:1, end:-1:1], B) is its exact adjoint (a "full" convolution with the PSF).
# Both are computed here through zero-padded FFTs of size L >= N + p - 1, which gives the same
# operators (up to rounding) at O(N^2 log N) cost instead of O(N^2 p^2).
# ---------------------------------------------------------------------------------------------

using FFTW

"""
    fft_blur_operators(PSF, N) -> forward, adjoint

Return two functions: forward(X) == blur_in(PSF, X) for an N x N image X, and adjoint(B) == 
blur_out(PSF[end:-1:1, end:-1:1], B) for an (N - p + 1) x (N - p + 1) image B, computed by FFTs.
"""
function fft_blur_operators(PSF::AbstractMatrix, N::Integer)
    p = size(PSF, 1)
    (size(PSF, 2) == p && isodd(p)) || error("Only square PSFs of odd size are supported")

    L = nextprod([2, 3, 5, 7], N + p - 1)
    plan = plan_rfft(zeros(L, L))
    iplan = plan_irfft(plan * zeros(L, L), L)

    pad = X -> begin
        Y = zeros(L, L)
        Y[1:size(X, 1), 1:size(X, 2)] .= X
        Y
    end

    F_flip = plan * pad(PSF[end:-1:1, end:-1:1])   # correlation with PSF = convolution with flipped PSF
    F_psf  = plan * pad(PSF)                        # adjoint: convolution with PSF

    fwd_op = X -> (iplan * ((plan * pad(X)) .* F_flip))[p:N, p:N]
    adj_op = B -> (iplan * ((plan * pad(B)) .* F_psf))[1:N, 1:N]

    return fwd_op, adj_op
end

"""
    blur_inpaint_operator(PSF, II, N; method = :direct) -> MatrixFreeOperator

Blur (valid correlation with PSF) followed by setting to zero the entries II of the 
(N - p + 1) x (N - p + 1) blurred image, as a matrix-free operator acting on vec(X), X of size 
N x N. With method = :direct the original loop-based convolutions are used (as in the first 
version of the paper); with method = :fft the same operator is applied through FFTs.
"""
function blur_inpaint_operator(PSF::AbstractMatrix, II::AbstractVector{<:Integer}, N::Integer; method = :direct)
    p = size(PSF, 1)
    nb = N - p + 1

    if method == :direct
        fwd = X -> blur_and_subsample(PSF, II, X)
        adj = B -> blur_and_subsample_T(PSF, II, copy(B))
    elseif method == :fft
        F, Ft = fft_blur_operators(PSF, N)
        fwd = X -> begin
            B = F(X)
            B[II] .= 0.0
            B
        end
        adj = B -> begin
            C = copy(B)
            C[II] .= 0.0
            Ft(C)
        end
    else
        error("method must be either :direct or :fft")
    end

    return MatrixFreeOperator{Float64}(
        nb^2, N^2,
        x -> vec(fwd(reshape(convert(Vector{Float64}, x), N, N))),
        y -> vec(adj(reshape(convert(Vector{Float64}, y), nb, nb)))
    )
end
