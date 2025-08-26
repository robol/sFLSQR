using LinearAlgebra;
using DSP;
using Images;

function blur(PSF::AbstractArray, A::Matrix)
    if ndims(A) != 2
        error("Unsuppored color image")
    end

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
    p = 5

    X = reshape(v, (m, n))
    Ω = randn(n, k + p)

    F = qr(X * Ω)
    W = F.Q[:, 1:(k+p)]' * X
    FS = svd(W)
    X = ((F.Q[:, 1:(k+p)] * FS.U[:, 1:k]) * diagm(FS.S[1:k])) * FS.V[:, 1:k]';
    return reshape(X, m*n)
end