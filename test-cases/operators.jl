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
    Ω = randn(n, k + p)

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