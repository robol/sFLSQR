using SparseArrays;
using LinearAlgebra;

"""Prepare a sketching operator based on the input S. 

If S is a symbol, generate a random sketching matrix of the specified type.
If S is a matrix, return a function that applies the matrix. 
If S is already a function, return it as is."""
function generateSketch(S, maxiter, n)
    if S isa Symbol
        if S == :countsketch
            s = 2 * maxiter + 1
            return countsketch(s, n)
        elseif S == :gaussian
            s = 2 * maxiter + 1
            return gaussian(s, n)
        elseif S == :rademacher
            s = 2 * maxiter + 1
            return rademacher(s, n)
        else
            error("Unsupported sketch type. Supported types are :countsketch, :gaussian, :rademacher")
        end
    end

    if S isa AbstractArray
        return x -> S * x
    end

    # The base case assumes that S is already a function
    return S
end

"""Generate a countsketch matrix of size s x n."""
function countsketch(s, n)
    h = rand(1:s, n);
    s_vec = 2 .* rand(0:1, n) .- 1;
    S = sparse(h, 1:n, s_vec, s, n);
    return x -> S * x
end

"""Generate a Gaussian random matrix of size s x n."""
function gaussian(s, n)
    S = randn(s, n) / sqrt(s)
    return x -> S * x
end

"""Generate a Rademacher random matrix of size s x n."""
function rademacher(s, n)
    S = (2 .* rand(0:1, s, n) .- 1) / sqrt(s)
    return x -> S * x
end

export countsketch, gaussian, rademacher