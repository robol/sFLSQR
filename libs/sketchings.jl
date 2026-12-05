using SparseArrays;
using LinearAlgebra;

"""Prepare a sketching operator based on the input S. 

If S is a symbol, generate a random sketching matrix of the specified type.
If S is a matrix, return a function that applies the matrix. 
If S is already a function, return it as is."""
function generateSketch(S, maxiter, n, ::Type{F} = Float64) where F
    if S isa Symbol
        if S == :countsketch
            s = 2 * maxiter + 1
            return countsketch(s, n, F)
        elseif S == :gaussian
            s = 2 * maxiter + 1
            return gaussian(s, n, F)
        elseif S == :rademacher
            s = 2 * maxiter + 1
            return rademacher(s, n, F)
        else
            error("Unsupported sketch type. Supported types are :countsketch, :gaussian, :rademacher")
        end
    end

    if S isa AbstractArray
        SF = F.(S)
        return x -> SF * x
    end

    # The base case assumes that S is already a function
    return x -> F.(S(x))
end

"""Generate a countsketch matrix of size s x n."""
function countsketch(s, n, ::Type{F} = Float64) where F
    h = rand(1:s, n);
    s_vec = F.(2 .* rand(0:1, n) .- 1);
    S = sparse(h, 1:n, s_vec, s, n);
    return x -> S * x
end

"""Generate a Gaussian random matrix of size s x n."""
function gaussian(s, n, ::Type{F} = Float64) where F
    S = randn(F, s, n) / sqrt(F(s))
    return x -> S * x
end

"""Generate a Rademacher random matrix of size s x n."""
function rademacher(s, n, ::Type{F} = Float64) where F
    S = F.(2 .* rand(0:1, s, n) .- 1) / sqrt(F(s))
    return x -> S * x
end

export countsketch, gaussian, rademacher
