using IterativeSolvers
using LinearAlgebra

# function flsqr(A::AbstractMatrix, b; maxiter=1000, tol=1e-6, xtrunc = x -> x, btrunc = b -> b, verbose = false, log = false, xex = nothing)
#     function handle(v, tflag)
#         if tflag == "transp"
#             return A' * v
#         end
#         if tflag == "notransp"
#             return A * v
#         end

#         error("Unsupported tflag passed: should be either \"transp\" or \"notransp\"");
#     end

#     return flsqr(handle, b; maxiter=maxiter, tol=tol, xtrunc = xtrunc, btrunc = btrunc, 
#         verbose = verbose, log = log, xex = xex)
# end


"""
    flsqr(A, b; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the FLSQR method.

# Parameters:
 - A : matrix
    The matrix A in the least squares problem.
 - b : vector
    The right-hand side vector in the least squares problem.
 - k : int
    The number of iterations to perform.
 - maxiter : int, optional
    Maximum number of iterations (default is 1000).
 - tol : float, optional
    Tolerance for convergence (default is 1e-6).

# Returns:
 - x : vector
    The solution to the least squares problem.
 - history: vector
    Convergence history, only returned if log is true.
"""
function flsqr(A::AbstractMatrix, b::AbstractVector; maxiter=1000, tol=1e-6, xtrunc = x -> x, btrunc = b -> b, verbose = false, log = false, xex = nothing)
    # m, n = size(A)
    m = length(b)
    
    # Step 1: Initialize variables
    W = zeros(m, maxiter+1)
    res = zeros(maxiter)
    trueres = zeros(maxiter)
    err = zeros(maxiter)
    W[:, 1] = b / norm(b)
    y = []

    # We perform the first step immediately to find out n
    # z = A(W[:, 1], "transp")
    z = A' * W[:, 1]
    n = length(z)

    Z = zeros(n, maxiter)   
    x = zeros(n)

    H = zeros(maxiter + 1, maxiter)

    history = ConvergenceHistory()
    
    # Step 2: Main loop of FLSQR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end

        # Step 2a: Apply A' to the last vector in W; at step 1, this has already been computed 
        # in the initialization phase.
        if iter > 1
            # z = A(W[:, iter], "transp")
            z = A' * W[:, iter]
        end

        if log; history.mtvps+= 1; end

        # Step 2b: Make it orthgonal against a selection of previous vectors
        for j in 1 : iter
            z -= (Z[:, j]' * z) * Z[:, j]
        end

        # Step 2c: Truncation for the vector z, if necessary
        z = xtrunc(z)
        z = z / norm(z)

        # Step 2d: Add the new vector to the basis Z
        Z[:, iter] = z

        # Step 2e: Apply A to the last vector in Z
        # w = A(Z[:, iter], "notransp")
        w = A* Z[:, iter]

        if log; history.mvps += 1; end

        # Step 2g: Reorthogonalize against a selection of previous vectors
        for j in 1 : iter
            H[j,iter] = W[:, j]' * w
            w -= H[j,iter] * W[:, j]
        end

        # Step 2h: Truncation for the vector w, if necessary. Also normalize it to avoid 
        # overflows / underflows.
        # w = btrunc(w)
        H[iter+1, iter] = norm(w)
        w = w / H[iter+1, iter]

        # Step 2i: Update the basis W
        W[:, iter + 1] = w
       
        # Step 2l: Compute the sketched least square solution at this iteration (FIXME: This is the 
        # most expensive way of doing it, obviously)
        sb = W[:, 1:iter+1]' * b
        y = H[1 : (iter + 1), 1:iter] \ sb;
        res[iter] = norm(sb - H[1:(iter+1), 1:iter] * y) # / norm(sb)

        if log
            trueres[iter] = norm(b - A * (Z[:, 1:iter] * y)) # / norm(b)
            if xex !== nothing
                err[iter] = norm(xex - Z[:, 1:iter] * y) # / norm(xex)
            end
        end

        if verbose
            println("Iteration $iter: residual = $(res[iter])")
        end

        #println("Residual computed:")
        #println(res[iter])

        if res[iter] < tol * norm(sb)
            if verbose
                println("Converged at iteration $iter with residual $(res[iter])")
            end

            if log; history.isconverged = true; end

            break
        end
    end

    # Step 3: Compute the final solution
    x = Z[:, 1 : length(y)] * y
    
    if log
        history.data[:sresnorm] = res[1 : length(y)]
        history.data[:resnorm] = trueres[1 : length(y)]

        if x !== nothing
            history.data[:err] = err[1 : length(y)]
        end
        
        return x, history
    else
        return x
    end
end

export flsqr