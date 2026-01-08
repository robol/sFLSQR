using IterativeSolvers
using LinearAlgebra

export sflsqr, sflsmr

function sflsmr(A, b, S; kwargs...)
    return sflsqr(A, b, S; project = true, kwargs...)
end

"""
    sflqr(A, b, S; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the sketched FLSQR method.

# Parameters:

- A : matrix
    The matrix A in the least squares problem.

- b : vector
    The right-hand side vector in the least squares problem.
"""
# function sflsqr(A::AbstractMatrix, b, S; project = false, maxiter=1000, tol=1e-6, xtrunc = x -> x, btrunc = b -> b, verbose = false, log = false, xex = nothing)
#     function handle(v, tflag)
#         if tflag == "transp"
#             return A' * v
#         end
#         if tflag == "notransp"
#             return A * v
#         end

#         error("Unsupported tflag passed: should be either \"transp\" or \"notransp\"");
#     end

#     return sflsqr(handle, b, S; project = project, maxiter=maxiter, tol=tol, xtrunc = xtrunc, btrunc = btrunc, 
#        verbose = verbose, log = log, xex = xex)
# end

"""
    sflqr(A, b, S; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the sketched FLSQR method.

# Parameters:

- A : matrix
    The matrix A in the least squares problem.

- b : vector
    The right-hand side vector in the least squares problem.

- S : sketching
    The sketching matrix, or a function implementing the sketching operation. Can optonally be 
    oen of :countsketch, :gaussian, :rademacher to generate a random sketching matrix.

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
function sflsqr(A::AbstractMatrix, b::AbstractVector, S; project = false, maxiter=1000, tol=1e-6, korth = 2, xtrunc = x -> x, btrunc = b -> b, verbose = false, log = false, xex = nothing)
    m = length(b)

    # Initialize variables
    W = zeros(m, maxiter)
    res = zeros(maxiter)
    trueres = zeros(maxiter)
    err = zeros(maxiter)

    W[:, 1] = b / norm(b)
    y = []

    # z = A(W[:, 1], "transp")
    z = A' * W[:, 1]
    n = length(z)

    # Generate the sketching operator
    if project
        Sop = generateSketch(S, maxiter, n)
    else
        Sop = generateSketch(S, maxiter, m)
    end

    # Step 1: Compute the sketch of b, or of A^T b if we are in the projected case
    if project
        nrm_b = norm(b)
        sb = Sop(z) * nrm_b
    else
        sb = Sop(b)
    end

    mS = length(sb)
    nrm_sb = norm(sb)

    sAZ = zeros(mS, maxiter+1)
    Z = zeros(n, maxiter)
    x = zeros(n)

    Atw = zeros(n, maxiter+1)
    Atw[:, 1] = z
    H = zeros(maxiter+1, maxiter)
    T = zeros(maxiter+1, maxiter)
    
    history = ConvergenceHistory()

    if project
        # For the projected case we sketch the action of A' on W, so that we 
        # can use it to reconstruct S * A' * A * Z at a later stage. 
        sAZ[:, 1] = sb / nrm_b
    end
    
    # Step 3: Main loop of FLSQR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end

        if log; history.mtvps+= 1; end

        # Step 3b: Make it orthgonal against a selection of previous vectors
        for j in max(1, iter - korth) : iter
            T[j,iter] = Z[:,j]' * z
            z -= T[j,iter] * Z[:, j]
        end

        # Step 3c: Truncation for the vector z, if necessary        
        z /= norm(z)
        z = xtrunc(z)

        # Step 3d: Add the new vector to the basis Z
        Z[:, iter] = z

        # Step 3e: Apply A to the last vector in Z
        # w = A(Z[:, iter], "notransp")
        w = A * Z[:, iter]

        if ! project
            sAZ[:, iter] = Sop(w)
        end

        if log; history.mvps += 1; end

        # Step 3h: Reorthogonalize against a selection of previous vectors
        for j in max(1, iter - korth) : iter
            H[j,iter] = W[:, j]' * w
            w -= H[j,iter] * W[:, j]
        end

        # Step 3i: Truncation for the vector w, if necessary. Also normalize it to avoid 
        # overflows / underflows.
        w = btrunc(w)
        H[iter+1, iter] = norm(w)
        w = w / H[iter+1, iter]
        # z = A(w, "transp")
        z = A' * w

        # # Step 3l: Update the basis W
        if iter < maxiter
            W[:, iter + 1] = w
        end

        Atw[:, iter+1] = z

        # Step 3f: Sketch the action of A
        if project
            sAZ[:, iter+1] = Sop(Atw[:, iter+1])
        end

        # Step 3g: Compute the sketched least square solution at this iteration
        if project
            y = (sAZ[:, 1:iter+1] * H[1:iter+1, 1:iter]) \ sb;
            # y = sAZ[:, 1:iter] \ sb;
        else
            y = sAZ[:, 1:iter] \ sb;
        end
        res[iter] = norm(sb - sAZ[:, 1:iter] * y) # / nrm_sb

        if log
            # trueres[iter] = norm(b - A(Z[:, 1:iter] * y, "notransp")) # / norm(b)
            trueres[iter] = norm(b - A * (Z[:, 1:iter] * y)) # / norm(b)

            if xex !== nothing
                err[iter] = norm(Z[:, 1:iter] * y - xex) # / norm(xex)
            end
        end

        if verbose
            println("Iteration $iter: residual = $(res[iter])")
        end

        if res[iter] < tol
            if verbose
                println("Converged at iteration $iter with residual $(res[iter])")
            end

            if log; history.isconverged = true; end

            break
        end
    end

    # Step 4: Compute the final solution
    x = Z[:, 1 : length(y)] * y
    
    if log
        history.data[:sresnorm] = res[1 : length(y)]
        history.data[:resnorm] = trueres[1 : length(y)]

        if xex !== nothing
            history.data[:err] = err[1 : length(y)]
        end
        
        return x, history
    else
        return x
    end
end
