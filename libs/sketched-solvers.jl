using IterativeSolvers
using LinearAlgebra

export sflsqr, sflsmr

function sflsmr(A::AbstractMatrix, b::AbstractVector, S; maxiter=1000, tol=1e-6, korth = 2, xtrunc = x -> x, 
                verbose = false, log = false, xex = nothing)
    m = length(b)

    # Initialize variables
    W = zeros(m, maxiter)
    W[:, 1] = b / norm(b)
    y = []

    adjointA = A';

    z = adjointA * W[:, 1]
    n = length(z)

    # Convergence related variables, needed only if log = true
    if log
        trueres = zeros(maxiter)
        err = zeros(maxiter)
        sols = zeros(n, maxiter) 
    end
    res = zeros(maxiter)

    # Generate the sketching operator
    Sop = generateSketch(S, maxiter, n)
    
    # Step 1: Compute the sketch A^T b
    nrm_b = norm(b)
    sb = Sop(z) * nrm_b
    
    mS = length(sb)

    sAZ = zeros(mS, maxiter+1)
    Z = zeros(n, maxiter)
    x = zeros(n)

    Atw = zeros(n, maxiter+1)
    Atw[:, 1] = z
    H = zeros(maxiter+1, maxiter)
    T = zeros(maxiter+1, maxiter)
    
    history = ConvergenceHistory()

    sAZ[:, 1] = sb / nrm_b
    
    # Step 3: Main loop of FLSQR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end

        if log; history.mtvps+= 1; end

        # Step 3b: Make it orthogonal against a selection of previous vectors
        for j in max(1, iter - korth) : iter
            T[j,iter] = dot(Z[:,j], z)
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

        if log; history.mvps += 1; end

        # Step 3h: Reorthogonalize against a selection of previous vectors
        for j in max(1, iter - korth) : iter
            H[j,iter] = dot(W[:, j], w)
            w -= H[j,iter] * W[:, j]
        end

        # Step 3i: Truncation for the vector w, if necessary. Also normalize it to avoid 
        # overflows / underflows.
        H[iter+1, iter] = norm(w)
        w = w / H[iter+1, iter]
        z = adjointA * w

        # # Step 3l: Update the basis W
        if iter < maxiter
            W[:, iter + 1] = w
        end

        Atw[:, iter+1] = z

        # Step 3f: Sketch the action of A
        sAZ[:, iter+1] = Sop(Atw[:, iter+1])

        # Step 3g: Compute the sketched least square solution at this iteration
        y = (sAZ[:, 1:iter+1] * H[1:iter+1, 1:iter]) \ sb;
       
        res[iter] = norm(sb - sAZ[:, 1:iter] * y)

        if log
            trueres[iter] = norm(b - A * (Z[:, 1:iter] * y)) # / norm(b)

            sols[:, iter] = Z[:, 1:iter] * y
            if xex !== nothing
                err[iter] = norm(sols[:, iter] - xex) # / norm(xex)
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
        history.data[:sols] = sols[:, 1 : length(y)]
        history.data[:basis] = Z[:, 1 : length(y)];

        if xex !== nothing
            history.data[:err] = err[1 : length(y)]
        end
        
        return x, history
    else
        return x
    end
end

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
function sflsqr(A::AbstractMatrix, b::AbstractVector, S; maxiter=1000, tol=1e-6, korth = 2, xtrunc = x -> x, 
                verbose = false, log = false, xex = nothing)

    m = length(b)

    adjointA = A';

    # Initialize variables
    W = zeros(m, maxiter)

    W[:, 1] = b / norm(b)
    y = []

    # z = A(W[:, 1], "transp")
    z = adjointA * W[:, 1]
    n = length(z)

    # Convergence related variables, needed only if log = true
    if log
        trueres = zeros(maxiter)
        err = zeros(maxiter)
        sols = zeros(n, maxiter) 
    end
    res = zeros(maxiter)

    # Generate the sketching operator
    Sop = generateSketch(S, maxiter, m)

    # Step 1: Compute the sketch of b
    sb = Sop(b)
    mS = length(sb)

    sAZ = zeros(mS, maxiter+1)
    Z = zeros(n, maxiter)
    x = zeros(n)
    H = zeros(maxiter+1, maxiter)
    T = zeros(maxiter+1, maxiter)
    
    history = ConvergenceHistory()
    
    # Step 3: Main loop of FLSQR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end
        if log; history.mtvps+= 1; end

        # Step 3b: Make it orthgonal against a selection of previous vectors
        for j in max(1, iter - korth) : iter
            T[j,iter] = dot(Z[:,j], z)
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

        sAZ[:, iter] = Sop(w)


        if log; history.mvps += 1; end

        # Step 3h: Reorthogonalize against a selection of previous vectors
        for j in max(1, iter - korth) : iter
            H[j,iter] = dot(W[:, j], w)
            w -= H[j,iter] * W[:, j]
        end

        # Step 3i: Truncation for the vector w, if necessary. Also normalize it to avoid 
        # overflows / underflows.
        H[iter+1, iter] = norm(w)
        w = w / H[iter+1, iter]

        z = adjointA * w

        # # Step 3l: Update the basis W
        if iter < maxiter
            W[:, iter + 1] = w
        end

        # Step 3g: Compute the sketched least square solution at this iteration
        y = sAZ[:, 1:iter] \ sb;
        res[iter] = norm(sb - sAZ[:, 1:iter] * y) # / nrm_sb

        if log
            trueres[iter] = norm(b - A * (Z[:, 1:iter] * y)) # / norm(b)

            sols[:, iter] = Z[:, 1:iter] * y
            if xex !== nothing
                err[iter] = norm(sols[:, iter] - xex) # / norm(xex)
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
        history.data[:sols] = sols[:, 1 : length(y)]
        history.data[:basis] = Z[:, 1 : length(y)];

        if xex !== nothing
            history.data[:err] = err[1 : length(y)]
        end
        
        return x, history
    else
        return x
    end
end
