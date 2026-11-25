using IterativeSolvers
using LinearAlgebra


"""
    flsqr(A, b; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the FLSQR method: flexible Golub-Kahan
    factorization (2.5) with full orthogonalization, and exact solution of the projected problem.
    The new vector A' w_k is orthogonalized against the vectors p_j (before the application of τ),
    so that A' W_k = P_k T_k and A Z_k = W_{k+1} H_{k+1,k} with Z_k = τ(P_k).

# Parameters:
 - A : matrix
    The matrix A in the least squares problem (any object supporting A * x and A' * y).
 - b : vector
    The right-hand side vector in the least squares problem.
 - maxiter : int, optional
    Maximum number of iterations (default is 1000).
 - tol : float, optional
    Tolerance for convergence (default is 1e-6).
 - xtrunc : function, optional
    The operator τ applied to the new basis vector (default: identity).
 - xtrunc_update : function (x, iter) -> new xtrunc (or nothing), optional
    Called at the end of each iteration with the current iterate, to allow for
    iteration-dependent flexible preconditioning (e.g., IRLS weights for TV).
 - timings : nothing or Dict{Symbol, Any}, optional
    If a Dict is given, per-component timings are accumulated in it (see libs/timing.jl).
 - log : bool, optional
    If true, also return a ConvergenceHistory with true residuals, all the iterates (:sols),
    the basis Z (:basis) and the errors (if xex is given).

# Returns:
 - x : vector
    The solution to the least squares problem.
 - history: ConvergenceHistory
    Convergence history, only returned if log is true.
"""
function flsqr(A::AbstractMatrix, b::AbstractVector; maxiter=1000, tol=1e-6, xtrunc = x -> x,
               xtrunc_update = nothing, timings = nothing,
               verbose = false, log = false, xex = nothing)
    t_start = _tic()
    m = length(b)

    # Step 1: Initialize variables
    W = zeros(m, maxiter+1)
    res = zeros(maxiter)
    trueres = zeros(maxiter)
    err = zeros(maxiter)
    W[:, 1] = b / norm(b)
    y = Float64[]

    adjointA = A'

    # We perform the first step immediately to find out n
    t = _tic()
    z = convert(Vector{Float64}, adjointA * W[:, 1])
    _toc!(timings, :rmatvec, t)
    n = length(z)

    Z = zeros(n, maxiter)
    P = zeros(n, maxiter)
    H = zeros(maxiter + 1, maxiter)

    if log
        sols = zeros(n, maxiter)
    end

    history = ConvergenceHistory()

    # Step 2: Main loop of FLSQR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end

        # Step 2a: Apply A' to the last vector in W; at step 1, this has already been computed
        # in the initialization phase.
        if iter > 1
            t = _tic()
            z = convert(Vector{Float64}, adjointA * W[:, iter])
            _toc!(timings, :rmatvec, t)
        end

        if log; history.mtvps+= 1; end

        # Step 2b: Make it orthogonal against all the previous vectors p_j, and normalize it
        t = _tic()
        for j in 1 : iter - 1
            pj = view(P, :, j)
            s = dot(pj, z)
            axpy!(-s, pj, z)
        end
        z ./= norm(z)
        P[:, iter] = z
        _toc!(timings, :orth, t)

        # Step 2c: Apply τ to p_k (and normalize, to avoid overflows / underflows)
        t = _tic()
        z = xtrunc(z)
        z = z / norm(z)
        _toc!(timings, :tau, t)

        # Step 2d: Add the new vector to the basis Z
        Z[:, iter] = z

        # Step 2e: Apply A to the last vector in Z
        t = _tic()
        w = convert(Vector{Float64}, A * z)
        _toc!(timings, :matvec, t)

        if log; history.mvps += 1; end

        # Step 2g: Orthogonalize against all the previous vectors w_j
        t = _tic()
        for j in 1 : iter
            wj = view(W, :, j)
            H[j,iter] = dot(wj, w)
            axpy!(-H[j,iter], wj, w)
        end

        # Step 2h: Normalize w and update the basis W
        H[iter+1, iter] = norm(w)
        w ./= H[iter+1, iter]
        W[:, iter + 1] = w
        _toc!(timings, :orth, t)

        # Step 2l: Solve the projected least squares problem at this iteration
        t = _tic()
        sb = zeros(iter+1); sb[1] = norm(b)
        Hk = H[1 : (iter + 1), 1:iter]
        y = Hk \ sb;
        res[iter] = norm(sb - Hk * y) # / norm(sb)
        _toc!(timings, :lssolve, t)

        if log || xtrunc_update !== nothing
            t = _tic()
            xcur = view(Z, :, 1:iter) * y
            _toc!(timings, :xk, t)
        end

        if log
            trueres[iter] = norm(b - A * xcur) # / norm(b)
            sols[:, iter] = xcur
            if xex !== nothing
                err[iter] = norm(xex - xcur) # / norm(xex)
            end
        end

        # Step 2m: Iteration-dependent flexibility (e.g., IRLS weights from the current iterate)
        if xtrunc_update !== nothing
            t = _tic()
            new_xtrunc = xtrunc_update(xcur, iter)
            if new_xtrunc !== nothing
                xtrunc = new_xtrunc
            end
            _toc!(timings, :update, t)
        end

        _push_cumtime!(timings, t_start)

        if verbose
            println("Iteration $iter: residual = $(res[iter])")
        end

        if res[iter] < tol * norm(sb)
            if verbose
                println("Converged at iteration $iter with residual $(res[iter])")
            end

            if log; history.isconverged = true; end

            break
        end
    end

    # Step 3: Compute the final solution
    t = _tic()
    x = Z[:, 1 : length(y)] * y
    _toc!(timings, :xk, t)

    if log
        history.data[:sresnorm] = res[1 : length(y)]
        history.data[:resnorm] = trueres[1 : length(y)]
        history.data[:sols] = sols[:, 1 : length(y)]
        history.data[:basis] = Z[:, 1 : length(y)]

        if xex !== nothing
            history.data[:err] = err[1 : length(y)]
        end

        return x, history
    else
        return x
    end
end

export flsqr
