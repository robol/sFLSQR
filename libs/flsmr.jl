using IterativeSolvers
using LinearAlgebra


"""
    flsmr(A, b; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the FLSMR method: flexible Golub-Kahan
    factorization (2.5) with full orthogonalization, as in flsqr, but at each iteration the
    projected problem minimizes the norm of the normal equations residual,

        y_k = argmin ||A' (b - A Z_k y)||_2 = argmin ||T_{k+1} (β e_1 - H_{k+1,k} y)||_2,

    which follows from A Z_k = W_{k+1} H_{k+1,k} and A' W_{k+1} = P_{k+1} T_{k+1}, with P_{k+1}
    orthonormal and T_{k+1} upper triangular. This is the exact (non-sketched) counterpart of
    sflsmr. For τ = identity it computes the same iterates as LSMR (in exact arithmetic).

    The vector A' w_{k+1} needed for T_{k+1} is the same vector used to build p_{k+1}, so FLSMR
    has the same cost per iteration as FLSQR: one product with A, one with A', one application
    of τ, and the orthogonalization against all the previous vectors.

# Parameters: same as flsqr (maxiter, tol, xtrunc, xtrunc_update, timings, verbose, log, xex).
  The stopping test is ||A'(b - A x_k)|| < tol * ||A' b||.

# Returns:
 - x : vector
    The solution to the least squares problem.
 - history: ConvergenceHistory (only if log is true), with the fields :sresnorm (normal equations
   residual ||A'(b - A x_k)||), :resnorm (true residual ||b - A x_k||), :sols (all the iterates),
   :basis (Z) and :err (if xex is given).
"""
function flsmr(A::AbstractMatrix, b::AbstractVector; maxiter=1000, tol=1e-6, xtrunc = x -> x,
               xtrunc_update = nothing, timings = nothing,
               verbose = false, log = false, xex = nothing)
    F = _worktype(A, b)
    tol = F(tol)
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    length(b) == size(A, 1) || throw(DimensionMismatch("incompatible right-hand side"))
    if iszero(norm(b)) || maxiter == 0
        return _empty_flexible_result(A, b, log, xex; reason = iszero(norm(b)) ? :zero_rhs : :maxiter)
    end
    t_start = _tic()
    m = length(b)
    β = norm(b)

    W = zeros(F, m, maxiter+1)
    res = zeros(F, maxiter)
    trueres = zeros(F, maxiter)
    err = zeros(F, maxiter)
    W[:, 1] = b / β
    y = F[]

    adjointA = A'

    # First vector p_1 = A' w_1 / ||A' w_1||
    t = _tic()
    z = convert(Vector{F}, adjointA * W[:, 1])
    _toc!(timings, :rmatvec, t)
    n = length(z)
    iszero(norm(z)) && return _empty_flexible_result(A, b, log, xex; reason = :stationary)

    Z = zeros(F, n, maxiter)
    P = zeros(F, n, maxiter + 1)
    H = zeros(F, maxiter + 1, maxiter)
    T = zeros(F, maxiter + 1, maxiter + 1)

    t = _tic()
    T[1, 1] = norm(z)
    P[:, 1] = z / T[1, 1]
    _toc!(timings, :orth, t)

    if log
        sols = zeros(F, n, maxiter)
    end

    history = ConvergenceHistory()

    for iter in 1 : maxiter
        if log; history.iters += 1; history.mtvps += 1; end

        # Apply τ to p_k (and normalize)
        t = _tic()
        z = Vector{F}(xtrunc(P[:, iter]))
        if iszero(norm(z))
            history.data[:breakdown] = :zero_direction
            _toc!(timings, :tau, t)
            break
        end
        z = z / norm(z)
        _toc!(timings, :tau, t)
        Z[:, iter] = z

        # w = A z_k, orthogonalized against all the previous w_j
        t = _tic()
        w = convert(Vector{F}, A * z)
        _toc!(timings, :matvec, t)
        if log; history.mvps += 1; end

        wscale = zero(F)
        t = _tic()
        for j in 1 : iter
            wj = view(W, :, j)
            H[j, iter] = dot(wj, w)
            wscale += abs(H[j, iter])
            axpy!(-H[j, iter], wj, w)
        end
        H[iter+1, iter] = norm(w)
        wbreak = _breakdown(H[iter+1, iter], wscale)
        if wbreak
            H[iter+1, iter] = zero(F)
            fill!(w, zero(F))
        else
            w ./= H[iter+1, iter]
        end
        W[:, iter + 1] = w
        _toc!(timings, :orth, t)

        # A' w_{k+1}, orthogonalized against all the previous p_j: gives the column k+1 of T
        # and the vector p_{k+1} used at the next iteration
        t = _tic()
        z = wbreak ? zeros(F, n) : convert(Vector{F}, adjointA * w)
        _toc!(timings, :rmatvec, t)

        t = _tic()
        pscale = zero(F)
        for j in 1 : iter
            pj = view(P, :, j)
            T[j, iter+1] = dot(pj, z)
            pscale += abs(T[j, iter+1])
            axpy!(-T[j, iter+1], pj, z)
        end
        T[iter+1, iter+1] = norm(z)
        pbreak = _breakdown(T[iter+1, iter+1], pscale)
        if pbreak
            T[iter+1, iter+1] = zero(F)
        else
            P[:, iter+1] = z / T[iter+1, iter+1]
        end
        _toc!(timings, :orth, t)

        # Projected problem: min || T_{k+1} (β e_1 - H_{k+1,k} y) ||
        t = _tic()
        Tk = UpperTriangular(T[1:iter+1, 1:iter+1])
        rhs = β * T[1:iter+1, 1]
        TH = Tk * H[1:iter+1, 1:iter]
        y = _projected_solve(TH, rhs)
        res[iter] = norm(rhs - TH * y)
        _toc!(timings, :lssolve, t)

        if log || xtrunc_update !== nothing
            t = _tic()
            xcur = view(Z, :, 1:iter) * y
            _toc!(timings, :xk, t)
        end

        if log
            trueres[iter] = norm(b - A * xcur)
            sols[:, iter] = xcur
            if xex !== nothing
                err[iter] = norm(xex - xcur)
            end
        end

        # Iteration-dependent flexibility (e.g., IRLS weights from the current iterate)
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
            println("Iteration $iter: normal equations residual = $(res[iter])")
        end

        if wbreak || pbreak
            history.data[:breakdown] = wbreak ? :w : :p
            history.isconverged = res[iter] <= max(tol, 8eps(F)) * β * T[1, 1]
            break
        end

        if res[iter] < tol * β * T[1, 1]
            if verbose
                println("Converged at iteration $iter with residual $(res[iter])")
            end
            if log; history.isconverged = true; end
            break
        end
    end

    t = _tic()
    x = Z[:, 1 : length(y)] * y
    _toc!(timings, :xk, t)

    if log
        history.iters = length(y)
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

export flsmr
