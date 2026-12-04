using IterativeSolvers
using LinearAlgebra

export sflsqr, sflsmr

#
# Shared optional keyword arguments of sflsqr and sflsmr (and flsqr in flsqr.jl):
#
#  - korth = 2: number of previous vectors used in the partial orthogonalization (window ℓ).
#
# The new vector A' w_k is orthogonalized against the last korth vectors p_j *before* the
# application of τ, as in the flexible Golub-Kahan factorization, so that the relations (2.7)
# hold with banded T and H.
# At iteration k, these two orthogonalization loops use min(korth, k - 1) and
# min(korth + 1, k) projection dot products, respectively, plus two vector norm evaluations.
# For k > korth, this is 2 korth + 1 projection dot products plus two norms. This count
# excludes norms in the stopping test and work inside τ, sketching, and the projected solve.
#
#  - xtrunc_update = nothing, or a function (x, iter) -> τ_new. If provided, it is called at the
#    end of each iteration with the current approximate solution x_k = Z_k y_k, and the returned
#    function (if not nothing) replaces xtrunc from the next iteration on. This allows for
#    iteration-dependent flexible preconditioning, e.g., IRLS weights for TV or ℓp penalties.
#    Note that this requires forming x_k at each iteration (O(nk) flops).
#
#  - timings = nothing or a Dict{Symbol, Any}: per-component timings, see libs/timing.jl.
#
#  - store_p = false: if true (and log = true), all the vectors p_j are stored and returned in
#    history.data[:pbasis] (n x k), e.g. to study the conditioning of P_k. Not needed otherwise.
#
# Storage: only the last korth + 1 vectors w_j and the last korth vectors p_j are
# kept, in circular buffers. The basis Z_k (n x k) is stored in full, since it is needed to form
# the solution x_k = Z_k y_k; the sketched matrices are s x k.
#

"""
    sflsmr(A, b, S; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the sketched FLSMR method, i.e.,
    minimizing ||S A^T (A Z_k y - b)||_2 over the basis Z_k built by the flexible Golub-Kahan
    process with partial orthogonalization. S acts on vectors of length n = size(A, 2): it can
    be a matrix, a function, or one of :countsketch, :gaussian, :rademacher (with 2 maxiter + 1
    rows). See sflsqr for the other keyword arguments.

    The relative convergence test is ||S A^T (b - A x_k)||_2 < tol * ||S A^T b||_2.
    Set tol = 0 to disable this test. With log = true, history.data[:sresnorm] contains
    the absolute sketched normal-residual norms, and history.data[:resnorm] contains
    the explicitly computed data-space residual norms ||b - A x_k||_2. The discrepancy
    principle uses the latter with the noise norm δe and threshold η * δe. Its diagnostic
    is separate from the sketched normal-residual convergence test. For an unmatched
    backprojector, A^T in the sketched test denotes the supplied adjoint action.
"""
function sflsmr(A::AbstractMatrix, b::AbstractVector, S; maxiter=1000, tol=1e-6, korth = 2, xtrunc = x -> x,
                xtrunc_update = nothing, timings = nothing,
                verbose = false, log = false, xex = nothing, store_p = false)
    korth >= 1 || error("korth must be at least 1")
    t_start = _tic()
    m = length(b)

    # Circular buffer with the last korth + 1 vectors w_j: w_j is stored in column mod1(j, nW)
    nW = korth + 1
    Wb = zeros(m, nW)
    Wb[:, 1] = b / norm(b)
    y = Float64[]

    adjointA = A';

    t = _tic()
    z = convert(Vector{Float64}, adjointA * Wb[:, 1])
    _toc!(timings, :rmatvec, t)
    n = length(z)

    # Convergence related variables, needed only if log = true
    if log
        trueres = zeros(maxiter)
        err = zeros(maxiter)
        sols = zeros(n, maxiter)
    end
    if log && store_p
        Pfull = zeros(n, maxiter)   # all the vectors p_j (only for analysis: n x maxiter storage)
    end
    res = zeros(maxiter)

    # Generate the sketching operator, and compute the sketch of A^T b
    t = _tic()
    Sop = generateSketch(S, maxiter, n)
    nrm_b = norm(b)
    sb = Sop(z) * nrm_b
    nrm_sb = norm(sb)
    _toc!(timings, :sketch, t)

    mS = length(sb)

    # sAZ[:, j] contains S A^T w_j
    sAZ = zeros(mS, maxiter+1)
    sAZ[:, 1] = sb / nrm_b
    Z = zeros(n, maxiter)
    Pb = zeros(n, korth)   # circular buffer with the last korth vectors p_j
    H = zeros(maxiter+1, maxiter)
    T = zeros(maxiter+1, maxiter)

    history = ConvergenceHistory()

    # Step 3: Main loop of sFLSMR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end
        if log; history.mtvps+= 1; end

        # Step 3b: Make it orthogonal against the last korth vectors p_j (before the application of τ)
        t = _tic()
        for j in max(1, iter - korth) : iter - 1
            vj = view(Pb, :, mod1(j, korth))
            T[j,iter] = dot(vj, z)
            axpy!(-T[j,iter], vj, z)
        end

        T[iter, iter] = norm(z)
        z ./= T[iter, iter]
        Pb[:, mod1(iter, korth)] = z
        if log && store_p; Pfull[:, iter] = z; end
        _toc!(timings, :orth, t)

        # Step 3c: Apply τ to p_k
        t = _tic()
        z = xtrunc(z)
        _toc!(timings, :tau, t)

        # Step 3d: Add the new vector to the basis Z
        Z[:, iter] = z

        # Step 3e: Apply A to the last vector in Z
        t = _tic()
        w = convert(Vector{Float64}, A * z)
        _toc!(timings, :matvec, t)

        if log; history.mvps += 1; end

        # Step 3h: Orthogonalize against the last korth + 1 vectors w_j
        t = _tic()
        for j in max(1, iter - korth) : iter
            wj = view(Wb, :, mod1(j, nW))
            H[j,iter] = dot(wj, w)
            axpy!(-H[j,iter], wj, w)
        end

        # Step 3i: Normalize w and store it in the circular buffer
        H[iter+1, iter] = norm(w)
        w ./= H[iter+1, iter]
        Wb[:, mod1(iter + 1, nW)] = w
        _toc!(timings, :orth, t)

        # Step 3l: Apply A^T to the new vector w (needed for the next basis vector as well)
        t = _tic()
        z = convert(Vector{Float64}, adjointA * w)
        _toc!(timings, :rmatvec, t)

        # Step 3f: Sketch the action of A^T
        t = _tic()
        sAZ[:, iter+1] = Sop(z)
        _toc!(timings, :sketch, t)

        # Step 3g: Compute the sketched least square solution at this iteration, using
        # S A^T A Z_k = S A^T W_{k+1} H_{k+1,k}
        t = _tic()
        sAH = sAZ[:, 1:iter+1] * H[1:iter+1, 1:iter]
        y = sAH \ sb;

        # Sketched normal equations residual ||S A^T (b - A Z y)||
        res[iter] = norm(sb - sAH * y)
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
                err[iter] = norm(sols[:, iter] - xex) # / norm(xex)
            end
        end

        # Step 3m: Iteration-dependent flexibility (e.g., IRLS weights from the current iterate)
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
            println("Iteration $iter: sketched normal residual = $(res[iter])")
        end

        if res[iter] < tol * nrm_sb
            if verbose
                println("Converged at iteration $iter with sketched normal residual $(res[iter])")
            end

            if log; history.isconverged = true; end

            break
        end
    end

    # Step 4: Compute the final solution
    t = _tic()
    x = Z[:, 1 : length(y)] * y
    _toc!(timings, :xk, t)

    if log
        history.data[:sresnorm] = res[1 : length(y)]
        history.data[:resnorm] = trueres[1 : length(y)]
        history.data[:sols] = sols[:, 1 : length(y)]
        history.data[:basis] = Z[:, 1 : length(y)];
        if store_p; history.data[:pbasis] = Pfull[:, 1 : length(y)]; end

        if xex !== nothing
            history.data[:err] = err[1 : length(y)]
        end

        return x, history
    else
        return x
    end
end

"""
    sflsqr(A, b, S; kwargs) -> x, [history]

    Solve the least squares problem min ||Ax - b||_2 using the sketched FLSQR method, i.e.,
    minimizing ||S (A Z_k y - b)||_2 over the basis Z_k built by the flexible Golub-Kahan
    process with partial orthogonalization.

# Parameters:

- A : matrix
    The matrix A in the least squares problem.

- b : vector
    The right-hand side vector in the least squares problem.

- S : sketching
    The sketching matrix (acting on vectors of length m = length(b)), or a function implementing
    the sketching operation. Can optionally be one of :countsketch, :gaussian, :rademacher to
    generate a random sketching matrix with 2 maxiter + 1 rows.

- maxiter : int, optional
    Maximum number of iterations (default is 1000).

- tol : float, optional
    Relative tolerance for ||S (b - A x_k)||_2 < tol * ||S b||_2 (default is 1e-6).
    Set tol = 0 to disable this test.

- korth, xtrunc, xtrunc_update, timings: see the comment at the top of this file.

# Returns:

- x : vector
    The solution to the least squares problem.

- history: ConvergenceHistory
    Convergence history, only returned if log is true. history.data[:sresnorm] stores
    absolute sketched residual norms ||S (b - A x_k)||_2, and history.data[:resnorm]
    stores explicitly computed data-space residual norms ||b - A x_k||_2.
"""
function sflsqr(A::AbstractMatrix, b::AbstractVector, S; maxiter=1000, tol=1e-6, korth = 2, xtrunc = x -> x,
                xtrunc_update = nothing, timings = nothing,
                verbose = false, log = false, xex = nothing, store_p = false)
    korth >= 1 || error("korth must be at least 1")
    t_start = _tic()

    m = length(b)

    adjointA = A';

    # Circular buffer with the last korth + 1 vectors w_j: w_j is stored in column mod1(j, nW)
    nW = korth + 1
    Wb = zeros(m, nW)
    Wb[:, 1] = b / norm(b)
    y = Float64[]

    t = _tic()
    z = convert(Vector{Float64}, adjointA * Wb[:, 1])
    _toc!(timings, :rmatvec, t)
    n = length(z)

    # Convergence related variables, needed only if log = true
    if log
        trueres = zeros(maxiter)
        err = zeros(maxiter)
        sols = zeros(n, maxiter)
    end
    if log && store_p
        Pfull = zeros(n, maxiter)   # all the vectors p_j (only for analysis: n x maxiter storage)
    end
    res = zeros(maxiter)

    # Generate the sketching operator, and compute the sketch of b
    t = _tic()
    Sop = generateSketch(S, maxiter, m)
    sb = Sop(b)
    nrm_sb = norm(sb)
    _toc!(timings, :sketch, t)
    mS = length(sb)

    sAZ = zeros(mS, maxiter)
    Z = zeros(n, maxiter)
    Pb = zeros(n, korth)   # circular buffer with the last korth vectors p_j
    H = zeros(maxiter+1, maxiter)
    T = zeros(maxiter+1, maxiter)

    history = ConvergenceHistory()

    # Step 3: Main loop of sFLSQR algorithm
    for iter in 1 : maxiter
        if log; history.iters += 1; end
        if log; history.mtvps+= 1; end

        # Step 3b: Make it orthogonal against the last korth vectors p_j (before the application of τ)
        t = _tic()
        for j in max(1, iter - korth) : iter - 1
            vj = view(Pb, :, mod1(j, korth))
            T[j,iter] = dot(vj, z)
            axpy!(-T[j,iter], vj, z)
        end

        T[iter, iter] = norm(z)
        z ./= T[iter, iter]
        Pb[:, mod1(iter, korth)] = z
        if log && store_p; Pfull[:, iter] = z; end
        _toc!(timings, :orth, t)

        # Step 3c: Apply τ to p_k
        t = _tic()
        z = xtrunc(z)
        _toc!(timings, :tau, t)

        # Step 3d: Add the new vector to the basis Z
        Z[:, iter] = z

        # Step 3e: Apply A to the last vector in Z
        t = _tic()
        w = convert(Vector{Float64}, A * z)
        _toc!(timings, :matvec, t)

        # Step 3f: Sketch the action of A
        t = _tic()
        sAZ[:, iter] = Sop(w)
        _toc!(timings, :sketch, t)

        if log; history.mvps += 1; end

        # Step 3h: Orthogonalize against the last korth + 1 vectors w_j
        t = _tic()
        for j in max(1, iter - korth) : iter
            wj = view(Wb, :, mod1(j, nW))
            H[j,iter] = dot(wj, w)
            axpy!(-H[j,iter], wj, w)
        end

        # Step 3i: Normalize w and store it in the circular buffer
        H[iter+1, iter] = norm(w)
        w ./= H[iter+1, iter]
        Wb[:, mod1(iter + 1, nW)] = w
        _toc!(timings, :orth, t)

        # Step 3l: Apply A^T to the new vector w, to compute the next basis vector
        t = _tic()
        z = convert(Vector{Float64}, adjointA * w)
        _toc!(timings, :rmatvec, t)

        # Step 3g: Compute the sketched least square solution at this iteration
        t = _tic()
        sAZk = sAZ[:, 1:iter]
        y = sAZk \ sb;
        res[iter] = norm(sb - sAZk * y)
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
                err[iter] = norm(sols[:, iter] - xex) # / norm(xex)
            end
        end

        # Step 3m: Iteration-dependent flexibility (e.g., IRLS weights from the current iterate)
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
            println("Iteration $iter: sketched residual = $(res[iter])")
        end

        if res[iter] < tol * nrm_sb
            if verbose
                println("Converged at iteration $iter with sketched residual $(res[iter])")
            end

            if log; history.isconverged = true; end

            break
        end
    end

    # Step 4: Compute the final solution
    t = _tic()
    x = Z[:, 1 : length(y)] * y
    _toc!(timings, :xk, t)

    if log
        history.data[:sresnorm] = res[1 : length(y)]
        history.data[:resnorm] = trueres[1 : length(y)]
        history.data[:sols] = sols[:, 1 : length(y)]
        history.data[:basis] = Z[:, 1 : length(y)];
        if store_p; history.data[:pbasis] = Pfull[:, 1 : length(y)]; end

        if xex !== nothing
            history.data[:err] = err[1 : length(y)]
        end

        return x, history
    else
        return x
    end
end
