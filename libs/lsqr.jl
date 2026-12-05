# This file contains a modified implementation of LSQR taken from IterativeSolvers.jl
# that optionally tracks the error at each iteration. This is done to allow a comparison
# with our own implementation, when the solution is known.

using Printf;
using IterativeSolvers;
using LinearAlgebra;

export lsqr_xex, lsqr_xex!

"""
    Adivtype(A, b)
Determine type of the division of an element of `b` against an element of `A`:
`typeof(one(eltype(b))/one(eltype(A)))`
"""
Adivtype(A, b) = typeof(one(eltype(b))/one(eltype(A)))

"""
    zerox(A, b)

Build a zeros vector similar to `b` of eltype `Adivtype(A,b)`.
"""
function zerox(A, b)
    T = Adivtype(A, b)
    x = similar(b, T, size(A, 2))
    fill!(x, zero(T))
    return x
end

"""
    lsqr_xex(A, b; kwargs...) -> x, [history]

Same as [`lsqr_xex!`](@ref), but allocates a solution vector `x` initialized with zeros.
"""
lsqr_xex(A, b; kwargs...) = lsqr_xex!(zerox(A, b), A, b; kwargs...)

"""
    lsqr_xex!(x, A, b; kwargs...) -> x, [history]

Minimizes ``\\|Ax - b\\|^2 + \\|damp*x\\|^2`` in the Euclidean norm. If multiple solutions
exists returns the minimal norm solution.

The method is based on the Golub-Kahan bidiagonalization process.
It is algebraically equivalent to applying CG to the normal equations
``(A^*A + λ^2I)x = A^*b`` but has better numerical properties,
especially if A is ill-conditioned.

# Arguments
- `x`: Initial guess, will be updated in-place;
- `A`: linear operator;
- `b`: right-hand side.

## Keywords

- `damp::Number = 0`: damping parameter.
- `atol::Number = 1e-6`, `btol::Number = 1e-6`: stopping tolerances. If both are
  1.0e-9 (say), the final residual norm should be accurate to about 9 digits.
  (The final `x` will usually have fewer correct digits,
  depending on `cond(A)` and the size of damp).
- `conlim::Number = 1e8`: stopping tolerance.  `lsmr` terminates if an estimate
  of `cond(A)` exceeds conlim.  For compatible systems Ax = b,
  conlim could be as large as 1.0e+12 (say).  For least-squares
  problems, conlim should be less than 1.0e+8.
  Maximum precision can be obtained by setting
  `atol` = `btol` = `conlim` = zero, but the number of iterations
  may then be excessive.
- `maxiter::Int = maximum(size(A))`: maximum number of iterations.
- `verbose::Bool = false`: print method information.
- `log::Bool = false`: output an extra element of type `ConvergenceHistory`
  containing extra information of the method execution.
- `debug_residual::Bool = false`: with `log = true`, explicitly compute the data
  residual at each iteration and store it as `:true_resnorm`. Disabled in benchmarks.
- `store_solutions::Bool = false`: with `log = true`, retain iterates as columns of
  `:sols`. Both diagnostic options are rejected when `timings` is supplied.
- `xex::Vector = []`: exact solution, to check the error at each iteration.

# Return values

**if `log` is `false`**

- `x`: approximated solution.

**if `log` is `true`**

- `x`: approximated solution.
- `ch`: convergence history.

**ConvergenceHistory keys**

- `:atol` => `::Real`: atol stopping tolerance.
- `:btol` => `::Real`: btol stopping tolerance.
- `:ctol` => `::Real`: ctol stopping tolerance.
- `:anorm` => `::Real`: anorm.
- `:rnorm` => `::Real`: rnorm.
- `:cnorm` => `::Real`: cnorm.
- `:resnom` => `::Vector`: residual norm at each iteration.
- `:err` => `::Vector`: error norm at each iteration (if xex was provided)
"""
function lsqr_xex!(x, A, b;
    maxiter::Int=maximum(size(A)), log::Bool=false,
    kwargs...
    )
    T = Adivtype(A, b)
    z = zero(T)
    history = ConvergenceHistory(partial=!log)
    for key in (:resnorm, :anorm, :rnorm, :cnorm, :err)
        IterativeSolvers.reserve!(real(T), history, key, maxiter)
    end
    lsqr_method!(history, x, A, b; maxiter=maxiter, kwargs...)
    if log
        sols = pop!(history.data, :sols, nothing)
        IterativeSolvers.shrink!(history)
        sols !== nothing && (history.data[:sols] = sols[:, 1:history.iters])
    end
    log ? (x, history) : x
end

#########################
# Method Implementation #
#########################

# Michael Saunders, Systems Optimization Laboratory,
# Dept of MS&E, Stanford University.
#
# Adapted for Julia by Timothy E. Holy with the following changes:
#    - Allow an initial guess for x
#    - Eliminate printing
#----------------------------------------------------------------------
function lsqr_method!(log::ConvergenceHistory, x, A, b;
    damp=0, atol=sqrt(eps(real(Adivtype(A,b)))), btol=sqrt(eps(real(Adivtype(A,b)))),
    conlim=real(one(Adivtype(A,b)))/sqrt(eps(real(Adivtype(A,b)))),
    maxiter::Int=maximum(size(A)), verbose::Bool=false, xex::Vector=[],
    timings=nothing, debug_residual=false, store_solutions=false
    )
    timings_start = _tic()
    verbose && @printf("=== lsqr ===\n%4s\t%7s\t\t%7s\t\t%7s\t\t%7s\n","iter","resnorm","anorm","cnorm","rnorm")
    # Sanity-checking
    m = size(A,1)
    n = size(A,2)
    (debug_residual || store_solutions) && log isa IterativeSolvers.PartialHistory && throw(ArgumentError("debug diagnostics require log=true"))
    timings !== nothing && (debug_residual || store_solutions) && throw(ArgumentError("debug diagnostics must be disabled in timing runs"))
    debug_residual && (log.data[:true_resnorm] = real(Adivtype(A, b))[])
    store_solutions && (log.data[:sols] = zeros(Adivtype(A, b), n, maxiter))
    length(x) == n || error("x should be of length ", n)
    length(b) == m || error("b should be of length ", m)
    
    if !(all(isfinite.(x)))
      error("Initial guess for x must be finite")
    end


    # Initialize
    T = Adivtype(A, b)
    Tr = real(T)
    damp, atol, btol, conlim = Tr(damp), Tr(atol), Tr(btol), Tr(conlim)
    itn = istop = 0
    ctol = conlim > 0 ? convert(Tr, 1/conlim) : zero(Tr)
    Anorm = Acond = ddnorm = res2 = xnorm = xxnorm = z = sn2 = zero(Tr)
    cs2 = -one(Tr)
    dampsq = abs2(damp)
    tmpm = similar(b, T, m)
    tmpn = similar(x, T, n)

    log[:atol] = atol
    log[:btol] = btol
    log[:ctol] = ctol

    # Set up the first vectors u and v for the bidiagonalization.
    # These satisfy  beta*u = b-A*x,  alpha*v = A'u.
    t = _tic()
    u = b - A*x
    _toc!(timings, :matvec, t)
    v = copy(x)
    beta = norm(u)
    alpha = zero(Tr)
    adjointA = adjoint(A)
    if beta > 0
        log.mtvps=1
        u .*= inv(beta)
        t = _tic()
        mul!(v, adjointA, u)
        _toc!(timings, :rmatvec, t)
        alpha = norm(v)
    end
    if alpha > 0
        v .*= inv(alpha)
    end
    w = copy(v)
    wrho = similar(w)

    Arnorm = alpha*beta
    if Arnorm == 0
        IterativeSolvers.setconv(log, true)
        return x
    end

    rhobar = alpha
    phibar = bnorm = rnorm = r1norm = r2norm = beta

    #------------------------------------------------------------------
    #     Main iteration loop.
    #------------------------------------------------------------------
    while (itn < maxiter) & !log.isconverged
        IterativeSolvers.nextiter!(log,mvps=1)
        itn += 1

        # Perform the next step of the bidiagonalization to obtain the
        # next beta, u, alpha, v.  These satisfy the relations
        #      beta*u  =  A*v  - alpha*u,
        #      alpha*v  =  A'*u - beta*v.

        # Note that the following three lines are a band aid for a GEMM: X: C := αAB + βC.
        # This is already supported in mul! for sparse and distributed matrices, but not yet dense
        t = _tic()
        mul!(tmpm, A, v)
        _toc!(timings, :matvec, t)
        u .= -alpha .* u .+ tmpm
        beta = norm(u)
        if beta > 0
            log.mtvps+=1
            u .*= inv(beta)
            Anorm = sqrt(abs2(Anorm) + abs2(alpha) + abs2(beta) + dampsq)
            # Note that the following three lines are a band aid for a GEMM: X: C := αA'B + βC.
            # This is already supported in mul! for sparse and distributed matrices, but not yet dense
            t = _tic()
            mul!(tmpn, adjointA, u)
            _toc!(timings, :rmatvec, t)
            v .= -beta .* v .+ tmpn
            alpha  = norm(v)
            if alpha > 0
                v .*= inv(alpha)
            end
        end

        # Use a plane rotation to eliminate the damping parameter.
        # This alters the diagonal (rhobar) of the lower-bidiagonal matrix.
        rhobar1 = sqrt(abs2(rhobar) + dampsq)
        cs1     = rhobar/rhobar1
        sn1     = damp  /rhobar1
        psi     = sn1*phibar
        phibar  = cs1*phibar

        # Use a plane rotation to eliminate the subdiagonal element (beta)
        # of the lower-bidiagonal matrix, giving an upper-bidiagonal matrix.
        rho     =   sqrt(abs2(rhobar1) + abs2(beta))
        cs      =   rhobar1/rho
        sn      =   beta   /rho
        theta   =   sn*alpha
        rhobar  = - cs*alpha
        phi     =   cs*phibar
        phibar  =   sn*phibar
        tau     =   sn*phi

        # Update x and w
        t1      =   phi  /rho
        t2      = - theta/rho

        x .+= t1 .* w          # in place (the original code allocated new vectors here)
        w .= t2 .* w .+ v
        wrho .= w .* inv(rho)
        ddnorm += norm(wrho)

        # Use a plane rotation on the right to eliminate the
        # super-diagonal element (theta) of the upper-bidiagonal matrix.
        # Then use the result to estimate  norm(x).
        delta   =   sn2*rho
        gambar  =  -cs2*rho
        rhs     =   phi - delta*z
        zbar    =   rhs/gambar
        xnorm   =   sqrt(xxnorm + abs2(zbar))
        gamma   =   sqrt(abs2(gambar) + abs2(theta))
        cs2     =   gambar/gamma
        sn2     =   theta /gamma
        z       =   rhs   /gamma
        xxnorm +=   abs2(z)

        # Test for convergence.
        # First, estimate the condition of the matrix  Abar,
        # and the norms of  rbar  and  Abar'rbar.
        Acond   =   Anorm*sqrt(ddnorm)
        res1    =   abs2(phibar)
        res2    =   res2 + abs2(psi)
        rnorm   =   sqrt(res1 + res2)
        Arnorm  =   alpha*abs(tau)

        # 07 Aug 2002:
        # Distinguish between
        #    r1norm = ||b - Ax|| and
        #    r2norm = rnorm in current code
        #           = sqrt(r1norm^2 + damp^2*||x||^2).
        #    Estimate r1norm from
        #    r1norm = sqrt(r2norm^2 - damp^2*||x||^2).
        # Although there is cancellation, it might be accurate enough.
        r1sq    =   abs2(rnorm) - dampsq*xxnorm
        r1norm  =   sqrt(abs(r1sq));   if r1sq < 0 r1norm = - r1norm; end
        r2norm  =   rnorm
        push!(log, :resnorm, r1norm)
        # Debug only: explicitly evaluate the residual of the current solution.
        # No additional operator product or solution history is assembled by default.
        debug_residual && push!(log.data[:true_resnorm], norm(b - A * x))
        store_solutions && (log.data[:sols][:, itn] = x)

        if length(xex) > 0
            err = norm(x - xex)
            push!(log, :err, err)
        end

        _push_cumtime!(timings, timings_start)

        # Now use these norms to estimate certain other quantities,
        # some of which will be small near a solution.
        test1   =   rnorm /bnorm
        test2   =   Arnorm/(Anorm*rnorm)
        test3   =   inv(Acond)
        t1      =   test1/(1 + Anorm*xnorm/bnorm)
        rtol    =   btol + atol*Anorm*xnorm/bnorm
        push!(log, :cnorm, test3)
        push!(log, :anorm, test2)
        push!(log, :rnorm, test1)
        verbose && @printf("%3d\t%1.2e\t%1.2e\t%1.2e\t%1.2e\n",itn,r1norm,test2,test3,test1)

        # The following tests guard against extremely small values of
        # atol, btol  or  ctol.  (The user may have set any or all of
        # the parameters  atol, btol, conlim  to 0.)
        # The effect is equivalent to the normal tests using
        # atol = eps,  btol = eps,  conlim = 1/eps.
        if itn >= maxiter  istop = 7; end
        if 1 + test3  <= 1 istop = 6; end
        if 1 + test2  <= 1 istop = 5; end
        if 1 + t1     <= 1 istop = 4; end

        # Allow for tolerances set by the user
        if  test3 <= ctol  istop = 3; end
        if  test2 <= atol  istop = 2; end
        if  test1 <= rtol  istop = 1; end

        IterativeSolvers.setconv(log, istop > 0)
    end
    store_solutions && (log.data[:sols] = log.data[:sols][:, 1:itn])
    verbose && @printf("\n")
    x
end
