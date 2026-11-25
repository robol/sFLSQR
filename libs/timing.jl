# Lightweight per-component timers used inside the solvers.
#
# Every solver accepts the keyword `timings`, which is either `nothing` (default: no overhead)
# or a `Dict{Symbol, Any}`. In the latter case the solver accumulates the wall-clock time (in
# seconds) spent in each component under the following keys:
#
#   :matvec   products with A                 :rmatvec  products with A' (or its approximation)
#   :orth     (partial) orthogonalization     :tau      application of the operator τ (xtrunc)
#   :sketch   sketching (S * vector)          :lssolve  small projected/sketched least squares
#   :xk       forming x_k = Z_k y_k           :update   xtrunc_update (e.g., recomputing TV weights)
#
# and the vector :cumtime, with the cumulative wall-clock time at the end of each iteration
# (useful to plot time versus number of iterations from a single run). Computations performed
# only when log = true (true residuals and errors) are never timed.

@inline _tic() = time_ns()

@inline _toc!(::Nothing, key::Symbol, t0) = nothing

function _toc!(timings::AbstractDict, key::Symbol, t0)
    timings[key] = get(timings, key, 0.0) + (time_ns() - t0) / 1e9
    return nothing
end

@inline _push_cumtime!(::Nothing, t0) = nothing

function _push_cumtime!(timings::AbstractDict, t0)
    push!(get!(timings, :cumtime, Float64[]), (time_ns() - t0) / 1e9)
    return nothing
end

const TIMING_KEYS = [:matvec, :rmatvec, :orth, :tau, :sketch, :lssolve, :xk, :update]

export TIMING_KEYS
