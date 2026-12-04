# Small helpers shared by the experiment notebooks (0X-*.ipynb)

using Statistics
using Printf
using LinearAlgebra
using DelimitedFiles
using Random

# LSQR / LSMR from libs/ with the internal stopping criteria disabled, so that exactly maxiter
# iterations are performed (as for the flexible and sketched solvers).
lsqr_full(A, b; maxiter, kwargs...) = lsqr_xex(A, b; maxiter = maxiter, atol = 0.0, btol = 0.0, conlim = Inf, kwargs...)
lsmr_full(A, b; maxiter, kwargs...) = lsmr_xex(A, b; maxiter = maxiter, atol = 0.0, btol = 0.0, conlim = Inf, kwargs...)

"""
    dp_stop(resnorm, δ; η = 1.01)

First iteration k with resnorm[k] ≤ η δ (discrepancy principle), or nothing if never satisfied.
For sflsqr and sflsmr with log = true, pass history.data[:resnorm], the explicitly computed
data-space residual norms ||b - A x_k||₂, and δ = ||e||₂. Keep residuals and δ in the same
units if normalizing them. In sflsmr, history.data[:sresnorm] contains sketched normal-residual
norms ||S A' (b - A x_k)||₂; those are used by its relative tol test. The DP decision uses
the data-space residual. This helper selects an iteration from a recorded history after a run.
"""
dp_stop(resnorm, δ; η = 1.01) = findfirst(r -> r <= η * δ, resnorm)

dp_string(k) = k === nothing ? "not reached" : string(k)

"""
    timeit(f; nsamples = 5, warmup = true) -> Vector{Float64}

Wall-clock times (seconds) of nsamples calls of f(), after an optional warm-up call
(compilation). The garbage collector is run before each sample.
"""
function timeit(f; nsamples = 5, warmup = true)
    warmup && f()
    times = zeros(nsamples)
    for i in 1:nsamples
        GC.gc()
        times[i] = @elapsed f()
    end
    return times
end

"""
    timeit_breakdown(f; nsamples = 5, warmup = true) -> times, breakdown

Like timeit, but f is called as f(timings) with a fresh Dict, which is passed to the solver
through the keyword `timings`. Returns the total times and a Dict with the mean time spent in
each component (keys in TIMING_KEYS) over the samples.
"""
function timeit_breakdown(f; nsamples = 5, warmup = true)
    warmup && f(Dict{Symbol, Any}())
    times = zeros(nsamples)
    parts = Dict(k => zeros(nsamples) for k in TIMING_KEYS)
    for i in 1:nsamples
        GC.gc()
        tim = Dict{Symbol, Any}()
        times[i] = @elapsed f(tim)
        for k in TIMING_KEYS
            parts[k][i] = get(tim, k, 0.0)
        end
    end
    breakdown = Dict(k => mean(v) for (k, v) in parts)
    breakdown[:other] = max(0.0, mean(times) - sum(breakdown[k] for k in TIMING_KEYS))
    return times, breakdown
end

meanstd(t) = @sprintf("%.2f ± %.2f s", mean(t), length(t) > 1 ? std(t) : 0.0)

"""
    print_timing_table(labels, times[, breakdowns])

Print mean ± std (and median) of the timings, plus the per-component breakdown if given.
"""
function print_timing_table(labels, times, breakdowns = nothing)
    @printf("%-14s %18s %9s", "method", "mean ± std", "median")
    if breakdowns !== nothing
        for k in vcat(TIMING_KEYS, [:other])
            @printf(" %8s", string(k))
        end
    end
    println()
    for (i, label) in enumerate(labels)
        @printf("%-14s %18s %8.2fs", label, meanstd(times[i]), median(times[i]))
        if breakdowns !== nothing
            bd = breakdowns[i]
            for k in vcat(TIMING_KEYS, [:other])
                bd === nothing ? @printf(" %8s", "-") : @printf(" %8.2f", get(bd, k, 0.0))
            end
        end
        println()
    end
end

"""
    save_timing_table(filename, labels, times[, breakdowns])

Write a whitespace-separated table (method, mean, std, median, components...) for pgfplots.
"""
function save_timing_table(filename, labels, times, breakdowns = nothing)
    open(filename, "w") do io
        print(io, "method mean std median")
        if breakdowns !== nothing
            for k in vcat(TIMING_KEYS, [:other]); print(io, " ", k); end
        end
        println(io)
        for (i, label) in enumerate(labels)
            print(io, label, " ", mean(times[i]), " ", length(times[i]) > 1 ? std(times[i]) : 0.0, " ", median(times[i]))
            if breakdowns !== nothing
                for k in vcat(TIMING_KEYS, [:other])
                    print(io, " ", breakdowns[i] === nothing ? NaN : get(breakdowns[i], k, 0.0))
                end
            end
            println(io)
        end
    end
end

"""
    condcols(Z) -> Vector

κ₂(Z[:, 1:k]) for all k, computed from the Gram matrix (accurate as long as κ₂ ≪ 1e8).
"""
function condcols(Z)
    G = Z' * Z
    return [ (ev = eigvals(Symmetric(G[1:k, 1:k])); sqrt(ev[end] / max(ev[1], eps() * ev[end]))) for k in 1:size(Z, 2) ]
end

"""
    write_columns(filename, header, columns...)

Write equally long vectors as columns of a whitespace-separated file with a header line.
"""
function write_columns(filename, header, columns...)
    open(filename, "w") do io
        println(io, join(header, " "))
        writedlm(io, hcat(columns...))
    end
end

# ---------------------------------------------------------------------------------------------
# Helpers used by the notebooks (they need Plots and Images to be loaded)
# ---------------------------------------------------------------------------------------------

"""
    time_methods(methods, runner, A, b; nsamples, seed = 1, warmup = true) -> times, breakdowns

Times `runner(name, A, b)` for each name in `methods` (mean ± std over `nsamples` runs, after a
full warm-up run if `warmup` is true). `runner` must accept the keyword `timings`, which is passed to the solver to obtain
the per-component breakdown (for LSQR and LSMR only :matvec and :rmatvec are recorded; the
vector updates and the Givens rotations end up in :other).
"""
function time_methods(methods, runner, A, b; nsamples, seed = 1, warmup = true)
    times = Vector{Vector{Float64}}(); bds = Any[]
    for name in methods
        Random.seed!(seed)
        t, bd = timeit_breakdown(tim -> runner(name, A, b; timings = tim); nsamples = nsamples, warmup = warmup)
        push!(times, t); push!(bds, bd)
        println(rpad(name, 14), meanstd(times[end]))
    end
    return times, bds
end

"""
    plot_times(methods, times, bds; title = "")

Bar plot of the mean times (with standard deviation) and stacked bar plot of the breakdown.
"""
function plot_times(methods, times, bds; title = "")
    μ = mean.(times); σ = [ length(t) > 1 ? std(t) : 0.0 for t in times ]
    p1 = bar(methods, μ, yerror = σ, label = "", ylabel = "seconds", title = title, xrotation = 30, color = :salmon)
    hline!(p1, [μ[1]], linestyle = :dash, color = :blue, label = methods[1])
    keys_bd = vcat(TIMING_KEYS, [:other])
    sel = [ i for i in eachindex(methods) if bds[i] !== nothing ]
    parts = [ [ bds[i][k] for i in sel ] for k in keys_bd ]
    cum = cumsum(parts)
    p2 = plot(ylabel = "seconds", title = "breakdown", xrotation = 30, legend = :outerright)
    for j in reverse(eachindex(keys_bd))
        if maximum(parts[j]) <= 1e-3 * maximum(cum[end])
            continue
        end
        bar!(p2, methods[sel], cum[j], label = string(keys_bd[j]), color = j)
    end
    return plot(p1, p2, layout = (1, 2), size = (1100, 380), bottom_margin = 8mm, left_margin = 3mm)
end

"""
    imgplot(x, title)

Plot a vectorized square image (clamped to [0, 1]).
"""
function imgplot(x, title)
    N = isqrt(length(x))
    plot(colorview(Gray, clamp.(reshape(x, N, N), 0, 1)), axis = nothing, framestyle = :none, title = title, titlefontsize = 9)
end
