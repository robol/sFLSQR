using Test
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "libs", "SketchyLS.jl"))
using .SketchyLS
include(joinpath(@__DIR__, "..", "test-cases", "experiment-helpers.jl"))

@testset "Relative sketched convergence tests" begin
    rng = MersenneTwister(42)
    A = randn(rng, 8, 5)
    b = randn(rng, 8)

    for (solver, sketch_columns) in ((sflsqr, size(A, 1)), (sflsmr, size(A, 2)))
        @testset "$solver" begin
            S = randn(rng, 7, sketch_columns)
            rhs = solver === sflsqr ? S * b : S * (A' * b)
            x_full, full_history = solver(A, b, S; maxiter = 4, tol = 0, log = true)
            @test full_history.iters == 4
            @test !full_history.isconverged
            @test solver(A, b, S; maxiter = 4, tol = 0) ≈ x_full

            residuals = full_history.data[:sresnorm]
            @test residuals[2] < residuals[1]
            tol = (residuals[1] + residuals[2]) / (2 * norm(rhs))
            expected_iteration = findfirst(r -> r < tol * norm(rhs), residuals)
            @test expected_iteration == 2
            @test solver(A, b, v -> S * v; maxiter = 4, tol = tol) ≈
                full_history.data[:sols][:, expected_iteration]

            # Scaling either the data or the sketch must preserve the relative stopping iteration.
            for data_scale in (1e-4, 1.0, 1e4), sketch_scale in (1e-4, 1.0, 1e4)
                scaled_b = data_scale * b
                scaled_S = sketch_scale * S
                x, history = solver(A, scaled_b, scaled_S; maxiter = 4, tol = tol, log = true)
                @test history.iters == expected_iteration
                @test history.isconverged
                @test x ≈ data_scale * full_history.data[:sols][:, expected_iteration]
                @test history.data[:sresnorm] ≈
                    data_scale * sketch_scale * residuals[1:expected_iteration]
                @test history.data[:resnorm] ≈
                    data_scale * full_history.data[:resnorm][1:expected_iteration]
                @test solver(A, scaled_b, scaled_S; maxiter = 4, tol = tol) ≈ x
            end
        end
    end
end

@testset "Float32 solver state and breakdowns" begin
    for F in (Float32, Float64)
        rng = MersenneTwister(11)
        A = randn(rng, F, 9, 5)
        b = randn(rng, F, 9)
        solvers = (flsqr, flsmr,
                   (A, b; kw...) -> sflsqr(A, b, :gaussian; kw...),
                   (A, b; kw...) -> sflsmr(A, b, :gaussian; kw...))
        for solver in solvers
            x, h = solver(A, b; maxiter = 3, tol = 0, log = true, xex = zeros(F, 5))
            @test eltype(x) == F
            for key in (:basis, :sols, :resnorm, :sresnorm, :err)
                @test eltype(h.data[key]) == F
            end
            @test h.data[:resnorm] ≈ [norm(b - A * h.data[:sols][:, k]) for k in 1:h.iters]
            # Exact invariant subspace: the first w residual is zero.
            I2 = Matrix{F}(I, 2, 2)
            rhs = F[1, 0]
            # Use an identity sketch so that this also tests happy breakdown, independently of RNG.
            exact = solver === flsqr || solver === flsmr ? solver :
                    (solver === solvers[3] ? (A, b; kw...) -> sflsqr(A, b, I2; kw...) :
                                             (A, b; kw...) -> sflsmr(A, b, I2; kw...))
            x, h = exact(I2, rhs; maxiter = 4, tol = 0, log = true)
            @test x ≈ rhs
            @test h.iters == 1
            @test all(isfinite, h.data[:resnorm])
            x, h = solver(zeros(F, 2, 2), rhs; maxiter = 4, log = true)
            @test x == zeros(F, 2)
            @test h.iters == 0
            @test h.data[:breakdown] == :stationary
            x, h = solver(I2, zeros(F, 2); log = true)
            @test x == zeros(F, 2)
            @test h.iters == 0
            x, h = solver(A, b; maxiter = 4, xtrunc = x -> zero(x), log = true)
            @test all(isfinite, x)
            @test h.iters == 0
            @test h.data[:breakdown] == :zero_direction
            # Inconsistent, rank-deficient problem: preserve a valid least-squares iterate.
            D = F[1 0; 0 0; 0 0]
            rhs = F[1, 1, 0]
            rank_solver = solver === solvers[3] ?
                (A, b; kw...) -> sflsqr(A, b, Matrix{F}(I, 3, 3); kw...) :
                solver === solvers[4] ? (A, b; kw...) -> sflsmr(A, b, I2; kw...) : solver
            x, h = rank_solver(D, rhs; maxiter = 5, tol = 0, log = true)
            @test all(isfinite, x)
            @test norm(D' * (D * x - rhs)) <= 100eps(F)
            @test all(isfinite, h.data[:resnorm])
        end
        for solver in (lsqr_full, lsmr_full)
            x, h = solver(A, b; maxiter = 3, log = true)
            @test eltype(x) == F
            @test eltype(h.data[:resnorm]) == F
            @test all(isfinite, x)
            x = solver(Matrix{F}(I, 2, 2), F[1, 0]; maxiter = 4)
            @test x ≈ F[1, 0]
            @test solver(zeros(F, 2, 2), F[1, 0]; maxiter = 4) == zeros(F, 2)
            @test solver(Matrix{F}(I, 2, 2), zeros(F, 2); maxiter = 4) == zeros(F, 2)
        end
        for sketch in (countsketch, gaussian, rademacher)
            @test eltype(sketch(7, 9, F)(ones(F, 9))) == F
        end
        _, h = sflsqr(A, b, :countsketch; maxiter = 3, tol = 0, log = true, store_bases = true)
        @test size(h.data[:pbasis]) == (5, 3)
        @test size(h.data[:wbasis]) == (9, 4)
        @test eltype(h.data[:pbasis]) == F
        @test eltype(h.data[:wbasis]) == F
    end
end

include(joinpath(@__DIR__, "..", "test-cases", "matrix-free.jl"))
include(joinpath(@__DIR__, "..", "test-cases", "tv.jl"))

@testset "TV operators preserve input precision" begin
    for F in (Float32, Float64)
        Dv, Dh = gradient_operators(4, 3, F)
        τ, update = tv_flexible_precond(Dv, Dh; cgiter = 10)
        p = F.(1:12)
        z = τ(p)
        @test eltype(z) == F
        @test norm(z) ≈ one(F)
        @test eltype(update(z, 1)(p)) == F
    end
end

@testset "LSQR explicit residual is debug-only, including unmatched adjoints" begin
    rng = MersenneTwister(29)
    for F in (Float32, Float64)
        M = randn(rng, F, 9, 5)
        B = M' + F(0.1) * randn(rng, F, 5, 9)
        b = randn(rng, F, 9)
        calls = Ref(0)
        A = MatrixFreeOperator{F}(9, 5, x -> (calls[] += 1; M * x), y -> B * y)
        x, base = lsqr_full(A, b; maxiter = 4, log = true)
        ordinary_calls = calls[]
        @test !haskey(base.data, :true_resnorm)
        @test !haskey(base.data, :sols)
        calls[] = 0
        xd, debug = lsqr_full(A, b; maxiter = 4, log = true, debug_residual = true, store_solutions = true)
        @test xd ≈ x
        @test calls[] == ordinary_calls + debug.iters
        @test debug.data[:true_resnorm] ≈ [norm(b - M * debug.data[:sols][:, k]) for k in 1:debug.iters]
        @test eltype(debug.data[:true_resnorm]) == F
        @test eltype(debug.data[:sols]) == F
        @test size(debug.data[:sols]) == (5, debug.iters)
        @test_throws ArgumentError lsqr_full(A, b; maxiter = 4, log = true, debug_residual = true, timings = Dict{Symbol, Any}())
        @test_throws ArgumentError lsqr_full(A, b; maxiter = 4, store_solutions = true)
    end
end

@testset "sFLSMR discrepancy principle uses the data-space residual" begin
    rng = MersenneTwister(73)
    A = 1e-6 * randn(rng, 8, 5)
    b = randn(rng, 8)
    S = randn(rng, 7, 5)
    _, history = sflsmr(A, b, S; maxiter = 3, tol = 0, log = true)
    solutions = history.data[:sols]
    data_residuals = [norm(b - A * solutions[:, k]) for k in 1:history.iters]
    normal_residuals = [norm(S * (A' * (b - A * solutions[:, k]))) for k in 1:history.iters]
    @test history.data[:resnorm] ≈ data_residuals
    @test history.data[:sresnorm] ≈ normal_residuals

    # A small normal residual can coexist with a data-space residual above the noise threshold.
    δe = minimum(data_residuals) / 2
    @test maximum(normal_residuals) < δe
    @test dp_stop(history.data[:resnorm], δe; η = 1.01) === nothing

    # A shared normalization of the residual and noise norm preserves the DP decision.
    δe = 1.1 * data_residuals[2] / 1.01
    stop = dp_stop(history.data[:resnorm], δe; η = 1.01)
    @test stop !== nothing
    @test dp_stop(history.data[:resnorm] / norm(b), δe / norm(b); η = 1.01) == stop
end
