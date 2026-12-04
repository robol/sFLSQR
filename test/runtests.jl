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
