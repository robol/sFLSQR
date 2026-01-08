using LinearAlgebra;
using IterativeSolvers;
using Plots;

"""
    create_example(n, ρ, η) -> (A, b, x)

Create an example least squares problem with a given size and noise level. The matrix A is built with decaying 
singular values with rate ρ, and the noise level is controlled by η.

# Parameters:

- n : Int
    The size of the problem (number of rows and columns in A).

- ρ : Float64
    The decay rate of the singular values of A. This should be a value between 0 and 1, where 1 means no decay.

- η : Float64
    The noise level in the right-hand side vector b.
"""
function create_example(m, n, ρ, η; noise_type = :gaussian)
    # Create a random matrix A with decaying singular values
    U = randn(m, m)
    V = randn(n, n)

    U = qr(U).Q  # Orthogonalize U
    V = qr(V).Q  # Orthogonalize V

    S = Diagonal(ρ .^ (0:n-1))
    A = U[:, 1:n] * S * V'

    # Create a true solution x
    x_true = randn(n);
    x_true /= norm(x_true, Inf);

    if noise_type == :gaussian
        # Create the right-hand side vector b with Gaussian noise
        noise = randn(m); noise /= norm(noise);
    elseif noise_type == :uniform
        noise = rand(m); 
    end

    noise /= norm(noise, Inf);
    b = A * x_true
    b = b + η * noise * norm(b);

    return A, b, x_true
end

function solve_and_plot(A, b, x, η; maxiter = 100, oversample = 2, xtrunc = x -> x, btrunc = b -> b, show_adapted = true)
    # maxiter = 100;
    tol = 1e-8;
    m = length(b);
    n = length(x);
	verbose = false;

    # Test case 1: standard LSQR
    x_lsqr, history_lsqr = SketchyLS.flsqr(A, b, maxiter = maxiter, tol = tol, log = true, xex = x);

    # Test case 2: Sketched FLSQR
    S = randn(oversample * maxiter + 1, m)
	x_sflsqr, history_sflsqr = SketchyLS.sflsqr(A, b, S, maxiter = maxiter, tol = tol, verbose = verbose, log = true, xex = x, 
        xtrunc = xtrunc, btrunc = btrunc)

    # Test case 3: Sketched FLSQR with adaptive sketching
    if A isa Matrix
        S2 = (A * randn(n, oversample * maxiter + 1))'
    else
        S2 = zeros(m, oversample * maxiter + 1)
        for j = 1 : size(S2, 2)
            S2[:, j] = (A(randn(n), "notransp"))
        end
        S2 = S2'
    end

    # Optional: QR-factorize the sketch
    # F = qr(S2')
    # S3 = F.Q[:, 1:size(S2, 1)]'

	local verbose = false
	x_sflsqr2, history_sflsqr2 = SketchyLS.sflsqr(A, b, S2, maxiter = maxiter, tol = tol, verbose = verbose, log = true, xex = x,
        xtrunc = xtrunc, btrunc = btrunc)

    # x_sflsqr3, history_sflsqr3 = sflsqr(A, b, S3, maxiter = maxiter, tol = tol, verbose = verbose, log = true, xex = x,
    #     xtrunc = xtrunc, btrunc = btrunc)


    # Find a good value for the minimum level of the y plot in the y
    ymin = 1.0
    ratio = 1.01
    ymin = min(minimum(history_lsqr.data[:err] / ratio), ymin)
    ymin = min(minimum(history_sflsqr.data[:err] / ratio), ymin)
    ymin = min(minimum(history_sflsqr2.data[:err] / ratio), ymin)

    p1 = plot(1 : history_lsqr.iters, history_lsqr.data[:resnorm], 
        label = "LSQR");

    plot!(1 : history_sflsqr.iters, history_sflsqr.data[:resnorm], xlabel = "Iteration", ylabel = "Residual Norm", title = "FLSQR Residual Norms",
        label = "SFLSQR");

    if show_adapted
        plot!(1 : history_sflsqr2.iters, history_sflsqr2.data[:resnorm], 
            label = "SFLSQR-A", xlabel = "Iteration", ylabel = "Residual Norm", title = "FLSQR Residual Norms");
    end
   
    # plot!(1 : history_sflsqr3.iters, history_sflsqr3.data[:resnorm], 
    #     label = "SFLSQR-Q", xlabel = "Iteration", ylabel = "Residual Norm", title = "FLSQR Residual Norms");

    p2 = plot(1 : history_lsqr.iters, history_lsqr.data[:err], xlabel = "Iteration", ylabel = "Error Norm", title = "FLSQR Error Norms",
        label = "LSQR");

    plot!(1 : history_sflsqr.iters, history_sflsqr.data[:err], 
        label = "SFLSQR");

    if show_adapted
        plot!(1 : history_sflsqr2.iters, history_sflsqr2.data[:err], 
            label = "SFLSQR-A", xlabel = "Iteration", ylabel = "Error Norm", title = "FLSQR Error Norms",
            legend = :topleft);
    end

    # plot!(1 : history_sflsqr3.iters, history_sflsqr3.data[:err], 
    #     label = "SFLSQR-Q", xlabel = "Iteration", ylabel = "Error Norm", title = "FLSQR Error Norms",
    #     legend = :topleft);

    p = plot(p1, p2, layout = (1, 2), fmt = :png, size=(800, 400))

    return p
end