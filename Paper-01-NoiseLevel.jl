### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ c7506c0d-4fc6-4edc-a539-0c678bafe809
# ╠═╡ show_logs = false
begin
	import Pkg; Pkg.activate()	
	Pkg.add([ "IterativeSolvers", "Plots" ])
	using IterativeSolvers, Plots, LinearAlgebra, Plots.PlotMeasures

	Plots.default(linewidth = 3, dpi = 600, fontfamily = "Computer Modern")
	include("./libs/SketchyLS.jl")
	using .SketchyLS
end

# ╔═╡ 4f980f90-d664-11f0-ae3e-a92e9c26659e
md"""
# Noise level and sketchings

The aim of this notebook is to test the effect of noise level on running randomized LSQR on a least square problem ``\min_x \| Ax - b \|_2``. The main underlying issue is that, once we fix a basis of a Krylov subspace ``Z``, we look for an approximate solution minimizing

``
  \| S(AZy - b) \|_2, \qquad S \in \mathbb R^{s \times n}
``

where ``S`` is a sketching matrix. For this test, we will consider a Gaussian matrix.
"""

# ╔═╡ f963725c-49aa-4545-863e-789577456ced
md"""
## Problem description
To construct a simple test, we build a matrix ``A`` of size ``m \times n``, with ``m = 1024`` and ``n = 512``. We choose its singular values as ``\rho^i``, with ``\rho = 0.98``. Up to replacing ``A`` with its SVD, it is not restrictive to assume that it has all its non-zero entries on the main diagonal.
"""

# ╔═╡ 57d50d65-bad0-4f6e-8116-c8c41e1adafc
m = 1024; n = 512; ρ = 1.01; A = [ diagm(ρ.^(-(0 : n-1))) ; zeros(m-n, n) ];

# ╔═╡ 6a3c1ae3-47a8-4772-862e-ecf49c7b51b2
md"""
We choose the RHS ``b`` as a random vector with i.i.d entries uniformly distributed over ``[0, 1]``. We normalize ``b`` to have ``\| b \|_2 = 1``, and we add Gaussian noise with different noise levels. 
"""

# ╔═╡ e382e04b-6ee5-4143-8973-3f2bc1bae687
x_true = ones(n); b = A*x_true; nrmb = norm(b, 2); b = b / nrmb; x_true /= nrmb;

# ╔═╡ 343bef52-a25e-47db-ab91-367e9816b334
md"""
Finally, we add Gaussian noise with different noie levels in ``\eta_1`` and ``\eta_2``.
"""

# ╔═╡ bbd096f6-6446-42e6-9888-36cc6227b3c7
η = randn(m); η1 = 0.01 * η / norm(η); η2 = 0.10 * η / norm(η);

# ╔═╡ 23238bcc-0055-480a-a03b-6b3a2e1c542f
md"""
A few global parameters are set here.
"""

# ╔═╡ dcccfed6-f5dc-49a1-99a9-487904c2885f
maxiter = 100;

# ╔═╡ 8fe01f48-1fbe-43d0-bdfb-4b55839524db
md"""
## Small noise
For the small noise case, we compare LSQR, and sLSQR. This test case has a noise level at ``1\%``.
"""

# ╔═╡ c3627121-0921-4e62-8f1c-06b5e33aac73
begin
	x1_lsqr, l1_lsqr = lsqr_xex(A, b + η1, maxiter = maxiter, log = true, xex = x_true);
	x1_sflsqr, l1_sflsqr = sflsqr(A, b + η1, :gaussian, maxiter = maxiter, log = true, xex = x_true);
	x1_sflsmr, l1_sflsmr = sflsmr(A, b + η1, :gaussian, maxiter = maxiter, log = true, xex = x_true)
end;

# ╔═╡ 08e74d75-b958-445e-aa22-7627b8517d92
begin
	plot(1 : maxiter, l1_lsqr.data[:resnorm], label = "LSQR")
	local p1 = plot!(1 : maxiter, l1_sflsqr.data[:resnorm], label = "sFLSQR", xlabel = "Iterations", ylabel = "Relative residual")
	plot(1 : maxiter, l1_lsqr.data[:err] / norm(x_true), label = "LSQR")
	local p2 = plot!(1 : maxiter, l1_sflsqr.data[:err] / norm(x_true), label = "sFLSQR", 
		  xlabel = "Iterations", ylabel = "Relative error")
	local p = plot(p1, p2, layout = (1, 2), plot_title = "Noise level 1%", size = (800, 300))
	savefig(p, "images/paper_01_noise_1.png")
	p
end

# ╔═╡ b76f514b-fba1-47ce-958e-d30fb7b239f0
md"""
We now repeat the same plots including the results with sFLSMR.
"""

# ╔═╡ 5878db23-ccb7-4d1c-b363-3e8f9724fe82
begin
	plot(1 : maxiter, l1_lsqr.data[:resnorm], label = "LSQR")
	plot!(1 : maxiter, l1_sflsqr.data[:resnorm], label = "sFLSQR", xlabel = "Iterations", ylabel = "Relative residual")
	local p1 = plot!(1 : maxiter, l1_sflsmr.data[:resnorm], label = "sFLSMR")
	plot(1 : maxiter, l1_lsqr.data[:err] / norm(x_true), label = "LSQR")
	plot!(1 : maxiter, l1_sflsqr.data[:err] / norm(x_true), label = "sFLSQR", 
		  xlabel = "Iterations", ylabel = "Relative error")
	local p2 = plot!(1 : maxiter, l1_sflsmr.data[:err] / norm(x_true), 
					 label = "sFLSMR")
	local p = plot(p1, p2, layout = (1, 2), plot_title = "Noise level 1%", size = (800, 300))
	savefig(p, "images/paper_01_noise_1_sflsmr.png")
	p
end

# ╔═╡ c2f1b61c-27f9-49b1-af5c-f7fd964bcc3f
md"""
## Large noise
We now repeat the same test with the noise ``\eta_2``, which has noise level ``15\%``. For this test, we are aware that sFLSQR will not perform well, because of the larger norm of the quantity to sketch. Hence, we also plot the behavior of sFLSMR on this problem.
"""

# ╔═╡ 5f654694-9632-418c-b57d-408f540da2a7
begin
	x2_lsqr, l2_lsqr = lsqr_xex(A, b + η2, maxiter = maxiter, log = true, xex = x_true);
	x2_sflsqr, l2_sflsqr = sflsqr(A, b + η2, :gaussian, maxiter = maxiter, log = true, xex = x_true);
	x2_sflsmr, l2_sflsmr = sflsmr(A, b + η2, :gaussian, maxiter = maxiter, log = true, xex = x_true);
end;

# ╔═╡ d9bab908-2694-4dea-bbb6-c2cfa076837d
l2_lsqr[:resnorm][end] \ l2_sflsqr[:resnorm][end]

# ╔═╡ d83a8ef1-915d-4f3e-acd0-9d91e21dfd63
begin
	plot(1 : maxiter, l2_lsqr.data[:resnorm], label = "LSQR", xlabel = "Iterations", ylabel = "Relative residual")
	local p1 = plot!(1 : maxiter, l2_sflsqr.data[:resnorm], label = "sFLSQR")
	plot(1 : maxiter, l2_lsqr.data[:err] / norm(x_true), label = "LSQR", 
		xlabel = "Iterations", ylabel = "Relative error")
	local p2 = plot!(1 : maxiter, l2_sflsqr.data[:err] / norm(x_true), label = "sFLSQR", bottom_margin = 10mm)
	local p = plot(p1, p2, layout = (1, 2), plot_title = "Noise level 10%", size = (800, 300), bottom_margin = 10mm)
	savefig(p, "images/paper_01_noise_15.png")
	savefig(p2, "images/paper_01_noise_15_erronly.png")
	p
end

# ╔═╡ 7fae95dd-d195-4106-9b9c-262eb4da3653
md"""
As in the previous case, we now repeat the same plot but including results from sFLSMR.
"""

# ╔═╡ c05a47ef-0b62-442c-afda-76e2e46e505f
begin
	plot(1 : maxiter, l2_lsqr.data[:resnorm], label = "LSQR", xlabel = "Iterations", ylabel = "Relative residual")
	plot!(1 : maxiter, l2_sflsqr.data[:resnorm], label = "sFLSQR")
	local p1 = plot!(1 : maxiter, l2_sflsmr.data[:resnorm], label = "sFLSMR")
	plot(1 : maxiter, l2_lsqr.data[:err] / norm(x_true), label = "LSQR", 
		xlabel = "Iterations", ylabel = "Relative error")
	plot!(1 : maxiter, l2_sflsqr.data[:err] / norm(x_true), label = "sFLSQR")
	local p2 = plot!(1 : maxiter, l2_sflsmr.data[:err] / norm(x_true), label = "sFLSMR", bottom_margin = 10mm)
	local p = plot(p1, p2, layout = (1, 2), plot_title = "Noise level 10%", size = (800, 300), bottom_margin = 10mm)
	savefig(p, "images/paper_01_noise_15_sflsmr.png")
	savefig(p2, "images/paper_01_noise_15_sflsmr_erronly.png")
	p
end

# ╔═╡ cfd464f4-81ba-403b-a9e1-bffba3c5fda5
md"""
# Combined images
For easier reading in the plot, we provide images combining results for small and large noises.
"""

# ╔═╡ 1454ca6e-2ca1-4e6e-be3c-be9d77d4b156
begin
	plot(1 : maxiter, l1_lsqr.data[:resnorm], 
		 label = "LSQR", title = "Noise level: 1%")
	local p1 = plot!(1 : maxiter, l1_sflsqr.data[:resnorm], 
					 label = "sFLSQR", xlabel = "Iterations", 
					 ylabel = "Relative residual")
	
	plot(1 : maxiter, l1_lsqr.data[:err] / norm(x_true), 
		 label = "LSQR", title = "Noise level: 1%")
	local p2 = plot!(1 : maxiter, l1_sflsqr.data[:err] / norm(x_true), 
					 label = "sFLSQR", 
					 xlabel = "Iterations", ylabel = "Relative error")	
	
	plot(1 : maxiter, l2_lsqr.data[:resnorm], 
		 label = "LSQR", xlabel = "Iterations", 
		 ylabel = "Relative residual", title = "Noise level: 10%")
	local p3 = plot!(1 : maxiter, l2_sflsqr.data[:resnorm], label = "sFLSQR")
	
	plot(1 : maxiter, l2_lsqr.data[:err] / norm(x_true), label = "LSQR", 
		 xlabel = "Iterations", ylabel = "Relative error", 
		 title = "Noise level: 10%")
	local p4 = plot!(1 : maxiter, l2_sflsqr.data[:err] / norm(x_true), 
					 label = "sFLSQR")
	
	local p = plot(p1, p2, p3, p4, layout = (2, 2), size = (800, 600))
	savefig(p, "images/paper_01_combined.png")
	p
end

# ╔═╡ 5a39ec36-c42d-4503-97fb-80e25528851c
begin
	plot(1 : maxiter, l1_lsqr.data[:resnorm], 
		 label = "LSQR", title = "Noise level: 1%")
	local p1 = plot!(1 : maxiter, l1_sflsqr.data[:resnorm], 
					 label = "sFLSQR", xlabel = "Iterations", 
					 ylabel = "Relative residual")
	plot!(1 : maxiter, l1_sflsmr.data[:resnorm], label = "sFLSMR")
	
	plot(1 : maxiter, l1_lsqr.data[:err] / norm(x_true), 
		 label = "LSQR", title = "Noise level: 1%")
	local p2 = plot!(1 : maxiter, l1_sflsqr.data[:err] / norm(x_true), 
					 label = "sFLSQR", 
					 xlabel = "Iterations", ylabel = "Relative error")
	plot!(1 : maxiter, l1_sflsmr.data[:err] / norm(x_true), 
					 label = "sFLSMR")
	
	plot(1 : maxiter, l2_lsqr.data[:resnorm], 
		 label = "LSQR", xlabel = "Iterations", 
		 ylabel = "Relative residual", title = "Noise level: 10%")
	local p3 = plot!(1 : maxiter, l2_sflsqr.data[:resnorm], label = "sFLSQR")
	plot!(1 : maxiter, l2_sflsmr.data[:resnorm], label = "sFLSMR")
	
	plot(1 : maxiter, l2_lsqr.data[:err] / norm(x_true), label = "LSQR", 
		 xlabel = "Iterations", ylabel = "Relative error", 
		 title = "Noise level: 10%")
	local p4 = plot!(1 : maxiter, l2_sflsqr.data[:err] / norm(x_true), 
					 label = "sFLSQR")
	plot!(1 : maxiter, l2_sflsmr.data[:err] / norm(x_true), label = "sFLSMR")
	
	local p = plot(p1, p2, p3, p4, layout = (2, 2), size = (800, 600))
	savefig(p, "images/paper_01_sflsmr_combined.png")
	p
end

# ╔═╡ Cell order:
# ╠═c7506c0d-4fc6-4edc-a539-0c678bafe809
# ╟─4f980f90-d664-11f0-ae3e-a92e9c26659e
# ╟─f963725c-49aa-4545-863e-789577456ced
# ╠═57d50d65-bad0-4f6e-8116-c8c41e1adafc
# ╟─6a3c1ae3-47a8-4772-862e-ecf49c7b51b2
# ╠═e382e04b-6ee5-4143-8973-3f2bc1bae687
# ╟─343bef52-a25e-47db-ab91-367e9816b334
# ╠═bbd096f6-6446-42e6-9888-36cc6227b3c7
# ╟─23238bcc-0055-480a-a03b-6b3a2e1c542f
# ╠═dcccfed6-f5dc-49a1-99a9-487904c2885f
# ╟─8fe01f48-1fbe-43d0-bdfb-4b55839524db
# ╠═c3627121-0921-4e62-8f1c-06b5e33aac73
# ╠═08e74d75-b958-445e-aa22-7627b8517d92
# ╠═d9bab908-2694-4dea-bbb6-c2cfa076837d
# ╟─b76f514b-fba1-47ce-958e-d30fb7b239f0
# ╠═5878db23-ccb7-4d1c-b363-3e8f9724fe82
# ╟─c2f1b61c-27f9-49b1-af5c-f7fd964bcc3f
# ╠═5f654694-9632-418c-b57d-408f540da2a7
# ╠═d83a8ef1-915d-4f3e-acd0-9d91e21dfd63
# ╟─7fae95dd-d195-4106-9b9c-262eb4da3653
# ╠═c05a47ef-0b62-442c-afda-76e2e46e505f
# ╟─cfd464f4-81ba-403b-a9e1-bffba3c5fda5
# ╠═1454ca6e-2ca1-4e6e-be3c-be9d77d4b156
# ╠═5a39ec36-c42d-4503-97fb-80e25528851c
