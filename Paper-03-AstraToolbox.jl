### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 8db89f60-40e3-4678-afd5-6c38353f467e
# ╠═╡ show_logs = false
import Pkg; Pkg.activate(); Pkg.add(["Plots", "PyCall", "Images", "IterativeSolvers", "DSP", "BenchmarkTools", "ProfileCanvas" ])

# ╔═╡ 4acf3d95-6e64-497c-9bc3-685efc6b6cf5
# ╠═╡ show_logs = false
using Plots, Images, IterativeSolvers, LinearAlgebra, DSP, BenchmarkTools, Plots.PlotMeasures, ProfileCanvas;

# ╔═╡ 8c9f662a-a2df-4c1d-8a33-5b4f7d5b9810
begin
	include("libs/SketchyLS.jl")
	using .SketchyLS
    Plots.default(fontfamily = "Computer Modern", linewidth = 3, dpi = 600)
end;

# ╔═╡ da1291bf-7721-413c-a1d3-cb0cfa98be55
begin
	include("test-cases/operators.jl");
	include("test-cases/astra-toolbox.jl")
end

# ╔═╡ f71630fb-ceee-4d06-97e5-93ff12a1d0a9
noise_level = 0.10

# ╔═╡ 229f044c-07f0-4455-93dd-97049856cae1
ktrunc = 50

# ╔═╡ 304487ff-7820-45bc-ab1a-bebc4e943466
maxiter = 30

# ╔═╡ 1de83827-05e3-45c9-8e81-5b2d402ba41a
md"""
## 2D problem on the GPU
"""

# ╔═╡ 25296df7-b306-4bd8-8506-5ba6a30f3af4
begin
	(A_2D, P_2D, sino_2D) = AstraCreate2DGPUTestProblem(1024, 5600, 180);
	local noise = randn(Float32, size(sino_2D)); noise /= norm(noise);
	sino_2D_noise = sino_2D + noise * noise_level * norm(sino_2D);
end;

# ╔═╡ b4df10b5-d145-4f01-89f5-0fd6d4a5fcd9
md"""
## Approximate transpose
We can now verify that the transpose given by the method is not the true transpose, but rather an approximation of it.
"""

# ╔═╡ 04904555-678a-481f-a11b-809bab4b410e
begin
	# Verify the equality x' * A * y == y' * A' * x
	local x = rand(length(sino_2D)); 
	local y = rand(length(P_2D))
	x /= norm(x); 
	y /= norm(y)

	local sp_1 = x' * (A_2D * y)
	local sp_2 = y' * (A_2D' * x)
	abs(sp_1 - sp_2)
end

# ╔═╡ beb8fc8d-6180-4c72-95dd-88e8fe66dfd7
md"""
## 2D problem
We now use LSQR and sFLSMR + low-rank truncation using randomized SVD, to solve the inverse problem, and compare the quality of the result.
"""

# ╔═╡ 5d2e0bde-0f43-4f2a-88cf-9672146041dc
x_2d_lsqr, log_2d_lsqr = lsqr_xex(A_2D, 
								  reshape(sino_2D_noise, length(sino_2D)), 
								  maxiter = maxiter, log = true, 
								  xex = reshape(P_2D, length(P_2D)));

# ╔═╡ e3c0b987-eda3-4239-8129-4f73fbbf49b6
x_2d_sflsqr, log_2d_sflsqr = sflsqr(A_2D, 
								reshape(sino_2D_noise, length(sino_2D)), 
								:countsketch, 
								maxiter = maxiter, log = true, 
								xex = reshape(P_2D, length(P_2D)));

# ╔═╡ 14e23257-f93f-49b5-bcf0-bc64771888f2
x_2d_sflsmr, log_2d_sflsmr = sflsmr(A_2D, 
									reshape(sino_2D_noise, length(sino_2D)), 
									:countsketch, 
									maxiter = maxiter, log = true, 
									xex = reshape(P_2D, length(P_2D)));

# ╔═╡ 75f48ab6-f7e3-4645-b65b-7ce62c417ce9
begin
	local p_2d_r = plot(1 : maxiter, log_2d_lsqr.data[:resnorm] / norm(sino_2D), 
					 title = "Residual norm", xlabel = "Iterations", ylabel = "Relative residual", label = "LSQR")
	plot!(1 : maxiter, log_2d_sflsqr.data[:resnorm] / norm(sino_2D), 
		  label = "sFLSQR")
	plot!(1 : maxiter, log_2d_sflsmr.data[:resnorm] / norm(sino_2D), 
		  label = "sFLSMR")
	local p_2d_e = plot(1 : maxiter, log_2d_lsqr.data[:err] / norm(P_2D), 
					 title = "Error norm", xlabel = "Iterations", ylabel = "Relative error", label = "LSQR")
	plot!(1 : maxiter, log_2d_sflsqr.data[:err] / norm(P_2D), label = "sFLSQR")
	plot!(1 : maxiter, log_2d_sflsmr.data[:err] / norm(P_2D), label = "sFLSMR")
	local p = plot(p_2d_r, p_2d_e, layout = (1, 2), size = (800, 300), 
				   bottom_margin = 3mm)
	savefig(p, "images/astra_2D_convergence.png")
	p
end

# ╔═╡ a1a268b2-a93f-42a4-b5f2-be5f51464cca
begin
	p_2d_orig = plot(colorview(Gray, P_2D), axis = false, grid = false, title = "Original")
	p_2d_rec_lsqr = plot(colorview(Gray, reshape(x_2d_lsqr, size(P_2D))), 
						 axis = false, grid = false, title = "LSQR")
	p_2d_rec_sflsmr = plot(colorview(Gray, reshape(x_2d_sflsmr, size(P_2D))),
						  axis = false, grid = false, title = "sFLSMR")
	local p = plot(p_2d_orig, p_2d_rec_lsqr, p_2d_rec_sflsmr, layout = (1, 3), size = (900, 300))
	savefig(p, "images/astra_2D_reconstruction.png")
	p
end

# ╔═╡ ddd6cfef-99e4-46cc-b453-78cc9d4aa023
@profview lsqr_xex(A_2D, reshape(sino_2D_noise, length(sino_2D)), maxiter = maxiter)

# ╔═╡ 0387e840-749a-4c6e-86f3-9c3f1a8d29cf
md"""
## Timings
"""

# ╔═╡ 5b02ccab-76a4-4389-ac07-a50f1ec54b42
# ╠═╡ disabled = true
#=╠═╡
 @btime lsqr_xex(A_2D, reshape(sino_2D_noise, length(sino_2D)), maxiter = maxiter);
  ╠═╡ =#

# ╔═╡ 394a5062-fd63-4056-81f9-ac17d8791141
# ╠═╡ disabled = true
#=╠═╡
@btime sflsqr(A_2D, reshape(sino_2D_noise, length(sino_2D)), :countsketch, maxiter = maxiter);
  ╠═╡ =#

# ╔═╡ b91ded93-ea4c-4961-a7ad-3c6c3427005f
# ╠═╡ disabled = true
#=╠═╡
@btime sflsmr(A_2D, reshape(sino_2D_noise, length(sino_2D)), :countsketch, maxiter = maxiter);
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═8db89f60-40e3-4678-afd5-6c38353f467e
# ╠═4acf3d95-6e64-497c-9bc3-685efc6b6cf5
# ╠═da1291bf-7721-413c-a1d3-cb0cfa98be55
# ╠═8c9f662a-a2df-4c1d-8a33-5b4f7d5b9810
# ╠═f71630fb-ceee-4d06-97e5-93ff12a1d0a9
# ╠═229f044c-07f0-4455-93dd-97049856cae1
# ╠═304487ff-7820-45bc-ab1a-bebc4e943466
# ╟─1de83827-05e3-45c9-8e81-5b2d402ba41a
# ╠═25296df7-b306-4bd8-8506-5ba6a30f3af4
# ╟─b4df10b5-d145-4f01-89f5-0fd6d4a5fcd9
# ╠═04904555-678a-481f-a11b-809bab4b410e
# ╟─beb8fc8d-6180-4c72-95dd-88e8fe66dfd7
# ╠═5d2e0bde-0f43-4f2a-88cf-9672146041dc
# ╠═e3c0b987-eda3-4239-8129-4f73fbbf49b6
# ╠═14e23257-f93f-49b5-bcf0-bc64771888f2
# ╠═75f48ab6-f7e3-4645-b65b-7ce62c417ce9
# ╠═a1a268b2-a93f-42a4-b5f2-be5f51464cca
# ╠═ddd6cfef-99e4-46cc-b453-78cc9d4aa023
# ╟─0387e840-749a-4c6e-86f3-9c3f1a8d29cf
# ╠═5b02ccab-76a4-4389-ac07-a50f1ec54b42
# ╠═394a5062-fd63-4056-81f9-ac17d8791141
# ╠═b91ded93-ea4c-4961-a7ad-3c6c3427005f
