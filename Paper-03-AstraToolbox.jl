### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 8db89f60-40e3-4678-afd5-6c38353f467e
# ╠═╡ show_logs = false
import Pkg; Pkg.activate(); Pkg.add(["Plots", "PyCall", "Images", "IterativeSolvers", "DSP", "BenchmarkTools" ])

# ╔═╡ 4acf3d95-6e64-497c-9bc3-685efc6b6cf5
using Plots, Images, IterativeSolvers, LinearAlgebra, DSP, BenchmarkTools;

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
noise_level = 0.1

# ╔═╡ 229f044c-07f0-4455-93dd-97049856cae1
ktrunc = 50

# ╔═╡ 304487ff-7820-45bc-ab1a-bebc4e943466
maxiter = 15

# ╔═╡ dc25f23c-885f-4363-98ad-0e1cfc42c105
maxiter_3D = 20

# ╔═╡ c854544f-c530-4610-92aa-30cc5c26c5ed
ktrunc_3D = 50

# ╔═╡ 1de83827-05e3-45c9-8e81-5b2d402ba41a
md"""
## 2D problem on the CPU
"""

# ╔═╡ 25296df7-b306-4bd8-8506-5ba6a30f3af4
begin
	(A_2D, P_2D, sino_2D) = AstraCreate2DGPUTestProblem(256, 384, 180);
	local noise = rand(Float32, size(sino_2D)); noise /= norm(noise);
	sino_2D_noise = sino_2D + noise * noise_level * norm(sino_2D);
end;

# ╔═╡ 1298df86-76dc-42f7-89a8-2f6ce170a44d
md"""
## 3D problem on the CPU
"""

# ╔═╡ e00465b2-5291-4f07-a839-d76de1653d87
begin
	(A_3D, P_3D, sino_3D) = AstraCreate3DGPUTestProblem(128, 144, 121, 160)
	local noise = rand(Float32, size(sino_3D)); noise /= norm(noise)
	sino_3D_noise = sino_3D + noise * noise_level * norm(sino_3D);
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

# ╔═╡ d31a26e5-c5d8-4906-97ff-d10fb16dd840
begin
	# Verify the equality x' * A * y == y' * A' * x
	local x = rand(length(sino_3D));
	local y = rand(length(P_3D))
	x /= norm(x); y /= norm(y)

	local sp_1 = x' * (A_3D * y)
	local sp_2 = y' * (A_3D' * x)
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
								xtrunc = x -> low_rank_trunc_rmz(x, size(P_2D, 1), size(P_2D, 2), ktrunc),
								maxiter = maxiter, log = true, 
								xex = reshape(P_2D, length(P_2D)));

# ╔═╡ 14e23257-f93f-49b5-bcf0-bc64771888f2
x_2d_sflsmr, log_2d_sflsmr = sflsmr(A_2D, 
									reshape(sino_2D_noise, length(sino_2D)), 
									:countsketch, 
									xtrunc = x -> low_rank_trunc_rmz(x, size(P_2D, 1), size(P_2D, 2), ktrunc),
									maxiter = maxiter, log = true, 
									xex = reshape(P_2D, length(P_2D)));

# ╔═╡ 75f48ab6-f7e3-4645-b65b-7ce62c417ce9
begin
	local p_2d_r = plot(1 : maxiter, log_2d_lsqr.data[:resnorm] / norm(sino_2D), 
					 title = "Residual norm", xlabel = "Iterations", ylabel = "Relative residual", label = "LSQR")
	plot!(1 : maxiter, log_2d_sflsmr.data[:resnorm] / norm(sino_2D), 
		  label = "sFLSMR")
	plot!(1 : maxiter, log_2d_sflsqr.data[:resnorm] / norm(sino_2D), 
		  label = "sFLSQR")
	local p_2d_e = plot(1 : maxiter, log_2d_lsqr.data[:err] / norm(P_2D), 
					 title = "Error norm", xlabel = "Iterations", ylabel = "Relative error", label = "LSQR")
	plot!(1 : maxiter, log_2d_sflsmr.data[:err] / norm(P_2D), label = "sFLSMR")
	plot!(1 : maxiter, log_2d_sflsqr.data[:err] / norm(P_2D), label = "sFLSQR")
	local p = plot(p_2d_r, p_2d_e, layout = (1, 2))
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

# ╔═╡ 0387e840-749a-4c6e-86f3-9c3f1a8d29cf
md"""
## 3D problem
We now use LSQR and sFLSMR + low-rank truncation using randomized SVD, to solve the inverse problem, and compare the quality of the result.
"""

# ╔═╡ 2d01291d-c440-4ed8-bc79-9d1a968971de
x_3d_lsqr, log_3d_lsqr = lsqr_xex(A_3D, 
								  reshape(sino_3D_noise, length(sino_3D)), 
								  maxiter = maxiter_3D, log = true, 
								  xex = reshape(P_3D, length(P_3D)));

# ╔═╡ c6b545e2-6e0f-4ec5-b7b5-848801849f0a
x_3d_sflsqr, log_3d_sflsqr = sflsqr(A_3D, 
									reshape(sino_3D_noise, length(sino_3D)), 
									:countsketch,
									xtrunc = x -> low_rank_trunc_rmz(x, size(P_3D, 1) * size(P_3D, 2), size(P_3D, 3), ktrunc_3D),
								    maxiter = maxiter_3D, log = true, 
								    xex = reshape(P_3D, length(P_3D)));

# ╔═╡ 68c2ecd6-ad6a-4ea3-b0fc-06ce2df103eb
x_3d_sflsmr, log_3d_sflsmr = sflsmr(A_3D, 
									reshape(sino_3D_noise, length(sino_3D)), 
									:countsketch, 
									xtrunc = x -> low_rank_trunc_rmz(x, size(P_3D, 1) * size(P_3D, 2), size(P_3D, 3), ktrunc_3D),
									maxiter = maxiter_3D, log = true, 
									xex = reshape(P_3D, length(P_3D)));

# ╔═╡ 0aa0f1f4-d930-4f8a-8d1b-9d66c80bf1a0
begin
	local p_3d_r = plot(1 : maxiter_3D, log_3d_lsqr.data[:resnorm] / norm(sino_3D), 
					 title = "Residual norm", xlabel = "Iterations", ylabel = "Relative residual", label = "LSQR")
	plot!(1 : maxiter_3D, log_3d_sflsmr.data[:resnorm] / norm(sino_3D), 
		  label = "sFLSMR")
	plot!(1 : maxiter_3D, log_3d_sflsqr.data[:resnorm] / norm(sino_3D), 
		  label = "sFLSQR")
	local p_3d_e = plot(1 : maxiter_3D, log_3d_lsqr.data[:err] / norm(P_3D), 
					 title = "Error norm", xlabel = "Iterations", ylabel = "Relative error", label = "LSQR")
	plot!(1 : maxiter_3D, log_3d_sflsmr.data[:err] / norm(P_3D), label = "sFLSMR")
	plot!(1 : maxiter_3D, log_3d_sflsqr.data[:err] / norm(P_3D), label = "sFLSQR")
	local p = plot(p_3d_r, p_3d_e, layout = (1, 2))
	savefig(p, "images/astra_3D_convergence.png")
	p
end

# ╔═╡ 68b2692b-969e-468e-9c14-52fe8d627b9f
begin
	P_3D_LSQR = reshape(x_3d_lsqr, size(P_3D))
	P_3D_sFLSMR = reshape(x_3d_sflsmr, size(P_3D))

	# Frame to show
	kframe = 64

	p_3d_orig = plot(colorview(Gray, P_3D[:,:,kframe]), title = "Original", axis = false, grid = false)
	p_3d_rec_lsqr = plot(colorview(Gray, P_3D_LSQR[:,:,kframe]), 
						 axis = false, grid = false, title = "LSQR")
	p_3d_rec_sflsmr = plot(colorview(Gray, P_3D_sFLSMR[:,:,kframe]),
						  axis = false, grid = false, title = "sFLSMR")
	local p = plot(p_3d_orig, p_3d_rec_lsqr, p_3d_rec_sflsmr, layout = (1, 3), size = (900, 300))
	savefig(p, "images/astra_3D_reconstruction.png")
	p
end

# ╔═╡ Cell order:
# ╠═8db89f60-40e3-4678-afd5-6c38353f467e
# ╠═4acf3d95-6e64-497c-9bc3-685efc6b6cf5
# ╠═da1291bf-7721-413c-a1d3-cb0cfa98be55
# ╠═8c9f662a-a2df-4c1d-8a33-5b4f7d5b9810
# ╠═f71630fb-ceee-4d06-97e5-93ff12a1d0a9
# ╠═229f044c-07f0-4455-93dd-97049856cae1
# ╠═304487ff-7820-45bc-ab1a-bebc4e943466
# ╠═dc25f23c-885f-4363-98ad-0e1cfc42c105
# ╠═c854544f-c530-4610-92aa-30cc5c26c5ed
# ╟─1de83827-05e3-45c9-8e81-5b2d402ba41a
# ╠═25296df7-b306-4bd8-8506-5ba6a30f3af4
# ╟─1298df86-76dc-42f7-89a8-2f6ce170a44d
# ╠═e00465b2-5291-4f07-a839-d76de1653d87
# ╟─b4df10b5-d145-4f01-89f5-0fd6d4a5fcd9
# ╠═04904555-678a-481f-a11b-809bab4b410e
# ╠═d31a26e5-c5d8-4906-97ff-d10fb16dd840
# ╟─beb8fc8d-6180-4c72-95dd-88e8fe66dfd7
# ╠═5d2e0bde-0f43-4f2a-88cf-9672146041dc
# ╠═e3c0b987-eda3-4239-8129-4f73fbbf49b6
# ╠═14e23257-f93f-49b5-bcf0-bc64771888f2
# ╠═75f48ab6-f7e3-4645-b65b-7ce62c417ce9
# ╠═a1a268b2-a93f-42a4-b5f2-be5f51464cca
# ╟─0387e840-749a-4c6e-86f3-9c3f1a8d29cf
# ╠═2d01291d-c440-4ed8-bc79-9d1a968971de
# ╠═c6b545e2-6e0f-4ec5-b7b5-848801849f0a
# ╠═68c2ecd6-ad6a-4ea3-b0fc-06ce2df103eb
# ╠═0aa0f1f4-d930-4f8a-8d1b-9d66c80bf1a0
# ╠═68b2692b-969e-468e-9c14-52fe8d627b9f
