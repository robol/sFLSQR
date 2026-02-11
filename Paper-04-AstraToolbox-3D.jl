### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 52dda670-4c22-450b-8273-70f507850057
# ╠═╡ show_logs = false
import Pkg; Pkg.activate(); Pkg.add(["Plots", "PyCall", "Images", "IterativeSolvers", "DSP", "BenchmarkTools" ])

# ╔═╡ 072575a4-5e34-4eed-ac31-dd32d4dd75c7
using Plots, Images, IterativeSolvers, LinearAlgebra, DSP, BenchmarkTools;

# ╔═╡ 467cddf7-3c4d-4d80-b5e0-8611c435fa2e
begin
	include("libs/SketchyLS.jl")
	using .SketchyLS
    Plots.default(fontfamily = "Computer Modern", linewidth = 3, dpi = 600)
end;

# ╔═╡ a563fffc-4bdb-465b-ac11-89f000ada208
begin
	include("test-cases/operators.jl");
	include("test-cases/astra-toolbox.jl")
end

# ╔═╡ 9f12597c-eb8b-4fd9-aabb-f9a2e2693c0f
noise_level = 0.05

# ╔═╡ a94724ac-c387-4994-bbae-1c059fd717ad
ktrunc = 60

# ╔═╡ eb693c5e-067a-47dd-a0e9-6b9d5b88f16c
maxiter = 50

# ╔═╡ b4e0680d-0a8b-43d0-929f-8d75693dcb1e
begin
	(A_3D, P_3D, sino_3D) = AstraCreate3DGPUTestProblem(256, 420, 420, 160, noise_level)
	local noise = rand(Float32, size(sino_3D)); noise /= norm(noise)
	sino_3D_noise = sino_3D + noise * noise_level * norm(sino_3D);
end;

# ╔═╡ 8d42883c-e157-4b05-a6ec-87722ffa0da8
colorview(Gray, P_3D[:,:,128])

# ╔═╡ 01ca2eda-baf7-4fdf-92e6-5d684e4ffe8b
md"""
## Approximate transposes
We now verify the the transposes are not transposes, by checking that $x^T A y \neq y^T A^\sharp x$.
"""

# ╔═╡ 53004806-5630-489c-8b3c-8488d361c24b
begin
	# Verify the equality x' * A * y == y' * A' * x
	local x = rand(length(sino_3D));
	local y = rand(length(P_3D))
	x /= norm(x); y /= norm(y)

	local sp_1 = x' * (A_3D * y)
	local sp_2 = y' * (A_3D' * x)
	abs(sp_1 - sp_2)
end

# ╔═╡ 85127f9c-900b-4130-b7b4-5b5d96a29cb2
s = svdvals(reshape(P_3D, size(P_3D, 1) * size(P_3D, 2), size(P_3D, 3)))

# ╔═╡ 80ef5a50-1a83-4069-8098-1abe4a49fe4a
md"""
## Decaying singular values
The time-dependent image has decaying singular values along the third dimension (which represents time); we exploit this to regularize.
"""

# ╔═╡ dd0f1344-70c8-4735-9a36-bea0a41de1fb
plot(1 : 70, s[1:70] / s[1], yscale = :log10, ylabel = "\$\\sigma_j / \\sigma_1\$", xlabel = "j", label = "Singular values")

# ╔═╡ 5181c752-dbbf-4942-8cc8-e3b98bdd7db8
md"""
## Solvers
"""

# ╔═╡ 4aad04db-ba54-425f-bc91-fd47dc827008
x_3d_lsqr, log_3d_lsqr = lsqr_xex(A_3D, 
								  reshape(sino_3D_noise, length(sino_3D)), 
								  maxiter = maxiter, log = true, 
								  xex = reshape(P_3D, length(P_3D)));

# ╔═╡ c45a07a1-c3ea-47eb-a1e9-4f131100908b
x_3d_sflsqr, log_3d_sflsqr = sflsqr(A_3D, 
					reshape(sino_3D_noise, length(sino_3D)), 
					:countsketch,
					xtrunc = x -> low_rank_trunc_rmz(x, size(P_3D, 1) * size(P_3D, 2), size(P_3D, 3), ktrunc),
					maxiter = maxiter, log = true, 
					xex = reshape(P_3D, length(P_3D)));

# ╔═╡ 805539d1-ee55-4986-be89-1acb97a49aa3
x_3d_sflsmr, log_3d_sflsmr = sflsmr(A_3D, 
									reshape(sino_3D_noise, length(sino_3D)), 
									:countsketch, 
									xtrunc = x -> low_rank_trunc_rmz(x, size(P_3D, 1) * size(P_3D, 2), size(P_3D, 3), ktrunc),
									maxiter = maxiter, log = true, 
									xex = reshape(P_3D, length(P_3D)));

# ╔═╡ 50344920-e7bf-44d1-822b-1b8c1b0a150e
begin
	local p_3d_r = plot(1 : maxiter, log_3d_lsqr.data[:resnorm] / norm(sino_3D), 
					 title = "Residual norm", xlabel = "Iterations", ylabel = "Relative residual", label = "LSQR")
	plot!(1 : maxiter, log_3d_sflsqr.data[:resnorm] / norm(sino_3D), 
		  label = "sFLSQR")
	plot!(1 : maxiter, log_3d_sflsmr.data[:resnorm] / norm(sino_3D), 
		  label = "sFLSMR")
	local p_3d_e = plot(1 : maxiter, log_3d_lsqr.data[:err] / norm(P_3D), 
					 title = "Error norm", xlabel = "Iterations", ylabel = "Relative error", label = "LSQR")
	plot!(1 : maxiter, log_3d_sflsqr.data[:err] / norm(P_3D), label = "sFLSQR")
	plot!(1 : maxiter, log_3d_sflsmr.data[:err] / norm(P_3D), label = "sFLSMR")
	local p = plot(p_3d_r, p_3d_e, layout = (1, 2))
	savefig(p, "images/astra_3D_convergence.png")
	p
end

# ╔═╡ 003816ae-4d1d-4ab6-8d84-e41a469e3428
begin
	P_3D_LSQR = reshape(x_3d_lsqr, size(P_3D))
	P_3D_sFLSMR = reshape(x_3d_sflsmr, size(P_3D))
end;

# ╔═╡ 5a60655f-95f5-420c-b492-71530e025435
begin
	# Frame to show
	local kframe = 128

	p_3d_orig = plot(colorview(Gray, P_3D[:,:,kframe]), title = "Original", axis = false, grid = false)
	p_3d_rec_lsqr = plot(colorview(Gray, P_3D_LSQR[:,:,kframe]), 
						 axis = false, grid = false, title = "LSQR")
	p_3d_rec_sflsmr = plot(colorview(Gray, P_3D_sFLSMR[:,:,kframe]),
						  axis = false, grid = false, title = "sFLSMR")
	local p = plot(p_3d_orig, p_3d_rec_lsqr, p_3d_rec_sflsmr, layout = (1, 3), size = (900, 300))
	savefig(p, "images/astra_3D_reconstruction.png")
	p
end

# ╔═╡ 656e7639-6ac6-435c-a2af-83b858bce990
begin
    # Frames to show
    local kframes = (64, 128, 140)

    # Build a 3×3 grid: rows = frames, cols = (Original, LSQR, sFLSMR)
    local plots = []
    for k in kframes
        push!(plots,
            plot(colorview(Gray, P_3D[:,:,k]),
                 title = "Original (k=$k)", axis = false, grid = false)
        )
        push!(plots,
            plot(colorview(Gray, P_3D_LSQR[:,:,k]),
                 title = "LSQR (k=$k)", axis = false, grid = false)
        )
        push!(plots,
            plot(colorview(Gray, P_3D_sFLSMR[:,:,k]),
                 title = "sFLSMR (k=$k)", axis = false, grid = false)
        )
    end

    local p = plot(plots..., layout = (3, 3), size = (900, 900))
    savefig(p, "images/astra_3D_reconstruction_3frames.png")
    p
end

# ╔═╡ Cell order:
# ╠═52dda670-4c22-450b-8273-70f507850057
# ╠═072575a4-5e34-4eed-ac31-dd32d4dd75c7
# ╠═a563fffc-4bdb-465b-ac11-89f000ada208
# ╠═467cddf7-3c4d-4d80-b5e0-8611c435fa2e
# ╠═9f12597c-eb8b-4fd9-aabb-f9a2e2693c0f
# ╠═a94724ac-c387-4994-bbae-1c059fd717ad
# ╠═eb693c5e-067a-47dd-a0e9-6b9d5b88f16c
# ╠═b4e0680d-0a8b-43d0-929f-8d75693dcb1e
# ╠═8d42883c-e157-4b05-a6ec-87722ffa0da8
# ╟─01ca2eda-baf7-4fdf-92e6-5d684e4ffe8b
# ╠═53004806-5630-489c-8b3c-8488d361c24b
# ╠═85127f9c-900b-4130-b7b4-5b5d96a29cb2
# ╟─80ef5a50-1a83-4069-8098-1abe4a49fe4a
# ╠═dd0f1344-70c8-4735-9a36-bea0a41de1fb
# ╟─5181c752-dbbf-4942-8cc8-e3b98bdd7db8
# ╠═4aad04db-ba54-425f-bc91-fd47dc827008
# ╠═c45a07a1-c3ea-47eb-a1e9-4f131100908b
# ╠═805539d1-ee55-4986-be89-1acb97a49aa3
# ╠═50344920-e7bf-44d1-822b-1b8c1b0a150e
# ╠═003816ae-4d1d-4ab6-8d84-e41a469e3428
# ╠═5a60655f-95f5-420c-b492-71530e025435
# ╠═656e7639-6ac6-435c-a2af-83b858bce990
