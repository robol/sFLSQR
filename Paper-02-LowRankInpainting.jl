### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 2828aa2a-da40-11f0-a084-dd24beb2a9c2
# ╠═╡ show_logs = false
begin
	import Pkg; Pkg.activate()

	# Install all dependencies
	Pkg.add([ "Images", "TestImages", "DSP", "Revise", "Plots", "IterativeSolvers", "PlutoUI", "BenchmarkTools", "ProfileCanvas" ])
	
	using Images, TestImages, Revise, DSP, Plots
	using LinearAlgebra, IterativeSolvers, PlutoUI, BenchmarkTools, ProfileCanvas
	using DelimitedFiles;
	
	Plots.default(fontfamily = "Computer Modern", linewidth = 3, dpi = 600)
end

# ╔═╡ 002d2a1a-8854-423a-a568-3d7716e579ca
begin	
	include("./libs/SketchyLS.jl")
	using .SketchyLS
end;

# ╔═╡ 90cbae0b-d1a4-4b41-b27e-3de516a66a62
begin
	include("test-cases/operators.jl")
	include("test-cases/matrix-free.jl")
end

# ╔═╡ 3ff9b1eb-b440-4a94-99ac-09af85b963ea
md"""
# Low-Rank Cameraman regularization

This notebook uses the classical cameraman image and tests regularization with low-rank truncation as regularization. It is a follow-up of the first test with this image, where we mostly focus on the timings to run a fixed number of iterations.
"""

# ╔═╡ b7a99f87-d768-4a33-a774-d33231275f01
begin
	image = float64.(convert(Array{Gray}, testimage("house")))
	local p = plot(colorview(Gray, image), title = "Original image", grid = false, axis = false)
end

# ╔═╡ e4eb0542-868f-44db-98ef-96a84f443fd4
md"""
## Blurring

For the blurring operation, we define a PSF with Gaussian entries given by ``e^{-x^2 - y^2}``, for an appropriate sampling of ``x,y \in [-2, 2]^2``. We normalize to have summation equal to ``1`` to preserve the energy in the convolution operation.

The width of the PSF is controlled by the variable ```k_psf```, defined by the following slider.
"""

# ╔═╡ 08607d74-d524-44a3-a50f-f12c0c1ac147
@bind k_psf Slider(1 : 30, default = 15, show_value = true)

# ╔═╡ d9cad372-fcb0-4714-9389-6ffb5522d65d
begin
	local xx = exp.(-range(-2, 2, 2*k_psf + 1).^2)
	PSF = xx * xx'
	PSF = PSF / sum(PSF)
	plot(colorview(Gray, PSF / maximum(PSF)), title = "PSF", axis = false)
end

# ╔═╡ e13a7647-197f-4f10-91e9-d2c926511d45
md"""
The blurred image is obtained applying the ```blur``` function.
"""

# ╔═╡ 06121480-4654-4e55-a360-0fc547c9be94
begin
	blurred_image = blur(PSF, image);
	colorview(Gray, blurred_image);
end

# ╔═╡ 29aac9cc-fb8e-482d-80a3-e026056ef624
md"""
## Subsampling
To prepare the data for the inpainting operation, we remove a few rectangles in the image. The indices are chosen to make sure that the blurring "spreads" enough information to have some hope for recovery. Larger rectangles would require stronger blurring, and then the problem would become more difficult. 

The blur-and-subsample operation can be comebined in a single call by ```blur_and_subsample``` defined in ```operators.jl```. 
"""

# ╔═╡ 5cfb1e8b-e3c9-4d5d-9111-f70afe6f691f
begin
	# To prepare for the inpainting, we subsample some of the indices -- in fact 
	# setting them to zero in the image.
			I1 = [ i + size(blurred_image, 1) * j for i = 50:150 for j = 400:408 ]
			I2 = [ i + size(blurred_image, 1) * j for i = 300:305 for j = 10:100 ]
			II = vcat(I1, I2)
			bs = blur_and_subsample(PSF, II, image)
			bs2 = blur_and_subsample_T(PSF, II, bs)
			colorview(Gray, bs)
end

# ╔═╡ 6f8425ea-dbd8-4ec6-9b84-9588b34a11d5
md"# Noisy image recovery
We now add some non-negative noise to the image, and attempt at recovering the initial data with a fixed number of LSQR, with different strategies.

The parameters are set first, to make it easy to play with them.
"

# ╔═╡ 541d7f06-e72b-430f-9d42-8de188863895
@bind maxiter Slider(collect(4 : 2 : 100), show_value = true, default = 50)

# ╔═╡ 557f7bd2-cd07-45b9-b7a9-b685f307993f
@bind noise_level Slider(0.01 : 0.01 : 0.5, show_value = true, default = 0.05)

# ╔═╡ 4a8b65e5-44c7-4903-9837-72d13456de80
@bind trank Slider(10 : 5 : 100, show_value = true, default = 30)

# ╔═╡ 1e38b0e6-3fdf-4288-861b-3b6089286a56
begin
	noise = randn(size(bs, 1), size(bs, 2)); noise /= norm(noise)
	noise[II] .= 0
	bs_noise = bs + noise * noise_level * norm(bs)
	local p = plot(colorview(Gray, bs_noise), title = "Blurred and subsampled image", axis = false, grid = false)
	savefig(p, "images/cameraman_00_noise.png")
	p
end

# ╔═╡ 198ebbf2-371e-4032-8953-3cd080114956
md"""
We first define the operators that will be useful for all solvers.
"""

# ╔═╡ 70e8cfe0-e6c1-4fe2-86f8-c10a3ddcffb4
begin
	sz_x = (512, 512)
	sz_b = size(bs)

	A_inpaint = MatrixFreeOperator{Float64}(
		prod(sz_b), prod(sz_x),
		# Forward operator
		x -> reshape(
			blur_and_subsample(PSF, II, reshape(x, sz_x)), 
			prod(sz_b)
		),
		# Backward operator
		x -> reshape(
			blur_and_subsample_T(PSF, II, reshape(x, sz_b)), 
			prod(sz_x)
		)
	)
	
	x_true = reshape(image, prod(sz_x))
	rhs_noise = reshape(bs_noise, length(bs_noise))
end;

# ╔═╡ b9fb03fc-2431-4d84-837a-96e9587fb9e8
md"""
## Timings with different methods.

We now run a fixed number of iterations for the different methods, listed here:
* LSQR
* FLSQR + truncated SVD
* sFLSQR + truncated SVD
* sFLSQR + randomized VSD
* sFLSMR + truncated SVD
* sFLSMR + randomized SVD

Note that when running the benchmarks inside a Pluto notebook the results can have some oscillations. To reproduce these results, it is advisable to run the tests using julia directly. 
"""

# ╔═╡ 139804a2-e1b1-4787-9012-f14334233da5
# Timings for standard LSQR
time_lsqr = @benchmark lsqr($A_inpaint, $rhs_noise, maxiter = maxiter);

# ╔═╡ 8a4922f0-bdfe-4daf-a8de-11412088f6d8
# Timings for FLSQR with low-rank truncation
time_flsqr = @benchmark flsqr($A_inpaint, $rhs_noise, maxiter = maxiter, xtrunc = x -> low_rank_trunc(x, 512, 512, trank));

# ╔═╡ d3e37dc4-3795-4183-933c-78dffca85f65
# Timings for sFLSQR with low-rank truncation + countsketch
time_sflsqr = @benchmark sflsqr($A_inpaint, $rhs_noise, :countsketch, maxiter = maxiter, xtrunc = x -> low_rank_trunc(x, 512, 512, trank));

# ╔═╡ f116fea5-42a5-476a-a272-19763963808f
# Timings for sFLSQR with randomized low-rank truncation + countsketch
time_sflsqr_rmz = @benchmark sflsqr($A_inpaint, $rhs_noise, :countsketch, maxiter = maxiter, xtrunc = x -> low_rank_trunc_rmz(x, 512, 512, trank));

# ╔═╡ a97acba6-03fb-46f4-b6e1-2434c6bf05d1
# Time for sFLSMR with low-rank truncation + countsketch
time_sflsmr_cs = @benchmark sflsmr($A_inpaint, $rhs_noise, :countsketch, maxiter = maxiter, xtrunc = x -> low_rank_trunc(x, 512, 512, trank));

# ╔═╡ a774c309-9192-41fe-a7a4-e26c5e85a7c9
# Timings for sFLSMR with low-rank truncation using randomized SVD + countsketch
time_sflsmr_rmz = @benchmark sflsmr($A_inpaint, $rhs_noise, :countsketch, maxiter = maxiter, xtrunc = x -> low_rank_trunc_rmz(x, 512, 512, $trank));

# ╔═╡ 74ac05e1-2a24-4f1f-92e2-3296cf3f2cd0
begin
	local coll = (time_lsqr, time_flsqr, time_sflsqr, time_sflsmr_cs, time_sflsqr_rmz, time_sflsmr_rmz)
	local times = [ median(x.times) / 1e9 for x in coll ]
	hline([median(time_lsqr.times) / 1e9], label = "LSQR", linestyle = :dash)
	local p = bar!([ "LSQR", "FLSQR", "sFLSQR", 
					 "sFLSMR", "sFLSQR-RND", "sFLSMR-RND" ], 
		times, label = "Time (s)", ylabel = "seconds", 
				   legend = :topright, xlims = [2, 9], xrotation = 25)
	writedlm("paper_02_times.dat", times)
	savefig(p, "images/paper_02_bar_times.png")
	p
end

# ╔═╡ 717f8d5a-3a17-4e9e-8e73-2bccbd7f50f0
x_flsqr, log_flsqr = flsqr(A_inpaint, rhs_noise, maxiter = maxiter, xtrunc = x -> low_rank_trunc(x, 512, 512, trank), log = true, xex = x_true);

# ╔═╡ b559b778-7a47-4ac1-ae91-0425890ec218
x_sflsmr, log_sflsmr = sflsmr(A_inpaint, rhs_noise, :countsketch, maxiter = maxiter, xtrunc = x -> low_rank_trunc(x, 512, 512, trank), log = true, xex = x_true);

# ╔═╡ d19e60d0-7c07-49d0-b73a-26bd8a5f23a6
x_sflsmr_rmz, log_sflsmr_rmz = sflsmr(A_inpaint, rhs_noise, :countsketch, maxiter = maxiter, xtrunc = x -> low_rank_trunc_rmz(x, 512, 512, trank), log = true, xex = x_true);

# ╔═╡ da679dac-fe97-41ce-b31c-47083be4ca44
begin
	local p1 = plot(colorview(Gray, reshape(x_flsqr, 512, 512)), axis = nothing,
					framestyle = :none, title = "FLSQR", ylims = (1, 512))
	local p2 = plot(colorview(Gray, reshape(x_sflsmr, 512, 512)), axis = nothing, framestyle = :none, title = "sFLSMR", ylims = (1, 512))
	local p3 = plot(colorview(Gray, reshape(x_sflsmr_rmz, 512, 512)), axis = nothing, framestyle = :none, title = "sFLSMR-RND", ylims = (1, 512))
	local p = plot(p1, p2, p3, layout = (1, 3), framestyle = :none, axis = nothing, size = (900, 300))
	savefig(p, "images/cameraman-rnd.png")
	p
end

# ╔═╡ d80a235c-8713-42d2-8632-c7a348bc03f0
begin
	plot(1 : maxiter, log_flsqr.data[:resnorm] / norm(rhs_noise), label = "FLSQR")
	plot!(1 : maxiter, log_sflsmr.data[:resnorm] / norm(rhs_noise), label = "sFLSMR")
	local p1 = plot!(1 : maxiter, log_sflsmr_rmz.data[:resnorm] / norm(rhs_noise), label = "sFLSMR-RND", xlabel = "Iterations", ylabel = "Relative residual")	
	plot(1 : maxiter, log_flsqr.data[:err] / norm(x_true), label = "FLSQR")
	plot!(1 : maxiter, log_sflsmr.data[:err] / norm(x_true), label = "sFLSMR")
	local p2 = plot!(1 : maxiter, log_sflsmr_rmz.data[:err] / norm(x_true), label = "sFLSMR-RND", xlabel = "Iterations", ylabel = "Relative error")
	local p = plot(p1, p2, layout = (1, 2), size = (800, 400))
	savefig(p, "images/cameraman-rnd-convergence.png")
	p
end

# ╔═╡ Cell order:
# ╠═2828aa2a-da40-11f0-a084-dd24beb2a9c2
# ╠═90cbae0b-d1a4-4b41-b27e-3de516a66a62
# ╠═002d2a1a-8854-423a-a568-3d7716e579ca
# ╟─3ff9b1eb-b440-4a94-99ac-09af85b963ea
# ╠═b7a99f87-d768-4a33-a774-d33231275f01
# ╟─e4eb0542-868f-44db-98ef-96a84f443fd4
# ╠═08607d74-d524-44a3-a50f-f12c0c1ac147
# ╠═d9cad372-fcb0-4714-9389-6ffb5522d65d
# ╟─e13a7647-197f-4f10-91e9-d2c926511d45
# ╠═06121480-4654-4e55-a360-0fc547c9be94
# ╟─29aac9cc-fb8e-482d-80a3-e026056ef624
# ╠═5cfb1e8b-e3c9-4d5d-9111-f70afe6f691f
# ╟─6f8425ea-dbd8-4ec6-9b84-9588b34a11d5
# ╠═541d7f06-e72b-430f-9d42-8de188863895
# ╠═557f7bd2-cd07-45b9-b7a9-b685f307993f
# ╠═4a8b65e5-44c7-4903-9837-72d13456de80
# ╠═1e38b0e6-3fdf-4288-861b-3b6089286a56
# ╟─198ebbf2-371e-4032-8953-3cd080114956
# ╠═70e8cfe0-e6c1-4fe2-86f8-c10a3ddcffb4
# ╟─b9fb03fc-2431-4d84-837a-96e9587fb9e8
# ╠═139804a2-e1b1-4787-9012-f14334233da5
# ╠═8a4922f0-bdfe-4daf-a8de-11412088f6d8
# ╠═d3e37dc4-3795-4183-933c-78dffca85f65
# ╠═f116fea5-42a5-476a-a272-19763963808f
# ╠═a97acba6-03fb-46f4-b6e1-2434c6bf05d1
# ╠═a774c309-9192-41fe-a7a4-e26c5e85a7c9
# ╠═74ac05e1-2a24-4f1f-92e2-3296cf3f2cd0
# ╠═717f8d5a-3a17-4e9e-8e73-2bccbd7f50f0
# ╠═b559b778-7a47-4ac1-ae91-0425890ec218
# ╠═d19e60d0-7c07-49d0-b73a-26bd8a5f23a6
# ╠═da679dac-fe97-41ce-b31c-47083be4ca44
# ╠═d80a235c-8713-42d2-8632-c7a348bc03f0
