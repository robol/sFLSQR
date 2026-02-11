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
	using LinearAlgebra, IterativeSolvers, PlutoUI, BenchmarkTools, ProfileCanvas, Plots.PlotMeasures
	
	Plots.default(linewidth = 3, dpi = 600, fontfamily = "Computer Modern")
end

# ╔═╡ 002d2a1a-8854-423a-a568-3d7716e579ca
begin
	include("./libs/SketchyLS.jl")
	using .SketchyLS
end;

# ╔═╡ 1dbcbebe-a242-4816-869e-30809ce2d3a8
begin
	include("test-cases/operators.jl")
	include("test-cases/matrix-free.jl")
end

# ╔═╡ 3ff9b1eb-b440-4a94-99ac-09af85b963ea
md"""
# Low-Rank Cameraman regularization

This notebook uses the classical cameraman image and tests regularization with low-rank truncation as regularization.
"""

# ╔═╡ b7a99f87-d768-4a33-a774-d33231275f01
begin
	image = float64.(convert(Array{Gray}, testimage("house")))
	local p = plot(colorview(Gray, image), title = "Original image", grid = false, axis = false)
	savefig(p, "images/cameraman.png")
	p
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

	local p = plot(colorview(Gray, bs), title = "Blurred and subsampled image", axis = false, grid = false)
	savefig(p, "images/cameraman_00.png")
	p
end

# ╔═╡ b1c04796-365a-473f-85b4-500d3a909ec2
begin
	# Demonstrating the singular value decay in the house image
	local sv = svdvals(image)

	local p = plot(sv[1:100] ./ sv[1], yaxis = :log10, title = "Singular values of the house image", xlabel = "j", ylabel = "\$\\sigma_j / \\sigma_1\$", label = "singular values")
	savefig(p, "images/house_sv.png")
	p
end

# ╔═╡ 6f8425ea-dbd8-4ec6-9b84-9588b34a11d5
md"# Noisy image recovery
We now add some non-negative noise to the image, and attempt at recovering the initial data with a fixed number of LSQR, with different strategies:
 * **Standard LSQR**
 * **FLSQR + low-rank trunctation**: We truncate basis vectors at a target rank (trank, see below), to impose structure in the solution.
 * **Sketched FLSQR**: We test this in two variants: *Gaussian sketching*, and *adapted sketching*, obtained by applying the operator to Gaussian vectors, to mimic the sketching of normal equations. 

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
	local p = plot(colorview(Gray, bs_noise), title = "Blurred and subsampled image + noise", axis = false, grid = false)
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
## Standard LSQR
We now run standard LSQR, with the parameters set above. Note that you may have to tune your number of iterations to see a meaningful image. 

Since the built-in LSQR does not support tracking the error, we run our own implementation of LSQR with only a few line changes, that optionally check the error during the iteration when the exact solution is provided.
"""

# ╔═╡ 612ddde6-d9d8-4e4f-825d-e09554e6e783
x_lsqr, history_lsqr = lsqr_xex(A_inpaint, rhs_noise, maxiter = maxiter, log = true, xex = reshape(image, 512^2));

# ╔═╡ 3acde68f-ffa5-4a19-9104-34136374e06c
begin
	best_idx = argmin(history_lsqr.data[:err])
	x_lsqr_30 = lsqr_xex(A_inpaint, rhs_noise, maxiter = best_idx);
	best_idx
end

# ╔═╡ 0cf28672-51b0-45d3-bcef-80d19cad5f66
begin
	rec_lsqr = plot(colorview(Gray, reshape(x_lsqr, sz_x)), 
				axis = false, grid = false, title = "LSQR Recovered image")
	savefig(rec_lsqr, "images/paper_00_lsqr_50.png")
	rec_lsqr
end

# ╔═╡ 383203cc-a3c7-4e51-81be-fe91b19c7223
begin
	rec_lsqr_30 = plot(colorview(Gray, reshape(x_lsqr_30, sz_x)), 
				axis = false, grid = false, title = "LSQR Recovered image")
	savefig(rec_lsqr_30, "images/paper_00_lsqr_30.png")
	rec_lsqr_30
end

# ╔═╡ 46f7ab09-409e-40aa-a546-076f2604ff23
begin
	res_lsqr = plot(1 : history_lsqr.iters, 
					history_lsqr.data[:resnorm] / norm(rhs_noise),
					title = "Relative Residual", 
					label = "LSQR", 
					xlabel = "Iterations")
	err_lsqr = plot(1 : history_lsqr.iters, 
					history_lsqr.data[:err] / norm(image),
					title = "Relative Error", 
					label = "LSQR", 
					xlabel = "Iterations")	
	local p = plot(res_lsqr, err_lsqr, layout = (1, 2), size = (800, 300), 
				  bottom_margin = 10mm)
	savefig(p, "images/plot_00_lsqr.png")
	p
end

# ╔═╡ 5893b976-bea0-47e4-9d1a-f2f71dc9847e
# For presentation only: we try to run a number of 5,10, 20, 30 iterations to see 
# how the image improves
begin
	for nit = [10, 20, 30, 40]
		local xx = lsqr(A_inpaint, rhs_noise, maxiter = nit)
		local pp = plot(colorview(Gray, reshape(xx, sz_x)), 
						title = "$(nit) LSQR iterations", grid = false, axis = false)
		savefig(pp, "images/ex_00_$(nit)_lsqr.png")
	end
end

# ╔═╡ b05fa6a5-e744-4872-9351-375376612330
md"""
# Low-rank structure in the solution
Since the recovered solution is not fully satisfactory, we add a low-rank enforcement in the basis vectors, turning our focus on FLSQR, where at each step perform a truncate SVD at fixed rank.
"""

# ╔═╡ 32b7bcd6-4d41-402c-90f0-c855ea02c6a5
x_flsqr, history_flsqr = flsqr(A_inpaint, 
							   xtrunc = x -> low_rank_trunc(x, 512, 512, trank),
							   xex = reshape(image, 512^2), 
							   rhs_noise, maxiter = maxiter, log = true);

# ╔═╡ 8ad9f0b4-9f8b-4195-82de-20c614ad9aab
begin
	rec_flsqr = plot(colorview(Gray, reshape(x_flsqr, sz_x)), 
				axis = false, grid = false, title = "FLSQR Recovered image")
	savefig(rec_flsqr, "images/paper_00_flsqr_50.png")
	rec_flsqr
end

# ╔═╡ c26eb96f-b91a-4d77-8c9a-7550397e3564
begin
	res_flsqr = plot(1 : history_lsqr.iters, 
					history_lsqr.data[:resnorm] / norm(rhs_noise),
					title = "Relative Residual", 
					label = "LSQR", 
					xlabel = "Iterations")	
	res_flsqr = plot!(1 : history_flsqr.iters, 
					history_flsqr.data[:resnorm] / norm(rhs_noise),
					title = "Relative Residual", 
					label = "FLSQR")
	err_flsqr = plot(1 : history_lsqr.iters, 
					history_lsqr.data[:err] / norm(image),
					title = "Relative Error", 
					label = "LSQR", 
					xlabel = "Iterations")
	err_flsqr = plot!(1 : history_flsqr.iters, 
					history_flsqr.data[:err] / norm(image),
					title = "Relative Error", 
					label = "FLSQR")
	local p = plot(res_flsqr, err_flsqr, layout = (1, 2), 
				   size = (800, 300), bottom_margin = 10mm)
	savefig(p, "images/plot_00_flsqr.png")
	p
end

# ╔═╡ fc81b8e7-fd7c-47de-9c79-e83bfcdd9f1f
md"""
## Timings
The two methods do not have the same cost. We make a comparison without tracking the error (which adds additional computational burden).
"""

# ╔═╡ 9a5008d7-9376-447b-9daf-4c6580da6d35
# ╠═╡ disabled = true
#=╠═╡
@btime lsqr(A_inpaint, rhs_noise, maxiter = maxiter);
  ╠═╡ =#

# ╔═╡ 76db0669-d12c-4bc8-a3d1-4f827b28a9a4
# ╠═╡ disabled = true
#=╠═╡
@btime flsqr(A_inpaint, xtrunc = x -> low_rank_trunc(x, 512, 512, trank), rhs_noise, maxiter = maxiter);
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═2828aa2a-da40-11f0-a084-dd24beb2a9c2
# ╠═002d2a1a-8854-423a-a568-3d7716e579ca
# ╠═1dbcbebe-a242-4816-869e-30809ce2d3a8
# ╟─3ff9b1eb-b440-4a94-99ac-09af85b963ea
# ╠═b7a99f87-d768-4a33-a774-d33231275f01
# ╟─e4eb0542-868f-44db-98ef-96a84f443fd4
# ╠═08607d74-d524-44a3-a50f-f12c0c1ac147
# ╠═d9cad372-fcb0-4714-9389-6ffb5522d65d
# ╟─e13a7647-197f-4f10-91e9-d2c926511d45
# ╠═06121480-4654-4e55-a360-0fc547c9be94
# ╟─29aac9cc-fb8e-482d-80a3-e026056ef624
# ╠═5cfb1e8b-e3c9-4d5d-9111-f70afe6f691f
# ╠═b1c04796-365a-473f-85b4-500d3a909ec2
# ╟─6f8425ea-dbd8-4ec6-9b84-9588b34a11d5
# ╠═541d7f06-e72b-430f-9d42-8de188863895
# ╠═557f7bd2-cd07-45b9-b7a9-b685f307993f
# ╠═4a8b65e5-44c7-4903-9837-72d13456de80
# ╠═1e38b0e6-3fdf-4288-861b-3b6089286a56
# ╟─198ebbf2-371e-4032-8953-3cd080114956
# ╠═70e8cfe0-e6c1-4fe2-86f8-c10a3ddcffb4
# ╟─b9fb03fc-2431-4d84-837a-96e9587fb9e8
# ╠═612ddde6-d9d8-4e4f-825d-e09554e6e783
# ╠═3acde68f-ffa5-4a19-9104-34136374e06c
# ╠═0cf28672-51b0-45d3-bcef-80d19cad5f66
# ╠═383203cc-a3c7-4e51-81be-fe91b19c7223
# ╠═46f7ab09-409e-40aa-a546-076f2604ff23
# ╠═5893b976-bea0-47e4-9d1a-f2f71dc9847e
# ╟─b05fa6a5-e744-4872-9351-375376612330
# ╠═32b7bcd6-4d41-402c-90f0-c855ea02c6a5
# ╠═8ad9f0b4-9f8b-4195-82de-20c614ad9aab
# ╠═c26eb96f-b91a-4d77-8c9a-7550397e3564
# ╟─fc81b8e7-fd7c-47de-9c79-e83bfcdd9f1f
# ╠═9a5008d7-9376-447b-9daf-4c6580da6d35
# ╠═76db0669-d12c-4bc8-a3d1-4f827b28a9a4
