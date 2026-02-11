### A Pluto.jl notebook ###
# v0.20.13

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

# ╔═╡ 745ab106-6eb4-11f0-2211-2f2723b8e088
begin
	import Pkg; Pkg.activate()
	
	Pkg.add("DSP")
	
	
	using Images, TestImages,Revise,DSP,Plots,LinearAlgebra,IterativeSolvers,PlutoUI,BenchmarkTools,ProfileCanvas;
end

# ╔═╡ eb498f37-a7db-4f49-a42c-86ee435004f5
begin	
	include("test-cases/operators.jl")	
	include("test-cases/matrix-free.jl")
	include("libs/SketchyLS.jl")
	using .SketchyLS
	Plots.default(titlefont = (10, "Palatino Roman"))
end;

# ╔═╡ 3ae6ce8a-2492-4099-bd7b-492309b36725
md"""
# Low-Rank Cameraman regularization

This notebook replicates the experimento for the cameraman regularization, allowing for low-rank truncation in the FLSQR Skecthed implementation. We use the one with the A-adapted sketching as it seems to be the most performant.
"""

# ╔═╡ c156d075-eaa1-425a-8ee8-1e0491434d92
begin
	image = float64.(convert(Array{Gray}, testimage("house")))
	colorview(Gray, image)
end

# ╔═╡ 42a93a68-e6ab-4e83-acdd-78a55ddf7d07
md"""
## Blurring

For the blurring operation, we define a PSF with Gaussian entries given by ``e^{-x^2 - y^2}``, for an appropriate sampling of ``x,y \in [-2, 2]^2``. We normalize to have summation equal to ``1`` to preserve the energy in the convolution operation.

The width of the PSF is controlled by the variable ```k_psf```, defined by the following slider.
"""

# ╔═╡ b070facd-08fb-4d03-a887-729548a02f82
@bind k_psf Slider(1 : 30, default = 10, show_value = true)

# ╔═╡ 736a4ff1-3ea9-482a-bad4-b36a2c0b929d
begin
	local xx = exp.(-range(-2, 2, 2*k_psf + 1).^2)
	PSF = xx * xx'
	PSF = PSF / sum(PSF)
	plot(colorview(Gray, PSF / maximum(PSF)), title = "PSF", axis = false)
end

# ╔═╡ 76dc8065-9a4c-4e8e-8aa9-b5024c2ab213
md"""
The blurred image is obtained applying the ```blur``` function.
"""

# ╔═╡ 322e708a-912e-4a2f-97c4-bbbafd6bf007
begin
	blurred_image = blur(PSF, image);
	colorview(Gray, blurred_image);
end

# ╔═╡ 275fb2f3-7b8f-4f3e-968e-891d11c6efd1
md"""
## Subsampling
To prepare the data for the inpainting operation, we remove a few rectangles in the image. The indices are chosen to make sure that the blurring "spreads" enough information to have some hope for recovery. Larger rectangles would require stronger blurring, and then the problem would become more difficult. 

The blur-and-subsample operation can be comebined in a single call by ```blur_and_subsample``` defined in ```operators.jl```. 
"""

# ╔═╡ 2d85df76-3279-4746-91fa-253e917561dd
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

# ╔═╡ fd78af65-ea55-44a7-8b16-346c413f9228
md"# Noisy image recovery
We now add some non-negative noise to the image, and attempt at recovering the initial data with a fixed number of LSQR, with different strategies:
 * **Standard LSQR**: Called as FLSQR, because we are using the same implementation that    will be useful later on when dealing with the flexible variant.
 * **Sketched FLSQR**: We test this in two variants: *Gaussian sketching*, and *adapted sketching*, obtained by applying the operator to Gaussian vectors, to mimic the sketching of normal equations. 

The parameters are set first, to make it easy to play with them.
"

# ╔═╡ bfcf1282-a2fb-4a49-adb1-3e3f33c0b8fe
@bind maxiter Slider(collect(5 : 5 : 50), show_value = true, default = 30)

# ╔═╡ a1d79e51-9cb6-4ad3-9aea-2a737a1a3f28
@bind noise_level Slider(0.01 : 0.01 : 0.5, show_value = true, default = 0.15)

# ╔═╡ 6c4f5e20-a542-452d-ba86-e03810019f8d
@bind trank Slider(1 : 100, show_value = true, default = 50)

# ╔═╡ 8ba15a4d-1e10-4e62-8eef-d225363a4e15
begin
	bs_noise = bs + rand(size(bs, 1), size(bs, 2)) * noise_level
	colorview(Gray, bs_noise)
end

# ╔═╡ 5905d121-c571-436a-95a6-91d6c3698725
md"""
We first define the operators that will be useful for all solvers.
"""

# ╔═╡ fb05eb06-397d-4998-a126-2623ce9082a6
begin
	sz_x = (512, 512)
	sz_b = size(bs)
	
	# A is the blur and inpaint operator, combined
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

# ╔═╡ a9ac5301-1c93-4ad4-9b3d-4b33e7aad45c
md"""
## Standard FLSQR
We now run standard FLSQR, with the parameters set above. Note that you may have to tune your number of iterations to see a meaningful image. 
"""

# ╔═╡ 9fc5c9a1-2709-4f8c-b3b7-0834e38f6930
x_lsqr, history_lsqr = flsqr(A_inpaint, rhs_noise, 
							 maxiter = maxiter, 
							 log = true, xex = x_true);

# ╔═╡ 776bdbfa-a969-44b1-bf68-6b2f4173b503
begin
	rec_lsqr = plot(colorview(Gray, reshape(x_lsqr, sz_x)), 
					axis = false, title = "LSQR Recovered image")
	err_lsqr = plot(1 : history_lsqr.iters, 
					history_lsqr.data[:err],
					title = "Error", 
					label = "FLSQR", 
					xlabel = "Iterations")
	plot(rec_lsqr, err_lsqr, layout = (1, 2))
end

# ╔═╡ 03c168fe-1d93-4cf7-8e49-3df1b8560156
md"""
## Low-Rank FLSQR

Since we know that the image is well-approximated by a low-rank matrix, we can further improve our results by imposing the low-rank structure inside the flexible low-rank scheme. Notice that this is the first instance where we actually need the flexible framework, and the previous call to LSQR could have been much more efficient.
"""

# ╔═╡ c74b254b-0a4a-4234-9277-9687bbe6f56c
x_lsqr_lr, history_lsqr_lr = SketchyLS.flsqr(A_inpaint, rhs_noise,
								   xtrunc = x -> low_rank_trunc(x, 512, 512, trank),
								   maxiter = maxiter, log = true,
								   xex = x_true);

# ╔═╡ 6796809c-5326-45af-9da9-1c42214d8322
begin
	rec_lsqr_lr = plot(colorview(Gray, reshape(x_lsqr_lr, sz_x)), 
				  	axis = false, title = "FLSQR-LR Recovered image")
	plot(1 : history_lsqr.iters, history_lsqr.data[:err], label = "FLSQR")
	err_lsqr_lr = plot!(1 : history_lsqr_lr.iters, 
						history_lsqr_lr.data[:err],
						title = "Error", 
						label = "FLSQR-LR", 
						xlabel = "Iterations",
					   legend = :topright)
	plot(rec_lsqr_lr, err_lsqr_lr, layout = (1, 2))
end

# ╔═╡ 7fb2e5ac-05fa-4fa9-8957-5e0a66eeb23b
md"""
To check the low-rank approximability of the image, we can plot ths singular values, and make sure that wth a few of them we can obtain an approximation within the accuracy expected for the problem at hand. 

When available, we can use this information to select the truncation rank.
"""

# ╔═╡ b1885728-b067-498e-bdef-9427b4123e22
begin
	sing_values = svd(reshape(x_true, 512, 512)).S
	plot(1 : 100, sing_values[1:100] ./ sing_values[1], yaxis = :log, title = "Cameraman singular values", xlabel = "j", ylabel = "σ_j / σ_1", label = 
		 "σ_j / σ_1", fmt = :png)
end

# ╔═╡ f3566cdc-273c-429c-a91d-5f071b9f890f
plot(err_lsqr_lr, legend = :bottomleft, fmt = :png)

# ╔═╡ bfc67d83-ca42-449c-aa82-9aa50b4f7d64
md"""
## Low-Rank Sketched FLSQR
We now replicate the same example with sketching, instead of running the full FLSQR. We seem to recover a good convergence behavior.
"""

# ╔═╡ 65fbdac2-ed6a-4b36-9559-66265351e5e6
begin
    S_ag = zeros(2 * maxiter + 1, prod(sz_b))
	for i = 1 : size(S_ag, 1)
		S_ag[i, :] = A_inpaint * randn(prod(sz_x))
	end

	x_sflsqr_lr, history_sflsqr_lr = SketchyLS.sflsqr(A_inpaint, rhs_noise, S_ag,
							xtrunc = x -> low_rank_trunc(x, 512, 512, trank),
							maxiter = maxiter, log = true,
							xex = x_true);
end;

# ╔═╡ 2130b559-7fd4-4e4a-a0d9-173f00abada1
begin
	rec_sflsqr_lr = plot(colorview(Gray, reshape(x_sflsqr_lr, sz_x)), 
				  	axis = false, title = "SFLSQR-A-LR Recovered image")
	plot(1 : history_lsqr.iters, history_lsqr.data[:err], label = "FLSQR")
	plot!(1 : history_lsqr_lr.iters, history_lsqr_lr.data[:err], label = "FLSQR-LR")
	err_sflsqr_lr = plot!(1 : history_sflsqr_lr.iters, 
						  history_sflsqr_lr.data[:err],
						  title = "Error", 
						  label = "SFLSQR-LR-A", 
						  xlabel = "Iterations", 
						  legend_position = :topright)
	plot(rec_sflsqr_lr, err_sflsqr_lr, layout = (1, 2))
end

# ╔═╡ 63879d54-ce32-46a7-b2d1-b6f8ffc63eb7
md"""
## Adaptive sketchings in a smart way

We now consider the use of adaptive sketchings, and try to find a way to
apply them more effectively. We now revert a bit our point of view, and follow
this idea:
 * First, we apply the transpose operator ``v_t = A^T v``.
 * Then, we use the structure sketching ``S v_t``, assuming that the rows of ``S`` can be applied efficiently.

At first sight, this poses the problem of one additional evaluation of ``A^T``, because we need to apply it to the vector obtained just after the application of ``A``. However, working with the relations of LSQR, we can recover it a low cost from the orthogonalization relations that we had, without increasing the number of matvecs. See the code for the details :)
"""

# ╔═╡ 04ce873b-67f5-40fc-bd2a-7df5272e906b
begin
	x_sflsqr_implicit, history_sflsqr_implicit = 
		SketchyLS.sflsmr(A_inpaint, rhs_noise, :countsketch,
			   xtrunc = x -> low_rank_trunc(x, 512, 512, trank),
			   maxiter = maxiter, log = true,
			   xex = x_true);
end;

# ╔═╡ 0a5d39de-928f-470a-822f-0653fe846ec2
begin
	rec_sflsqr_implicit = plot(
		colorview(Gray, reshape(x_sflsqr_implicit, sz_x)), 
		axis = false, title = "SFLSQR-A-IMPL Recovered image")
	plot(1 : history_lsqr.iters, history_lsqr.data[:err], label = "FLSQR")
	plot!(1 : history_lsqr_lr.iters, history_lsqr_lr.data[:err],
				   title = "Error", label = "FLSQR-LR", xlabel = "Iterations")
	plot!(1 : history_sflsqr_lr.iters, history_sflsqr_lr.data[:err],
				   title = "Error", label = "SFLSQR-LR-A", xlabel = "Iterations")
	err_sflsqr_implicit =  plot!(1 : history_sflsqr_implicit.iters, 
		   history_sflsqr_implicit.data[:err],
		   title = "Error", 
		   label = "SFLSQR-A-IMPL", 
		   xlabel = "Iterations", 
		   legend_position = :topright)
	plot(rec_sflsqr_implicit, err_sflsqr_implicit, layout = (1, 2), fmt = :png)
end

# ╔═╡ 8a4bef60-b1ac-4ad6-b0a5-875f2951906b
begin
	plot(1 : history_lsqr.iters, history_lsqr.data[:err], label = "FLSQR")
		plot!(1 : history_lsqr_lr.iters, history_lsqr_lr.data[:err],
					   title = "Error", label = "FLSQR-LR", xlabel = "Iterations")
		plot!(1 : history_sflsqr_lr.iters, history_sflsqr_lr.data[:err],
					   title = "Error", label = "SFLSQR-LR-A", xlabel = "Iterations")
		plot!(1 : history_sflsqr_implicit.iters, 
			   history_sflsqr_implicit.data[:err],
			   title = "Error", 
			   label = "SFLSQR-A-IMPL", 
			   xlabel = "Iterations", 
			   legend_position = :topright, fmt = :png)
end

# ╔═╡ 23ec73b7-9978-4212-9c2c-dbb88a575f79
md"""
## Timings

How much do all these approaches cost? We now take timings of them to have a quick check.
"""

# ╔═╡ 6d6aaff6-442c-4beb-a8f0-2fdd92fcfbb1
begin
	# Standard LSQR
	time_lsqr = @benchmark SketchyLS.flsqr(A_inpaint, rhs_noise, maxiter = maxiter) evals=1 samples=1;

	# LSQR With low-rank truncation
	time_flsqr_lr = @benchmark SketchyLS.flsqr(A_inpaint, rhs_noise, 
				 xtrunc = x -> low_rank_trunc(x, 512, 512, trank),
				 maxiter = maxiter) evals=1 samples=1;

	# SFLSQR
	time_sflsqr_lr = @benchmark begin
		local S_ag = randn(2 * maxiter + 1, prod(sz_x))
		S_ag_op = x -> S_ag * (A_inpaint' * x)
		SketchyLS.sflsqr(A_inpaint, rhs_noise, 
				  xtrunc = x -> low_rank_trunc(x, 512, 512, trank), S_ag_op, 
				  maxiter = maxiter);
	end evals=1 samples=1

	# SFLSQR-A IMPLICIT
	time_sflsqr_lr_impl = @benchmark begin	
		local x_sflsqr_kron_impl, history_sflsqr_kron_impl = 
			SketchyLS.sflsmr(A_inpaint, rhs_noise, :countsketch,
					xtrunc = x -> low_rank_trunc_rmz(x, 512, 512, trank),
					maxiter = maxiter);
	end evals=1 samples=1;
end;

# ╔═╡ dcdd3095-11c9-4b3c-a9e6-df305c1665dc
md"""
We now compare the timings; we expect lsqr to be the fastest, as is does not have any low-rank truncation; however, we know that is far less reliable. On the other hand, there is hope that the sketched method does a little bit better, even though the operation count is similar (slightly higher) than standard LSQR. 
"""

# ╔═╡ 0e9629bd-f2d6-4337-b9d5-1ea09ef26f4b
begin
	local times = [ 
		median(x.times) / 1e9 for x in (time_lsqr, time_flsqr_lr, time_sflsqr_lr)
	]
	bar([ "FLSQR", "FLSQR-LR", "SFLSQR-LR" ], 
		times, label = "Time (s)", ylabel = "seconds", fmt = :png)
end

# ╔═╡ a8c45b35-b9ca-40b3-a77d-522b93fab9e8
md"""
We now repeat the test by adding the implementation with "implicit" reconstruction of the sketching, avoiding the extra matvec with ``A^T``. This yields the fastest method among all. Note that this has been endowed with randomized low-rank approximation and countsketch.
"""

# ╔═╡ 4064d0f9-1362-42cc-8426-1e17f69c495a
begin
	local times = [ 
		median(x.times) / 1e9 for x in (time_lsqr, time_flsqr_lr, time_sflsqr_lr, time_sflsqr_lr_impl)
	]
	bar([ "FLSQR", "FLSQR-LR", "SFLSQR-LR", "SFLSQR-LR-IMPL" ], 
		times, label = "Time (s)", ylabel = "seconds", fmt = :png)
end

# ╔═╡ Cell order:
# ╠═745ab106-6eb4-11f0-2211-2f2723b8e088
# ╠═eb498f37-a7db-4f49-a42c-86ee435004f5
# ╟─3ae6ce8a-2492-4099-bd7b-492309b36725
# ╠═c156d075-eaa1-425a-8ee8-1e0491434d92
# ╟─42a93a68-e6ab-4e83-acdd-78a55ddf7d07
# ╠═b070facd-08fb-4d03-a887-729548a02f82
# ╠═736a4ff1-3ea9-482a-bad4-b36a2c0b929d
# ╟─76dc8065-9a4c-4e8e-8aa9-b5024c2ab213
# ╠═322e708a-912e-4a2f-97c4-bbbafd6bf007
# ╟─275fb2f3-7b8f-4f3e-968e-891d11c6efd1
# ╠═2d85df76-3279-4746-91fa-253e917561dd
# ╟─fd78af65-ea55-44a7-8b16-346c413f9228
# ╠═bfcf1282-a2fb-4a49-adb1-3e3f33c0b8fe
# ╠═a1d79e51-9cb6-4ad3-9aea-2a737a1a3f28
# ╠═6c4f5e20-a542-452d-ba86-e03810019f8d
# ╠═8ba15a4d-1e10-4e62-8eef-d225363a4e15
# ╟─5905d121-c571-436a-95a6-91d6c3698725
# ╠═fb05eb06-397d-4998-a126-2623ce9082a6
# ╟─a9ac5301-1c93-4ad4-9b3d-4b33e7aad45c
# ╠═9fc5c9a1-2709-4f8c-b3b7-0834e38f6930
# ╠═776bdbfa-a969-44b1-bf68-6b2f4173b503
# ╟─03c168fe-1d93-4cf7-8e49-3df1b8560156
# ╠═c74b254b-0a4a-4234-9277-9687bbe6f56c
# ╠═6796809c-5326-45af-9da9-1c42214d8322
# ╟─7fb2e5ac-05fa-4fa9-8957-5e0a66eeb23b
# ╠═b1885728-b067-498e-bdef-9427b4123e22
# ╠═f3566cdc-273c-429c-a91d-5f071b9f890f
# ╟─bfc67d83-ca42-449c-aa82-9aa50b4f7d64
# ╠═65fbdac2-ed6a-4b36-9559-66265351e5e6
# ╠═2130b559-7fd4-4e4a-a0d9-173f00abada1
# ╟─63879d54-ce32-46a7-b2d1-b6f8ffc63eb7
# ╠═04ce873b-67f5-40fc-bd2a-7df5272e906b
# ╠═0a5d39de-928f-470a-822f-0653fe846ec2
# ╠═8a4bef60-b1ac-4ad6-b0a5-875f2951906b
# ╟─23ec73b7-9978-4212-9c2c-dbb88a575f79
# ╠═6d6aaff6-442c-4beb-a8f0-2fdd92fcfbb1
# ╟─dcdd3095-11c9-4b3c-a9e6-df305c1665dc
# ╠═0e9629bd-f2d6-4337-b9d5-1ea09ef26f4b
# ╟─a8c45b35-b9ca-40b3-a77d-522b93fab9e8
# ╠═4064d0f9-1362-42cc-8426-1e17f69c495a
