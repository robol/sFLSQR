ENV["PYCALL_JL_RUNTIME_PYTHON"] = Sys.which("python3")
using PyCall

astra = pyimport("astra")

include("matrix-free.jl")

function AstraCreate2DTestProblem(n, p, k)
	vol_geom = astra.create_vol_geom(n, n)
	proj_geom = astra.create_proj_geom("parallel", 1.0, p, 
		collect(range(0, π, k))
	)
	# We can use "cuda" to have the CUDA implementation?
	proj_id = astra.create_projector("strip", proj_geom, vol_geom)

	# Create a sinogram from a phantom
	phantom_id, P = astra.data2d.shepp_logan(vol_geom)
	astra.data2d.delete(phantom_id)

	# Linear operator
	A_astra_op = astra.OpTomo(proj_id)
	A_astra = MatrixFreeOperator{Float32}(p*k, length(P), x -> (A_astra_op*x).ravel(), x -> (A_astra_op.T * x).ravel())
	sinogram = A_astra * reshape(P, length(P))

	return (A_astra, P, sinogram)
end


function AstraCreate2DGPUTestProblem(n, p, k, noise_level = 0.01)
	vol_geom = astra.create_vol_geom(n, n)
	proj_geom = astra.create_proj_geom("parallel", 1.0, p, 
		collect(range(0, π, k))
	)
	# We can use "cuda" to have the CUDA implementation?
	proj_id = astra.create_projector("cuda", proj_geom, vol_geom)

	# Create a sinogram from a phantom
	phantom_id, P = astra.data2d.shepp_logan(vol_geom)
	astra.data2d.delete(phantom_id)

	# Linear operator
	A_astra_op = astra.OpTomo(proj_id)
	A_astra = MatrixFreeOperator{Float32}(p*k, length(P), x -> (A_astra_op*x).ravel(), x -> (A_astra_op.T * x).ravel())
	sinogram = A_astra * reshape(P, length(P))


	noise = randn(size(sinogram))
	noise /= norm(noise, 2)
	noise *= noise_level;
	sinogram = sinogram + noise

	return (A_astra, P, sinogram)
end


function AstraCreate3DGPUTestProblem(n, p1, p2, k, noise_level = 0.1)
	local vol_geom = astra.create_vol_geom(n, n, n)
	local proj_geom = astra.create_proj_geom("parallel3d", 1.0, 1.0, p1, p2,  
		collect(range(0, π, k))
	)
	local proj_id = astra.create_projector("cuda3d", proj_geom, vol_geom)

	phantom_id, P = astra.data3d.shepp_logan(vol_geom)
	astra.data3d.delete(phantom_id)

	A_astra = astra.OpTomo(proj_id)

	sino = A_astra * reshape(P, length(P))
	sino = sino.ravel()
	sino = reshape(sino, (p1,p2,k))

	A_astra_mfo = MatrixFreeOperator{Float32}(length(sino), length(P), x -> (A_astra*x).ravel(), x -> (A_astra.T * x).ravel())


	noise = randn(size(sino))
	noise /= norm(noise, 2)
	noise *= noise_level;
	sino = sino + noise

	return (A_astra_mfo, P, sino)
end
