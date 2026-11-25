ENV["PYCALL_JL_RUNTIME_PYTHON"] = Sys.which("python3")
using PyCall

astra = pyimport("astra")

include("matrix-free.jl")

# Use the same FP/BP routines as OpTomo's vector products directly. Older
# OpTomo subclasses omit LinearOperator initialization required by SciPy 1.18.
# Keep the result as a Python object until ravel(), then let PyCall convert it.
_astra_forward(op, x) = pycall(op.FP, PyObject, x).ravel()
_astra_backward(op, x) = pycall(op.BP, PyObject, x).ravel()

function AstraCreate2DTestProblem(n, p, k)
	vol_geom = astra.create_vol_geom(n, n)
	proj_geom = astra.create_proj_geom("parallel", n / (p - 1.0), p, 
		collect(range(0, π, k))
	)
	# We can use "cuda" to have the CUDA implementation?
	proj_id = astra.create_projector("strip", proj_geom, vol_geom)

	# Create a sinogram from a phantom
	phantom_id, P = astra.data2d.shepp_logan(vol_geom)
	astra.data2d.delete(phantom_id)

	# Linear operator
	A_astra_op = astra.OpTomo(proj_id)
	A_astra = MatrixFreeOperator{Float32}(p*k, length(P), x -> _astra_forward(A_astra_op, x), x -> _astra_backward(A_astra_op, x))
	sinogram = A_astra * reshape(P, length(P))

	return (A_astra, P, sinogram)
end


function AstraCreate2DGPUTestProblem(n, p, k)
	vol_geom = astra.create_vol_geom(n, n)
	proj_geom = astra.create_proj_geom("parallel", n / (p - 1.0), p, 
		collect(range(0, π, k))
	)
	# We can use "cuda" to have the CUDA implementation?
	proj_id = astra.create_projector("cuda", proj_geom, vol_geom)

	# Create a sinogram from a phantom
	phantom_id, P = astra.data2d.shepp_logan(vol_geom)
	astra.data2d.delete(phantom_id)

	# Linear operator
	A_astra_op = astra.OpTomo(proj_id)
	A_astra = MatrixFreeOperator{Float32}(p*k, length(P), x -> _astra_forward(A_astra_op, x), x -> _astra_backward(A_astra_op, x))
	sinogram = A_astra * reshape(P, length(P))

	return (A_astra, P, sinogram)
end


function AstraCreate3DGPUTestProblem(n, p1, p2, k)
	local vol_geom = astra.create_vol_geom(n, n, n)
    local proj_geom = astra.create_proj_geom("parallel3d", n / (p1 - 1.0), n / (p2 - 1.0), p1, p2,  
		collect(range(0, π, k))
	)
	local proj_id = astra.create_projector("cuda3d", proj_geom, vol_geom)

	phantom_id, P = astra.data3d.shepp_logan(vol_geom)
	astra.data3d.delete(phantom_id)

	A_astra = astra.OpTomo(proj_id)

	sino = _astra_forward(A_astra, reshape(P, length(P)))
	sino = reshape(sino, (p1,p2,k))

	A_astra_mfo = MatrixFreeOperator{Float32}(length(sino), length(P), x -> _astra_forward(A_astra, x), x -> _astra_backward(A_astra, x))

	return (A_astra_mfo, P, sino)
end

