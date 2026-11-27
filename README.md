# Sketched Flexible LSQR

Numerical experiments for sketched flexible LSQR and LSMR applied to least-squares
problems arising in inverse imaging. These experiments are from the revised manuscript.

## Reproducing all experiments
The experiments rely on Julia 1.11.7. To execute **all** `Paper-NN-*.ipynb` notebooks, 
and save their outputs in place, run:
```sh
./run-all-tests.sh
```

This requires Jupyter/nbconvert and the dependencies of every notebook, including CUDA
and ASTRA for the CT experiments. Before starting Jupyter kernels, the script installs
the pinned root dependencies with `Pkg.instantiate()` and loads IJulia directly:
kernel initialization runs before any notebook setup cell. The IJulia check defaults
to one precompilation task, runs outside Jupyter's startup handshake, and exposes Julia
errors before nbconvert starts. The kernel startup allowance is 600 seconds, separate
from the unlimited cell runtime. The script runs from the repository root even when
invoked elsewhere, allows experiments to complete without a cell timeout, and stops
on the first execution error. 

Generated tables go to `data/` and figures to `images/`. 

## Interactive notebooks and CT requirements

Install the Julia Jupyter kernel:

```sh
julia -e 'import Pkg; Pkg.add("IJulia")'
```

Start Jupyter at the repository root and open a notebook with a fresh Julia kernel.
The notebooks `Paper-03-AstraToolbox.ipynb` and `Paper-04-AstraToolbox-3D.ipynb` require
ASTRA Toolbox with CUDA, along with their existing Julia/Python bridge dependencies.
For the Python environment:

```sh
python3 -mvenv .venv
. .venv/bin/activate
pip3 install jupyterlab astra-toolbox
jupyter notebook
```

## ASTRA and recent SciPy versions

Older ASTRA `OpTomo` implementations do not initialize the array-namespace state
required by SciPy 1.18's `LinearOperator` products. A symptom is
`AttributeError: 'OpTomo' object has no attribute '_xp'` during sinogram construction.
The Julia wrapper in `test-cases/astra-toolbox.jl` calls ASTRA's public `FP` and `BP`
methods directly for forward and backprojection in all three constructors. These are
the same routines used by ASTRA's original vector products, with the same Float32
conversion and flattening; projector geometry and CUDA algorithms are unchanged.
Restart the Julia notebook kernel after updating the wrapper and rerun its setup.
