# Sketched Flexible LSQR

Numerical experiments for sketched flexible LSQR and LSMR applied to least-squares
problems arising in inverse imaging.

## Revised manuscript experiments

All notebooks, the pinned Julia environment, and the current code are in the repository
root. The reference tables and validation notes remain in [`revision/`](revision/README.md).

| Notebook | Experiment |
| --- | --- |
| [Paper-01-NoiseLevel.ipynb](Paper-01-NoiseLevel.ipynb) | Original notebook 01 updated with the revised 01b noise experiment |
| [Paper-06-ResidualBounds.ipynb](Paper-06-ResidualBounds.ipynb) | Residual bounds versus iteration and singular-value decay |
| [Paper-07-Deblurring-TV.ipynb](Paper-07-Deblurring-TV.ipynb) | TV preconditioning and basis conditioning |
| [Paper-08-LowRankInpainting-TwoBumps.ipynb](Paper-08-LowRankInpainting-TwoBumps.ipynb) | Rank-2 deblurring and inpainting |

The new implementations in `libs/` replace the old solver code. Problem helpers are in
`test-cases/`. The original ASTRA notebook files remain unchanged and use these shared
root libraries. No `_OLD.jl` implementations are retained.

Use Julia **1.11.7**. From the repository root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python3 run_notebooks.py
python3 check_data.py --report comparison.json
```

To execute **all** `Paper-NN-*.ipynb` notebooks, including the original CT experiments,
and save their outputs in place, run:

```sh
./run-all-tests.sh
```

This requires Jupyter/nbconvert and the dependencies of every notebook, including CUDA
and ASTRA for the CT experiments. Before starting Jupyter kernels, the script installs
the pinned root dependencies with `Pkg.instantiate()`: kernel initialization runs
before any notebook setup cell. It runs from the repository root even when
invoked elsewhere, allows experiments to complete without a cell timeout, and stops
on the first execution error. `run_notebooks.py` runs only the four revised experiments.

Generated tables go to `data/` and figures to `images/`. The checker compares outputs
with the supplied tables in `revision/reference/`. See [`revision/README.md`](revision/README.md)
for the complete file mapping, source settings and manuscript discrepancies.

**Validation is partial:** four tables passed, five artificial-problem tables have
unresolved differences, and the low-rank run was stopped before completion. Details
are in [`revision/VALIDATION.md`](revision/VALIDATION.md).

## Interactive notebooks and CT requirements

Install the Julia Jupyter kernel:

```sh
julia -e 'import Pkg; Pkg.add("IJulia")'
```

If kernel startup reports a missing Julia dependency such as `JLLWrappers`, instantiate
the project **before** launching Jupyter:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'
```

If IJulia still fails, check its base Julia 1.11 environment separately:

```sh
julia --startup-file=no --project=@v1.11 -e 'using Pkg; Pkg.instantiate(); using IJulia'
```

IJulia is installed in the base environment, while the experiments use the root project.
Use Julia 1.11.7 for both commands and inspect the first error in the output, before the
final `Failed to precompile IJulia` summary.

Start Jupyter at the repository root and open a notebook with a fresh Julia kernel.
The unchanged `Paper-03-AstraToolbox.ipynb` and `Paper-04-AstraToolbox-3D.ipynb` require
ASTRA Toolbox with CUDA, along with their existing Julia/Python bridge dependencies.
For the Python environment:

```sh
python3 -mvenv .venv
. .venv/bin/activate
pip3 install jupyterlab astra-toolbox
jupyter notebook
```
