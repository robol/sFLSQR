# Sketched Flexible LSQR

Numerical experiments for sketched flexible LSQR and LSMR applied to least-squares
problems arising in inverse imaging. These experiments are from the revised manuscript.

## Reproducing all experiments
The experiments rely on Julia 1.11.7. In your working checkout, first add the notebook
and CT dependencies that are not in the current root environment:

```sh
julia --project=. -e 'using Pkg; Pkg.add(["IJulia", "PyCall", "BenchmarkTools", "ProfileCanvas", "PlutoUI", "Revise"])'
julia --project=. -e 'using IJulia; IJulia.installkernel("sFLSQR", "--project=@.")'
```

This updates `Project.toml` and `Manifest.toml` in that checkout. Select the `sFLSQR`
kernel in the notebooks. To execute **all** `Paper-NN-*.ipynb` notebooks,
and save their outputs in place, run:
```sh
./run-all-tests.sh
```

This requires Jupyter/nbconvert and the dependencies of every notebook, including CUDA
and ASTRA for the CT experiments. Before starting Jupyter kernels, the script installs
the root dependencies with `Pkg.instantiate()` and loads IJulia directly after the setup above:
kernel initialization runs before any notebook setup cell. The IJulia check defaults
to one precompilation task, runs outside Jupyter's startup handshake, and exposes Julia
errors before nbconvert starts. The kernel startup allowance is 600 seconds, separate
from the unlimited cell runtime. The script runs from the repository root even when
invoked elsewhere, allows experiments to complete without a cell timeout, and stops
on the first execution error. 

Generated tables go to `data/` and figures to `images/`. 

`Paper-07-Deblurring-TV.ipynb` regenerates `rev_05_tv_times_{fft,direct}.dat`,
`rev_05_tv_cumtime_{fft,direct}.dat`, `timings.png`, and the conditioning table
`rev_05_cond_P.dat`. The latter retains its P-column names and adds Z/W columns;
its W diagnostics use the first k columns, i.e. W_k. Copy the regenerated table
to the manuscript checkout to rebuild Figure 11. Timing results depend on the machine.

## Precision, debug residuals, and breakdowns

Solver work arrays and generated sketches follow the floating-point type of the input
operator and right-hand side. With Float32 inputs, the flexible bases, projected problems,
and sketches use Float32. Low-rank randomized truncation uses the input vector's type;
`gradient_operators(m, n, Float32)` supplies Float32 TV operators.

LSQR keeps its recurrence estimate in `history.data[:resnorm]`. To explicitly evaluate
the data residual and optionally store iterates for debugging or accuracy plots, use:

```julia
x, history = lsqr_xex(A, b; maxiter = 25, log = true,
                      debug_residual = true, store_solutions = true)
residuals = history.data[:true_resnorm]
x12 = history.data[:sols][:, 12]
```

Both options default to false and require `log = true`. They are rejected when `timings`
is supplied, and the CT benchmark calls leave them disabled. Explicit residuals require
one additional forward product per iteration. The CT accuracy cells opt into these
diagnostics; reconstructions are extracted from the same run as their curves.

The flexible solvers handle a zero right-hand side, a zero initial normal residual,
zero flexibility outputs, and vanishing new basis directions. They finish the valid
projected solve at a happy breakdown and return only completed iterations. The optional
history key `:breakdown` records the reason. `tol = 0` disables tolerance-based stopping,
but cannot force iterations past a breakdown.

## Convergence tests and discrepancy principle

The `tol` keyword in `sflsqr` and `sflsmr` is relative to the norm of the sketched
right-hand side, matching Algorithms 2.1 and 2.2 of the manuscript.

| Solver | Convergence test |
|---|---|
| `sflsqr` | `norm(S * (b - A*x_k)) < tol * norm(S*b)` |
| `sflsmr` | `norm(S * A' * (b - A*x_k)) < tol * norm(S*A'*b)` |

Set `tol = 0` to disable these tests for fixed-iteration experiments. The stored
residual histories remain absolute norms. With `log = true`, `history.data[:sresnorm]`
stores the sketched quantity used by the solver, and `history.data[:resnorm]` stores
the explicitly computed data-space residual `norm(b - A*x_k)` in both solvers.
For unmatched transposes, `A'` denotes the backprojector supplied by the operator.

The data-space discrepancy principle selects the first iteration with
`norm(b - A*x_k) <= η * δe`, where `δe = norm(e)` is the noise norm. For sFLSMR,
use the data-space history for this decision. Its sketched normal-residual
convergence test controls a different quantity. For example, after loading
`test-cases/experiment-helpers.jl`, select a DP iterate from a fixed-iteration run
using

```julia
x, history = sflsmr(A, b, S; maxiter = 50, tol = 0, log = true)
k_dp = dp_stop(history.data[:resnorm], δe; η = 1.01)
x_dp = k_dp === nothing ? nothing : history.data[:sols][:, k_dp]
```

When using normalized residuals, divide `δe` by the same normalization factor.

## Partial orthogonalization cost

At iteration `k`, the two partial orthogonalization loops use
`min(ℓ, k - 1) + min(ℓ + 1, k)` projection dot products and two vector norm
evaluations. At an interior iteration `k > ℓ`, this is **2ℓ + 1 projection dot
products plus two norms**. The count excludes work inside the flexibility
operator, sketching, the projected solve, and convergence diagnostics.

The corresponding manuscript cost statement should list a product with `A`, a
product with the supplied adjoint, **2ℓ + 1 projection dot products plus two vector
norm evaluations**, and the sketching of a vector. The manuscript source is
maintained separately from this repository.

Run the focused convergence and discrepancy-principle regression checks after
instantiating the project with

```sh
julia --project=. test/runtests.jl
```

## Interactive notebooks and CT requirements

Install the Julia Jupyter kernel:

```sh
julia --project=. -e 'using IJulia; IJulia.installkernel("sFLSQR", "--project=@.")'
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
