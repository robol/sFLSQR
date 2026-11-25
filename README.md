# Sketched Flexible LSQR

This repository contains the numerical experiments for sketched flexible LSQR and LSMR
for least-squares problems arising in inverse imaging.

## Revised manuscript

The experiments for the revised manuscript are in [`revision/`](revision/README.md).
That directory contains four Julia notebooks, a pinned Julia 1.11.7 environment,
a command-line runner, the supplied reference tables, and a numerical comparison script.
See [`revision/README.md`](revision/README.md) for the active pgfplots file mapping,
reproduction commands, measured-runtime caveat, and manuscript/setup discrepancies.
Validation is partial, with unresolved differences in the artificial experiments; see
[`revision/VALIDATION.md`](revision/VALIDATION.md).

The original notebooks and solver files below remain unchanged. In particular,
`Paper-03-AstraToolbox.ipynb` and `Paper-04-AstraToolbox-3D.ipynb` still generate the
unchanged `astra_2D_*.dat` and `astra_3D_*.dat` tables.

## Original experiments

Browse the `Paper-*.ipynb` files directly on GitHub, or run them locally:

1. Install Julia.
2. Install a Python virtual environment with Jupyter and ASTRA Toolbox (the latter is
   needed only for the GPU tests):

   ```sh
   python3 -mvenv .venv
   . .venv/bin/activate
   pip3 install jupyterlab astra-toolbox
   ```

3. Install the Julia kernel:

   ```sh
   julia -e 'import Pkg; Pkg.add("IJulia")'
   ```

4. Start `jupyter notebook` at the repository root for the original notebooks;
   use the `revision/` directory for the revised notebooks.
