# Sketched Flexible LSQR

This repository contains the numerical tests for the paper "???", that describes 
sketching for large scale least squares problems arising in inverse imaging.

## Browse the experiments on the web

A public version of the experiments is available at [https://web.dm.unipi.it/~a019485/julia/sflsqr/](https://web.dm.unipi.it/~a019485/julia/sflsqr/). The notebooks can be downloaded and run locally for interactivity. 

## How to run

 * Install Julia.
 * Install a virtual environment with ASTRA-Toolbox and Jupyter (the former is only needed for the 
   GPU tests):
```bash
python3 -mvenv .venv
. .venv/bin/activate
pip3 install jupyterlab astra-toolbox
```
 * Install the Julia Jupyter kernel running ```julia -e 'import Pkg; Pkg.add("IJulia");'```
 * Open jupyter by running ```jupyter notebook``` in the folder with the experiments.
