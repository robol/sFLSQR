#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
shopt -s nullglob
notebooks=(Paper-[0-9][0-9]-*.ipynb)
if (( ${#notebooks[@]} == 0 )); then
  printf 'No Paper-NN-*.ipynb notebooks found.\n' >&2
  exit 1
fi

# The Jupyter kernel loads before any notebook setup cell can install packages.
# Install the pinned root dependencies first, including shared IJulia dependencies.
printf 'Instantiating the Julia project before starting notebook kernels.\n'
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)'

# Finish kernel-package compilation outside Jupyter's startup handshake. If it
# fails, report the Julia error directly instead of only "Kernel died".
printf 'Loading IJulia before starting notebook kernels.\n'
JULIA_NUM_PRECOMPILE_TASKS="${JULIA_NUM_PRECOMPILE_TASKS:-1}" \
  julia --startup-file=no --project=. -e 'using IJulia; println("IJulia loaded successfully.")'

for notebook in "${notebooks[@]}"; do
  printf 'Running: %s\n' "$notebook"
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.startup_timeout=600 \
    --ExecutePreprocessor.timeout=-1 "$notebook"
done
