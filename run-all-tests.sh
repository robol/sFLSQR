#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
shopt -s nullglob
notebooks=(Paper-[0-9][0-9]-*.ipynb)
if (( ${#notebooks[@]} == 0 )); then
  printf 'No Paper-NN-*.ipynb notebooks found.\n' >&2
  exit 1
fi

for notebook in "${notebooks[@]}"; do
  printf 'Running: %s\n' "$notebook"
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 "$notebook"
done
