#!/bin/bash

for i in Paper*.ipynb; do
  echo "Running: $i"
  jupyter nbconvert --execute --inplace $i
done
