#!/bin/bash

export JULIA_NUM_THREADS=8

html=$(echo "$1" | sed "s/\.ipynb/.html/g")

echo "Converting $1 to ${html}"
jupyter nbconvert --to html --execute $1 --output "${html}"
