#!/bin/sh
export MKL_THREADING_LAYER=INTEL OMP_NUM_THREADS=1
mkdir -p runs
xargs -P "${1:-1}" -L 1 ./trainer < jobs.txt
