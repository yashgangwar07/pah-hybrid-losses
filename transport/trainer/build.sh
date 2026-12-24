#!/bin/sh
g++ -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp trainer.cpp -I"${MKLROOT:-/usr}/include" -L"${MKLROOT:-/usr}/lib" -lmkl_rt -Wl,-rpath,"${MKLROOT:-/usr}/lib" -o trainer
echo "run with MKL_THREADING_LAYER=INTEL OMP_NUM_THREADS=1 ./trainer key=value ..."
