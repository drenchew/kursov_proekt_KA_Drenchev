#!/usr/bin/env python3
"""blas_bench.py — DGEMM чрез numpy/OpenBLAS (референтна оптимизирана библиотека).
Употреба: python3 blas_bench.py > ../results/blas.csv
Всеки брой нишки се пуска в отделен процес, защото OPENBLAS_NUM_THREADS
се чете при зареждане на библиотеката."""
import os, subprocess, sys
CHILD = r'''
import numpy as np, time
n = 2048
A = np.random.rand(n, n); B = np.random.rand(n, n)
A @ B                      # загряване
best = 1e9
for _ in range(7):
    t0 = time.perf_counter(); C = A @ B; t = time.perf_counter() - t0
    best = min(best, t)
print(f"{2*n**3/best*1e-9:.3f},{best:.5f}")
'''
if __name__ == "__main__":
    print("kernel,threads,AI,GFLOPs_best,seconds_best")
    for p in sorted({1, os.cpu_count() or 1}):
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(p), OMP_NUM_THREADS=str(p))
        out = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True).stdout.strip()
        print(f"OpenBLAS_DGEMM_N2048,{p},{2048/12:.4f},{out}")
