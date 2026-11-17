#!/usr/bin/env bash
# run_all.sh — пуска всички измервания последователно и записва CSV файлове в ../results
# Препоръки: затворете други програми; при лаптоп — включете захранването;
# по желание фиксирайте честотата: sudo cpupower frequency-set -g performance
set -euo pipefail
cd "$(dirname "$0")"
make -s
R=../results; mkdir -p "$R"
export OMP_PROC_BIND=close OMP_PLACES=cores
lscpu > "$R/lscpu.txt"; lscpu -e > "$R/lscpu_e.txt" 2>/dev/null || true; free -g > "$R/mem.txt"; gcc --version | head -1 > "$R/compiler.txt"; uname -a > "$R/uname.txt"
echo "[1/7] peak";          ./peak           | tee "$R/peak.csv"
echo "[2/7] stream";        ./stream         | tee "$R/stream.csv"
echo "[3/7] cache_bw";      ./cache_bw       | tee "$R/cache_bw.csv"
echo "[4/7] roofline";      ./roofline_sweep | tee "$R/roofline_sweep.csv"
echo "[5/7] kernels";       ./kernels        | tee "$R/kernels.csv"
P=$(nproc)   # всички логически процесори
echo "[6/7] amdahl";        ./amdahl "$P"    | tee "$R/amdahl.csv"
echo "[7/7] gustafson";     ./gustafson "$P" | tee "$R/gustafson.csv"
echo "[+] OpenBLAS DGEMM"; python3 blas_bench.py | tee "$R/blas.csv" || echo "  (пропуснато: няма numpy)"
echo "[+] анализ и графики"; python3 analysis.py "$R" ../figs || echo "  (пропуснато: няма matplotlib)"
echo "Готово. Резултатите са в $R, фигурите — в ../figs"
