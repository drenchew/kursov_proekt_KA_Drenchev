/*
 * roofline_sweep.c — емпирично построяване на Roofline кривата.
 *
 * Ядро с регулируема аритметична интензивност (AI): за всеки елемент x = a[i]
 * се изчислява полином от степен d по схемата на Хорнер (d операции FMA = 2d FLOP)
 * и резултатът се записва в b[i]. Трафик към паметта: 8 B четене + 8 B запис = 16 B.
 *     AI = 2d / 16 = d / 8   [FLOP/байт]
 * При малко d ядрото е ограничено от паметта (memory-bound), при голямо d —
 * от изчислителната мощ (compute-bound). Точката на прегъване е ridge point.
 *
 * За да не е ограничено от латентността на FMA, всяка итерация обработва блок
 * от 64 елемента (8 ZMM регистъра по 8 double) → 8 независими вериги.
 *
 * Компилация: gcc -O3 -march=native -mprefer-vector-width=512 -fopenmp roofline_sweep.c -o roofline_sweep -lm
 * Изход: threads,degree,AI,GFLOPs_best,GBs_best
 */
#include "common.h"

#define BLK 64

__attribute__((noinline))
static void poly_kernel(const double *restrict a, double *restrict b, long n, int d) {
    const double C = 0.5;
#pragma omp for schedule(static)
    for (long i = 0; i < n; i += BLK) {
        double x[BLK], y[BLK];
#pragma omp simd
        for (int j = 0; j < BLK; j++) { x[j] = a[i + j]; y[j] = x[j]; }
        for (int k = 0; k < d; k++) {
#pragma omp simd
            for (int j = 0; j < BLK; j++) y[j] = y[j] * x[j] + C;   /* 1 FMA = 2 FLOP */
        }
#pragma omp simd
        for (int j = 0; j < BLK; j++) b[i + j] = y[j];
    }
}

int main(void) {
    const long N = 48L * 1024 * 1024;     /* 48 Mi елемента = 384 MiB на масив */
    double *a = xmalloc_aligned(N * sizeof(double));
    double *b = xmalloc_aligned(N * sizeof(double));
    const int maxp = omp_get_num_procs();
    const int degs[] = { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512 };
    const int nd = sizeof(degs) / sizeof(degs[0]);

    printf("threads,degree,AI,GFLOPs_best,GBs_best\n");
    for (int p = 1; p <= maxp; p = (p == maxp) ? maxp + 1 : maxp) {   /* p = 1 и p = maxp */
        omp_set_num_threads(p);
#pragma omp parallel for schedule(static)
        for (long i = 0; i < N; i++) { a[i] = 0.999 + 1e-9 * (double)(i % 1000); b[i] = 0.0; }
        for (int id = 0; id < nd; id++) {
            int d = degs[id];
            double best = 1e30;
            int reps = d < 64 ? 6 : 3;
            for (int r = 0; r < reps; r++) {
                double t0 = now();
#pragma omp parallel
                poly_kernel(a, b, N, d);
                double t = now() - t0;
                if (t < best) best = t;
            }
            double flops = 2.0 * d * (double)N, bytes = 16.0 * (double)N;
            printf("%d,%d,%.4f,%.2f,%.2f\n", p, d, flops / bytes, flops / best * 1e-9, bytes / best * 1e-9);
            fflush(stdout);
        }
    }
    g_sink = b[N / 2];
    free(a); free(b);
    return 0;
}
