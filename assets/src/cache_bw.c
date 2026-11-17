/*
 * cache_bw.c — честотна лента в зависимост от размера на работното множество.
 * Прилага се ядрото Triad a[i] = b[i] + s*c[i] върху масиви с нарастващ размер
 * (от няколко KB до няколко GB). Когато трите масива се побират в L1, L2 или L3,
 * се измерва честотната лента на съответното ниво → данни за ЙЕРАРХИЧЕН Roofline.
 *
 * Компилация: gcc -O3 -march=native -fopenmp cache_bw.c -o cache_bw -lm
 * Изход: threads,working_set_KiB,GBs_best
 */
#include "common.h"

int main(void) {
    const long NMAX = 64L * 1024 * 1024;          /* 64 Mi елемента = 512 MiB на масив */
    double *a = xmalloc_aligned(NMAX * sizeof(double));
    double *b = xmalloc_aligned(NMAX * sizeof(double));
    double *c = xmalloc_aligned(NMAX * sizeof(double));
    const double s = 1.000001;
    const int maxp = omp_get_num_procs();

    printf("threads,working_set_KiB,GBs_best\n");
    for (int p = 1; p <= maxp; p = (p == maxp) ? maxp + 1 : maxp) {   /* p = 1 и p = maxp */
        omp_set_num_threads(p);
        for (double nd = 512; nd <= NMAX; nd *= 1.41421356) {
            long n = ((long)nd / 64) * 64;          /* кратно на 64 → чисти граници */
#pragma omp parallel for schedule(static)
            for (long i = 0; i < n; i++) { a[i] = 0.0; b[i] = 1.0; c[i] = 2.0; }
            /* брой повторения така, че общо да се обработят ~256 Mi елемента */
            long inner = (256L * 1024 * 1024) / n; if (inner < 2) inner = 2;
            double best = 1e30;
            for (int r = 0; r < 5; r++) {
                double t0 = now();
#pragma omp parallel
                {
                    for (long k = 0; k < inner; k++) {
#pragma omp for simd schedule(static) nowait
                        for (long i = 0; i < n; i++) a[i] = b[i] + s * c[i];
#pragma omp barrier
                    }
                }
                double t = now() - t0;
                if (t < best) best = t;
            }
            double bytes = 24.0 * (double)n * (double)inner;
            printf("%d,%.1f,%.2f\n", p, 3.0 * n * 8.0 / 1024.0, bytes / best * 1e-9);
            fflush(stdout);
        }
    }
    g_sink = a[7];
    free(a); free(b); free(c);
    return 0;
}
