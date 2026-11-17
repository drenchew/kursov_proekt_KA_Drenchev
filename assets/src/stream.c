/*
 * stream.c — измерване на устойчивата честотна лента на паметта (DRAM)
 * по методиката на STREAM (J. McCalpin): Copy, Scale, Add, Triad.
 *
 * Конвенция за броене на байтове (както в оригиналния STREAM):
 *   Copy  c[i] = a[i]            16 B/елемент
 *   Scale b[i] = s*c[i]          16 B/елемент
 *   Add   c[i] = a[i] + b[i]     24 B/елемент
 *   Triad a[i] = b[i] + s*c[i]   24 B/елемент
 * Трафикът от „write-allocate“ (четене на кеш реда преди запис) НЕ се брои,
 * т.е. реалният трафик е до 1.33–1.5 пъти по-голям от отчетения.
 *
 * Компилация: gcc -O3 -march=native -fopenmp stream.c -o stream -lm
 * Употреба:   ./stream [N]   (N по подразбиране 80 000 000 → 3 x 640 MB)
 */
#include "common.h"

int main(int argc, char **argv) {
    const long N = (argc > 1) ? atol(argv[1]) : 80000000L;
    const int reps = 10;
    double *a = xmalloc_aligned(N * sizeof(double));
    double *b = xmalloc_aligned(N * sizeof(double));
    double *c = xmalloc_aligned(N * sizeof(double));
    const double s = 3.0;
    const int maxp = omp_get_num_procs();

    printf("kernel,threads,GBs_best,GBs_median\n");
    for (int p = 1; p <= maxp; p = next_p(p, maxp)) {
        omp_set_num_threads(p);
        /* „first touch“: страниците се разполагат при нишката, която ще ги ползва */
#pragma omp parallel for schedule(static)
        for (long i = 0; i < N; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }

        double t[4][16];
        for (int r = 0; r < reps; r++) {
            double t0 = now();
#pragma omp parallel for simd schedule(static)
            for (long i = 0; i < N; i++) c[i] = a[i];
            t[0][r] = now() - t0;

            t0 = now();
#pragma omp parallel for simd schedule(static)
            for (long i = 0; i < N; i++) b[i] = s * c[i];
            t[1][r] = now() - t0;

            t0 = now();
#pragma omp parallel for simd schedule(static)
            for (long i = 0; i < N; i++) c[i] = a[i] + b[i];
            t[2][r] = now() - t0;

            t0 = now();
#pragma omp parallel for simd schedule(static)
            for (long i = 0; i < N; i++) a[i] = b[i] + s * c[i];
            t[3][r] = now() - t0;
        }
        const char *names[4] = { "Copy", "Scale", "Add", "Triad" };
        const double bytes[4] = { 16.0, 16.0, 24.0, 24.0 };
        for (int k = 0; k < 4; k++) {
            /* първото повторение се изхвърля (загряване) */
            stats_t st = stats(&t[k][1], reps - 1);
            double B = bytes[k] * (double)N;
            printf("%s,%d,%.2f,%.2f\n", names[k], p, B / st.min * 1e-9, B / st.med * 1e-9);
        }
        fflush(stdout);
    }
    g_sink = a[N / 2] + b[N / 3] + c[N / 4];
    free(a); free(b); free(c);
    return 0;
}
