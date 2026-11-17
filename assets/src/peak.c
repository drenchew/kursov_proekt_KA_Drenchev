/*
 * peak.c — измерване на пиковата изчислителна производителност (GFLOP/s)
 * и на „таваните“ (ceilings) за Roofline модела:
 *   1) скаларен код без FMA          (1 FLOP / инструкция)
 *   2) скаларен код с FMA            (2 FLOP / инструкция)
 *   3) AVX2  (256 bit) с FMA         (4 lane x 2 = 8 FLOP / инструкция)
 *   4) AVX-512 (512 bit) само ADD    (8 FLOP / инструкция)
 *   5) AVX-512 (512 bit) с FMA       (8 lane x 2 = 16 FLOP / инструкция)
 * Вариантите 4) и 5) се компилират само ако процесорът поддържа AVX-512.
 *
 * Използват се 12 независими акумулатора, за да се скрие латентността
 * на FMA (4 такта) при 2 порта за FMA: нужни са >= 4 x 2 = 8 независими вериги.
 *
 * Компилация: gcc -O3 -march=native -fopenmp -fno-tree-vectorize peak.c -o peak -lm
 * (-fno-tree-vectorize гарантира, че „скаларните“ варианти остават скаларни;
 *  векторните са написани с intrinsics и не зависят от автовекторизацията)
 */
#include "common.h"
#include <immintrin.h>

#define NACC 12

/* --- 1) скаларен, отделни MUL + ADD (без FMA) --- */
__attribute__((noinline))
static double k_scalar_noFMA(long iters) {
    double a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = 1.0 + k * 1e-3;
    const double b = 0.999999, c = 1e-7;
    for (long i = 0; i < iters; i++) {
#pragma GCC unroll 12
        for (int k = 0; k < NACC; k++) {
            a[k] = a[k] * b;            /* 1 FLOP */
            __asm__ volatile("" : "+x"(a[k]));   /* забранява сливане в FMA */
            a[k] = a[k] + c;            /* 1 FLOP */
        }
    }
    double s = 0; for (int k = 0; k < NACC; k++) s += a[k];
    return s;
}

/* --- 2) скаларен с FMA --- */
__attribute__((noinline))
static double k_scalar_FMA(long iters) {
    double a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = 1.0 + k * 1e-3;
    const double b = 0.999999, c = 1e-7;
    for (long i = 0; i < iters; i++) {
#pragma GCC unroll 12
        for (int k = 0; k < NACC; k++) a[k] = fma(a[k], b, c);  /* 2 FLOP */
    }
    double s = 0; for (int k = 0; k < NACC; k++) s += a[k];
    return s;
}

/* --- 3) AVX2 + FMA --- */
__attribute__((noinline))
static double k_avx2_FMA(long iters) {
    __m256d a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = _mm256_set1_pd(1.0 + k * 1e-3);
    const __m256d b = _mm256_set1_pd(0.999999), c = _mm256_set1_pd(1e-7);
    for (long i = 0; i < iters; i++) {
#pragma GCC unroll 12
        for (int k = 0; k < NACC; k++) a[k] = _mm256_fmadd_pd(a[k], b, c);
    }
    __m256d s = a[0]; for (int k = 1; k < NACC; k++) s = _mm256_add_pd(s, a[k]);
    double o[4]; _mm256_storeu_pd(o, s);
    return o[0] + o[1] + o[2] + o[3];
}

#ifdef __AVX512F__
/* --- 4) AVX-512, само събиране --- */
__attribute__((noinline))
static double k_avx512_ADD(long iters) {
    __m512d a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = _mm512_set1_pd(1.0 + k * 1e-3);
    const __m512d c = _mm512_set1_pd(1e-9);
    for (long i = 0; i < iters; i++) {
#pragma GCC unroll 12
        for (int k = 0; k < NACC; k++) a[k] = _mm512_add_pd(a[k], c);
    }
    __m512d s = a[0]; for (int k = 1; k < NACC; k++) s = _mm512_add_pd(s, a[k]);
    return _mm512_reduce_add_pd(s);
}

/* --- 5) AVX-512 + FMA --- */
__attribute__((noinline))
static double k_avx512_FMA(long iters) {
    __m512d a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = _mm512_set1_pd(1.0 + k * 1e-3);
    const __m512d b = _mm512_set1_pd(0.999999), c = _mm512_set1_pd(1e-7);
    for (long i = 0; i < iters; i++) {
#pragma GCC unroll 12
        for (int k = 0; k < NACC; k++) a[k] = _mm512_fmadd_pd(a[k], b, c);
    }
    __m512d s = a[0]; for (int k = 1; k < NACC; k++) s = _mm512_add_pd(s, a[k]);
    return _mm512_reduce_add_pd(s);
}
#endif /* __AVX512F__ */

typedef double (*kern_t)(long);

typedef struct { const char *name; kern_t f; double flops_per_iter; } variant_t;

int main(int argc, char **argv) {
    const long iters = (argc > 1) ? atol(argv[1]) : 200000000L;
    const int reps = 7;
    variant_t v[] = {
        { "scalar_noFMA", k_scalar_noFMA, NACC * 2.0 },
        { "scalar_FMA",   k_scalar_FMA,   NACC * 2.0 },
        { "AVX2_FMA",     k_avx2_FMA,     NACC * 4.0 * 2.0 },
#ifdef __AVX512F__
        { "AVX512_ADD",   k_avx512_ADD,   NACC * 8.0 },
        { "AVX512_FMA",   k_avx512_FMA,   NACC * 8.0 * 2.0 },
#endif
    };
    const int nv = sizeof(v) / sizeof(v[0]);
    const int maxp = omp_get_num_procs();

    printf("variant,threads,gflops_best,gflops_median\n");
    for (int iv = 0; iv < nv; iv++) {
        for (int p = 1; p <= maxp; p = next_p(p, maxp)) {
            double t[16];
            for (int r = 0; r < reps; r++) {
                double t0 = now();
#pragma omp parallel num_threads(p)
                {
                    double s = v[iv].f(iters);
#pragma omp atomic
                    g_sink += s;
                }
                t[r] = now() - t0;
            }
            stats_t st = stats(t, reps);
            double fl = v[iv].flops_per_iter * (double)iters * p;
            printf("%s,%d,%.2f,%.2f\n", v[iv].name, p, fl / st.min * 1e-9, fl / st.med * 1e-9);
            fflush(stdout);
        }
    }
    return 0;
}
