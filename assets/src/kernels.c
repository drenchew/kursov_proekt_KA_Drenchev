/*
 * kernels.c — реални изчислителни ядра, които се нанасят върху Roofline диаграмата.
 *
 *  Ядро              FLOP/елем.   Байтове (алгоритмични)        AI [FLOP/B]
 *  DAXPY  y=a*x+y        2          24 (x, y четене; y запис)     0.083
 *  DOT    s+=x*y         2          16                            0.125
 *  SpMV   CSR, 5-точков  2/nnz      ~16.8/nnz                     ~0.119
 *  STENCIL 3D, 7-точков  8          16 (идеално преизползване)    0.5
 *  MATMUL naive ijk      2N^3       24 N^2 (задължителен трафик)  N/12
 *  MATMUL ikj            2N^3       24 N^2                        N/12
 *  MATMUL blocked        2N^3       24 N^2                        N/12
 *  MATMUL regblock SIMD  2N^3       24 N^2                        N/12
 *  MATMUL packed SIMD    2N^3       24 N^2                        N/12
 *  (SIMD = AVX-512 при наличност, иначе AVX2)
 *
 * За матричното умножение „алгоритмичната“ AI е горна граница; реалната AI на
 * наивния вариант е много по-ниска поради липса на преизползване в кеша.
 *
 * Компилация: gcc -O3 -march=native -fopenmp kernels.c -o kernels -lm
 * Изход: kernel,threads,AI,GFLOPs_best,seconds_best
 */
#include "common.h"
#include <immintrin.h>

#define REPS 5

/* Векторна ширина: AVX-512 (8 double) ако е налично, иначе AVX2 (4 double).
 * Micro-kernel-ът обновява блок 4 x NR от C, NR = 2 вектора. */
#ifdef __AVX512F__
typedef __m512d vd;
#define VW 8
#define VLOADU _mm512_loadu_pd
#define VLOADA _mm512_load_pd
#define VSTOREU _mm512_storeu_pd
#define VSET1 _mm512_set1_pd
#define VFMA _mm512_fmadd_pd
#define SIMD_NAME "AVX512"
#else
typedef __m256d vd;
#define VW 4
#define VLOADU _mm256_loadu_pd
#define VLOADA _mm256_load_pd
#define VSTOREU _mm256_storeu_pd
#define VSET1 _mm256_set1_pd
#define VFMA _mm256_fmadd_pd
#define SIMD_NAME "AVX2"
#endif
#define NR (2 * VW)

/* ---------- DAXPY ---------- */
static double run_daxpy(long n, int p, double *gfl) {
    double *x = xmalloc_aligned(n * 8), *y = xmalloc_aligned(n * 8);
#pragma omp parallel for num_threads(p) schedule(static)
    for (long i = 0; i < n; i++) { x[i] = 1.0; y[i] = 2.0; }
    double best = 1e30;
    for (int r = 0; r < REPS; r++) {
        double t0 = now();
#pragma omp parallel for simd num_threads(p) schedule(static)
        for (long i = 0; i < n; i++) y[i] = 1.0000001 * x[i] + y[i];
        double t = now() - t0; if (t < best) best = t;
    }
    *gfl = 2.0 * n / best * 1e-9; g_sink = y[n / 2];
    free(x); free(y); return best;
}

/* ---------- DOT ---------- */
static double run_dot(long n, int p, double *gfl) {
    double *x = xmalloc_aligned(n * 8), *y = xmalloc_aligned(n * 8);
#pragma omp parallel for num_threads(p) schedule(static)
    for (long i = 0; i < n; i++) { x[i] = 1.0; y[i] = 0.5; }
    double best = 1e30, s = 0;
    for (int r = 0; r < REPS; r++) {
        s = 0; double t0 = now();
#pragma omp parallel for simd num_threads(p) schedule(static) reduction(+:s)
        for (long i = 0; i < n; i++) s += x[i] * y[i];
        double t = now() - t0; if (t < best) best = t;
    }
    *gfl = 2.0 * n / best * 1e-9; g_sink = s;
    free(x); free(y); return best;
}

/* ---------- SpMV (CSR), матрица на 2D 5-точков Лапласиан m x m ---------- */
static double run_spmv(int m, int p, double *gfl, double *ai) {
    long nrows = (long)m * m, nnzmax = 5 * nrows;
    int *rp = malloc((nrows + 1) * sizeof(int));
    int *ci = malloc(nnzmax * sizeof(int));
    double *v = xmalloc_aligned(nnzmax * 8), *x = xmalloc_aligned(nrows * 8), *y = xmalloc_aligned(nrows * 8);
    long nnz = 0;
    for (long r = 0; r < nrows; r++) {
        int i = r / m, j = r % m; rp[r] = nnz;
        if (i > 0)     { ci[nnz] = r - m; v[nnz++] = -1.0; }
        if (j > 0)     { ci[nnz] = r - 1; v[nnz++] = -1.0; }
                         ci[nnz] = r;     v[nnz++] =  4.0;
        if (j < m - 1) { ci[nnz] = r + 1; v[nnz++] = -1.0; }
        if (i < m - 1) { ci[nnz] = r + m; v[nnz++] = -1.0; }
    }
    rp[nrows] = nnz;
    for (long r = 0; r < nrows; r++) { x[r] = 1.0; y[r] = 0.0; }
    double best = 1e30;
    for (int rr = 0; rr < REPS; rr++) {
        double t0 = now();
#pragma omp parallel for num_threads(p) schedule(static)
        for (long r = 0; r < nrows; r++) {
            double s = 0;
            for (int k = rp[r]; k < rp[r + 1]; k++) s += v[k] * x[ci[k]];
            y[r] = s;
        }
        double t = now() - t0; if (t < best) best = t;
    }
    /* байтове: val(8)+col(4) на nnz; rowptr(4)+y(8)+x(8) на ред (идеално преизп. на x) */
    double bytes = 12.0 * nnz + 20.0 * nrows;
    *gfl = 2.0 * nnz / best * 1e-9; *ai = 2.0 * nnz / bytes; g_sink = y[nrows / 2];
    free(rp); free(ci); free(v); free(x); free(y); return best;
}

/* ---------- 3D 7-точков шаблон (Якоби) ---------- */
static double run_stencil(int n, int p, double *gfl) {
    long N = (long)n * n * n;
    double *in = xmalloc_aligned(N * 8), *out = xmalloc_aligned(N * 8);
#pragma omp parallel for num_threads(p) schedule(static)
    for (long i = 0; i < N; i++) { in[i] = 1.0; out[i] = 0.0; }
    const double c0 = 0.4, c1 = 0.1;
    const long sy = n, sz = (long)n * n;
    double best = 1e30;
    for (int r = 0; r < REPS; r++) {
        double t0 = now();
#pragma omp parallel for num_threads(p) schedule(static) collapse(2)
        for (int k = 1; k < n - 1; k++)
            for (int j = 1; j < n - 1; j++) {
                long base = k * sz + j * sy;
#pragma omp simd
                for (int i = 1; i < n - 1; i++) {
                    long c = base + i;
                    out[c] = c0 * in[c] + c1 * (in[c - 1] + in[c + 1] + in[c - sy] +
                                                in[c + sy] + in[c - sz] + in[c + sz]);
                }
            }
        double t = now() - t0; if (t < best) best = t;
    }
    double pts = (double)(n - 2) * (n - 2) * (n - 2);
    *gfl = 8.0 * pts / best * 1e-9; g_sink = out[N / 2];
    free(in); free(out); return best;
}

/* ---------- Матрично умножение C = A*B ---------- */
static void mm_naive_ijk(const double *A, const double *B, double *C, int n, int p) {
#pragma omp parallel for num_threads(p) schedule(static)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0;
            for (int k = 0; k < n; k++) s += A[(long)i * n + k] * B[(long)k * n + j];
            C[(long)i * n + j] = s;
        }
}
static void mm_ikj(const double *A, const double *B, double *C, int n, int p) {
#pragma omp parallel for num_threads(p) schedule(static)
    for (int i = 0; i < n; i++) {
        double *ci = &C[(long)i * n];
        for (int j = 0; j < n; j++) ci[j] = 0;
        for (int k = 0; k < n; k++) {
            const double aik = A[(long)i * n + k];
            const double *bk = &B[(long)k * n];
#pragma omp simd
            for (int j = 0; j < n; j++) ci[j] += aik * bk[j];
        }
    }
}
#define TB 64
static void mm_blocked(const double *A, const double *B, double *C, int n, int p) {
#pragma omp parallel for num_threads(p) schedule(static)
    for (long i = 0; i < (long)n * n; i++) C[i] = 0;
#pragma omp parallel for num_threads(p) schedule(dynamic) collapse(2)
    for (int ii = 0; ii < n; ii += TB)
        for (int jj = 0; jj < n; jj += TB)
            for (int kk = 0; kk < n; kk += TB)
                for (int i = ii; i < ii + TB; i++) {
                    double *ci = &C[(long)i * n + jj];
                    for (int k = kk; k < kk + TB; k++) {
                        const double aik = A[(long)i * n + k];
                        const double *bk = &B[(long)k * n + jj];
#pragma omp simd
                        for (int j = 0; j < TB; j++) ci[j] += aik * bk[j];
                    }
                }
}

/* Регистрово блокиране (micro-kernel 4 x NR) + блокиране по кеш нива:
 * блок на A (MB x KB = 128 x 256 x 8 B = 256 KiB) стои в L2,
 * панел на B (KB x NR x 8 B) стои в L1,
 * блок 4 x NR на C стои в 8 векторни регистъра през цялата k-верига. */
static void mm_regblock(const double *A, const double *B, double *C, int n, int p) {
    const int KB = 256, MB = 128;
#pragma omp parallel for num_threads(p) schedule(static)
    for (long i = 0; i < (long)n * n; i++) C[i] = 0;
#pragma omp parallel num_threads(p)
    for (int kk = 0; kk < n; kk += KB) {
#pragma omp for schedule(static)
        for (int ii = 0; ii < n; ii += MB)
            for (int jj = 0; jj < n; jj += NR)
                for (int i = ii; i < ii + MB; i += 4) {
                    double *c0 = &C[(long)i * n + jj], *c1 = c0 + n, *c2 = c1 + n, *c3 = c2 + n;
                    vd c00 = VLOADU(c0), c01 = VLOADU(c0 + VW);
                    vd c10 = VLOADU(c1), c11 = VLOADU(c1 + VW);
                    vd c20 = VLOADU(c2), c21 = VLOADU(c2 + VW);
                    vd c30 = VLOADU(c3), c31 = VLOADU(c3 + VW);
                    const double *a0 = &A[(long)i * n], *a1 = a0 + n, *a2 = a1 + n, *a3 = a2 + n;
                    for (int k = kk; k < kk + KB; k++) {
                        const vd b0 = VLOADU(&B[(long)k * n + jj]);
                        const vd b1 = VLOADU(&B[(long)k * n + jj + VW]);
                        vd a;
                        a = VSET1(a0[k]); c00 = VFMA(a, b0, c00); c01 = VFMA(a, b1, c01);
                        a = VSET1(a1[k]); c10 = VFMA(a, b0, c10); c11 = VFMA(a, b1, c11);
                        a = VSET1(a2[k]); c20 = VFMA(a, b0, c20); c21 = VFMA(a, b1, c21);
                        a = VSET1(a3[k]); c30 = VFMA(a, b0, c30); c31 = VFMA(a, b1, c31);
                    }
                    VSTOREU(c0, c00); VSTOREU(c0 + VW, c01);
                    VSTOREU(c1, c10); VSTOREU(c1 + VW, c11);
                    VSTOREU(c2, c20); VSTOREU(c2 + VW, c21);
                    VSTOREU(c3, c30); VSTOREU(c3 + VW, c31);
                }
    }
}

/* Като mm_regblock, но с ПАКЕТИРАНЕ на панелите (както в BLAS библиотеките):
 * панелът на B (KB x n) се копира в непрекъснат буфер с подредба [jj/NR][k][NR],
 * а блокът на A (MB x KB) — в буфер [i/4][k][4]. Така micro-kernel-ът чете
 * последователни адреси и се избягват конфликтните пропуски в L1, причинени от
 * стъпка n*8 = 16 KiB между редовете (кратна на 4 KiB → едно и също множество в кеша). */
static void mm_packed(const double *A, const double *B, double *C, int n, int p) {
    const int KB = 256, MB = 128;
    double *Bp = xmalloc_aligned((size_t)KB * n * sizeof(double));
#pragma omp parallel for num_threads(p) schedule(static)
    for (long i = 0; i < (long)n * n; i++) C[i] = 0;
#pragma omp parallel num_threads(p)
    {
        double *Ap = xmalloc_aligned((size_t)MB * KB * sizeof(double));
        for (int kk = 0; kk < n; kk += KB) {
            /* пакетиране на B[kk:kk+KB, :] — споделено, паралелно по jj */
#pragma omp for schedule(static)
            for (int jj = 0; jj < n; jj += NR)
                for (int k = 0; k < KB; k++)
                    memcpy(&Bp[((size_t)(jj / NR) * KB + k) * NR], &B[(size_t)(kk + k) * n + jj], NR * sizeof(double));
            /* неявна бариера след omp for → Bp е готов */
#pragma omp for schedule(static)
            for (int ii = 0; ii < n; ii += MB) {
                for (int i4 = 0; i4 < MB; i4 += 4)          /* пакетиране на A-блока */
                    for (int k = 0; k < KB; k++)
                        for (int r = 0; r < 4; r++)
                            Ap[((size_t)(i4 / 4) * KB + k) * 4 + r] = A[(size_t)(ii + i4 + r) * n + kk + k];
                for (int jj = 0; jj < n; jj += NR) {
                    const double *bp = &Bp[(size_t)(jj / NR) * KB * NR];
                    for (int i4 = 0; i4 < MB; i4 += 4) {
                        const double *ap = &Ap[(size_t)(i4 / 4) * KB * 4];
                        double *c0 = &C[(size_t)(ii + i4) * n + jj], *c1 = c0 + n, *c2 = c1 + n, *c3 = c2 + n;
                        vd c00 = VLOADU(c0), c01 = VLOADU(c0 + VW);
                        vd c10 = VLOADU(c1), c11 = VLOADU(c1 + VW);
                        vd c20 = VLOADU(c2), c21 = VLOADU(c2 + VW);
                        vd c30 = VLOADU(c3), c31 = VLOADU(c3 + VW);
                        for (int k = 0; k < KB; k++) {
                            const vd b0 = VLOADA(&bp[k * NR]);
                            const vd b1 = VLOADA(&bp[k * NR + VW]);
                            vd a;
                            a = VSET1(ap[k * 4 + 0]); c00 = VFMA(a, b0, c00); c01 = VFMA(a, b1, c01);
                            a = VSET1(ap[k * 4 + 1]); c10 = VFMA(a, b0, c10); c11 = VFMA(a, b1, c11);
                            a = VSET1(ap[k * 4 + 2]); c20 = VFMA(a, b0, c20); c21 = VFMA(a, b1, c21);
                            a = VSET1(ap[k * 4 + 3]); c30 = VFMA(a, b0, c30); c31 = VFMA(a, b1, c31);
                        }
                        VSTOREU(c0, c00); VSTOREU(c0 + VW, c01);
                        VSTOREU(c1, c10); VSTOREU(c1 + VW, c11);
                        VSTOREU(c2, c20); VSTOREU(c2 + VW, c21);
                        VSTOREU(c3, c30); VSTOREU(c3 + VW, c31);
                    }
                }
            }
            /* неявна бариера → никоя нишка не презаписва Bp, докато друга го чете */
        }
        free(Ap);
    }
    free(Bp);
}
typedef void (*mm_t)(const double *, const double *, double *, int, int);
static double run_mm(mm_t f, int n, int p, double *gfl) {
    long N2 = (long)n * n;
    double *A = xmalloc_aligned(N2 * 8), *B = xmalloc_aligned(N2 * 8), *C = xmalloc_aligned(N2 * 8);
    for (long i = 0; i < N2; i++) { A[i] = 1.0 / (1 + i % 7); B[i] = 1.0 / (1 + i % 5); }
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        double t0 = now(); f(A, B, C, n, p); double t = now() - t0; if (t < best) best = t;
    }
    *gfl = 2.0 * n * (double)n * n / best * 1e-9; g_sink = C[N2 / 2];
    free(A); free(B); free(C); return best;
}

int main(void) {
    const int maxp = omp_get_num_procs();
    printf("kernel,threads,AI,GFLOPs_best,seconds_best\n");
    for (int p = 1; p <= maxp; p = next_p(p, maxp)) {
        double g, t, ai;
        t = run_daxpy(64L << 20, p, &g);  printf("DAXPY,%d,%.4f,%.3f,%.5f\n", p, 2.0 / 24, g, t);
        t = run_dot(64L << 20, p, &g);    printf("DOT,%d,%.4f,%.3f,%.5f\n", p, 2.0 / 16, g, t);
        t = run_spmv(3000, p, &g, &ai);   printf("SpMV_CSR,%d,%.4f,%.3f,%.5f\n", p, ai, g, t);
        t = run_stencil(384, p, &g);      printf("Stencil3D_7pt,%d,%.4f,%.3f,%.5f\n", p, 8.0 / 16, g, t);
        t = run_mm(mm_naive_ijk, 1024, p, &g); printf("MatMul_naive_ijk_N1024,%d,%.4f,%.3f,%.5f\n", p, 1024 / 12.0, g, t);
        t = run_mm(mm_ikj, 2048, p, &g);       printf("MatMul_ikj_N2048,%d,%.4f,%.3f,%.5f\n", p, 2048 / 12.0, g, t);
        t = run_mm(mm_blocked, 2048, p, &g);   printf("MatMul_blocked64_N2048,%d,%.4f,%.3f,%.5f\n", p, 2048 / 12.0, g, t);
        t = run_mm(mm_regblock, 2048, p, &g);  printf("MatMul_regblock_%s_N2048,%d,%.4f,%.3f,%.5f\n", SIMD_NAME, p, 2048 / 12.0, g, t);
        t = run_mm(mm_packed, 2048, p, &g);    printf("MatMul_packed_%s_N2048,%d,%.4f,%.3f,%.5f\n", SIMD_NAME, p, 2048 / 12.0, g, t);
        fflush(stdout);
    }
    return 0;
}
