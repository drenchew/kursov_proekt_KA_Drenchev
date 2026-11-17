/*
 * gustafson.c — експериментална проверка на закона на Густафсон–Барсис
 * (слабо мащабиране, weak scaling).
 *
 * Последователната работа е ФИКСИРАНА (Ws единици), а паралелната работа
 * РАСТЕ пропорционално на броя нишки: Wp_total = p · Wp. Така времето на p
 * нишки остава приблизително постоянно, а обемът на задачата расте.
 *
 *   T(p)     — време на мащабираната задача с p нишки
 *   T1*(p)   — време на СЪЩАТА мащабирана задача с 1 нишка
 *   S_s(p)   = T1*(p) / T(p)                  — измерено мащабирано ускорение
 *   s'       = T_serial / T(p)                — сериен дял, измерен при p нишки
 *   S_G(p)   = s' + p (1 - s') = p - (p-1) s' — прогноза по Густафсон–Барсис
 *
 * Компилация: gcc -O2 -march=native -fopenmp gustafson.c -o gustafson -lm
 */
#include "common.h"

static inline double unit(double x) {
    for (int k = 0; k < 512; k++) x = fma(x, 0.9999999, 1e-7);
    return x;
}

typedef struct { double total, serial; } tm_t;

static tm_t run(long Ws, long WpTotal, int p) {
    double acc = 0; tm_t r;
    double t0 = now();
    for (long i = 0; i < Ws; i++) acc += unit((double)i * 1e-9);
    double t1 = now();
#pragma omp parallel for num_threads(p) schedule(static) reduction(+:acc)
    for (long i = 0; i < WpTotal; i++) acc += unit((double)i * 1e-9);
    double t2 = now();
    g_sink = acc; r.total = t2 - t0; r.serial = t1 - t0;
    return r;
}

int main(int argc, char **argv) {
    const int pmax = (argc > 1) ? atoi(argv[1]) : omp_get_num_procs();
    const long W = 1L << 19;                       /* базов обем (p = 1) */
    const double alphas[] = { 0.05, 0.10, 0.20, 0.50 };  /* сериен дял при p = 1 */
    const int na = sizeof(alphas) / sizeof(alphas[0]);
    const int reps = 9;

    printf("alpha,threads,T_p,T1_scaled,S_scaled,s_prime,S_gustafson,S_amdahl_same_f\n");
    for (int ia = 0; ia < na; ia++) {
        long Ws = (long)(alphas[ia] * W), Wp = W - Ws;
        double tp[129][64], t1[129][64], ts[129][64];
        /* редуване (round-robin) на всички конфигурации при всяко повторение */
        for (int r = 0; r < reps; r++)
            for (int p = 1; p <= pmax; p = next_p(p, pmax)) {
                tm_t a = run(Ws, Wp * p, p); tp[p][r] = a.total; ts[p][r] = a.serial;
                tm_t b = (p == 1) ? a : run(Ws, Wp * p, 1); t1[p][r] = b.total;
            }
        for (int p = 1; p <= pmax; p = next_p(p, pmax)) {
            /* сдвоени отношения T1*_r / T_r(p), медиана — виж amdahl.c */
            double ratio[64];
            for (int r = 0; r < reps; r++) ratio[r] = t1[p][r] / tp[p][r];
            qsort(ratio, reps, sizeof(double), cmp_dbl);
            double S = ratio[reps / 2];
            double Tp = stats(tp[p], reps).med, T1 = stats(t1[p], reps).med, Ts = stats(ts[p], reps).med;
            double sp = Ts / Tp;
            double SG = sp + p * (1.0 - sp);
            /* сериен дял на мащабираната задача, ако се гледа като фиксиран обем */
            double f = (double)Ws / (double)(Ws + Wp * p);
            double SA = 1.0 / (f + (1.0 - f) / p);
            printf("%.2f,%d,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f\n", alphas[ia], p, Tp, T1, S, sp, SG, SA);
        }
        fflush(stdout);
    }
    return 0;
}
