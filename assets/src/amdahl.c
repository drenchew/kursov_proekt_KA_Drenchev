/*
 * amdahl.c — експериментална проверка на закона на Амдал (силно мащабиране).
 *
 * Задачата има ФИКСИРАН общ обем: M работни единици. Делът f се изпълнява
 * последователно (само от главната нишка), а останалите (1-f)·M — паралелно
 * с OpenMP върху p нишки. Всяка работна единица е изчислително ограничена
 * (верига от FMA), така че паметта не влияе на резултата.
 *
 *   S(p)  = медиана на T_r(1) / T_r(p)      — измерено ускорение (сдвоени измервания)
 *   S_A(p)= 1 / (f + (1-f)/p)               — прогноза по Амдал
 *   e     = (1/S - 1/p) / (1 - 1/p)         — метрика на Karp–Flatt
 *
 * Компилация: gcc -O2 -march=native -fopenmp amdahl.c -o amdahl -lm
 * Употреба:   ./amdahl [PMAX]   (PMAX > брой ядра → свръхабониране)
 */
#include "common.h"

/* Една работна единица: ~512 зависими FMA (≈ 2048 такта) */
static inline double unit(double x) {
    for (int k = 0; k < 512; k++) x = fma(x, 0.9999999, 1e-7);
    return x;
}

static double run(long M, double f, int p) {
    long Ms = (long)(f * M), Mp = M - Ms;
    double acc = 0;
    double t0 = now();
    /* posledovatelna chast */
    for (long i = 0; i < Ms; i++) acc += unit((double)i * 1e-9);
    /* --- parallel part --- */
#pragma omp parallel for num_threads(p) schedule(static) reduction(+:acc)
    for (long i = 0; i < Mp; i++) acc += unit((double)i * 1e-9);
    double t = now() - t0;
    g_sink = acc;
    return t;
}

int main(int argc, char **argv) {
    const int pmax = (argc > 1) ? atoi(argv[1]) : omp_get_num_procs();
    const long M = 1L << 20;          /* ~1 млн. единици → T(1) ≈ 0,5 s */
    const double fs[] = { 0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75 };
    const int nf = sizeof(fs) / sizeof(fs[0]);
    const int reps = 31;

    printf("f,threads,T_best,S_paired_median,S_q25,S_q75,S_amdahl,karp_flatt\n");
    for (int i = 0; i < nf; i++) {
        /* СДВОЕНИ измервания: при всяко повторение r конфигурациите
         * p = 1..pmax се пускат една след друга и се изчислява отношението
         * S_r(p) = T_r(1) / T_r(p). Така бавните промени на тактовата честота
         * (Turbo Boost, споделен хост) се компенсират, защото действат и на
         * числителя, и на знаменателя. Отчита се медианата на S_r и
         * интерквартилният обхват [q25, q75]. */
        double t[129][64], ratio[64];
        for (int r = 0; r < reps; r++)
            for (int p = 1; p <= pmax; p++) t[p][r] = run(M, fs[i], p);
        for (int p = 1; p <= pmax; p++) {
            for (int r = 0; r < reps; r++) ratio[r] = t[1][r] / t[p][r];
            qsort(ratio, reps, sizeof(double), cmp_dbl);
            double S = (reps % 2) ? ratio[reps / 2] : 0.5 * (ratio[reps / 2 - 1] + ratio[reps / 2]);
            double q25 = ratio[reps / 4], q75 = ratio[(3 * reps) / 4];
            double Tp = stats(t[p], reps).min;
            double SA = 1.0 / (fs[i] + (1.0 - fs[i]) / p);
            double e = (p > 1) ? (1.0 / S - 1.0 / p) / (1.0 - 1.0 / p) : NAN;
            printf("%.2f,%d,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f\n", fs[i], p, Tp, S, q25, q75, SA, e);
        }
        fflush(stdout);
    }
    return 0;
}
