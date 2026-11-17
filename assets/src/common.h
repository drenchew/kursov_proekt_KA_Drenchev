/*
 * common.h — общи помощни функции за микробенчмарковете
 * Курсов проект по Компютърни архитектури, ТУ-София, ФКСТ
 * Тема: Модели за измерване и оценка на производителността
 * Автор: Алек Дренчев, ф.№ 121224110, гр. 43а
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/* Подравнено заделяне на памет (64 B = 1 кеш ред, подходящо за AVX-512) */
static inline void *xmalloc_aligned(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0 || p == NULL) {
        fprintf(stderr, "posix_memalign(%zu) failed\n", bytes);
        exit(EXIT_FAILURE);
    }
    return p;
}

/* Часовник с висока резолюция (стенно време, секунди) */
static inline double now(void) { return omp_get_wtime(); }

/* Сравнение за qsort — за медиана */
static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Статистика върху масив от времена: минимум и медиана */
typedef struct { double min, med, max; } stats_t;

static inline stats_t stats(double *t, int n) {
    double *c = (double *)malloc(sizeof(double) * n);
    memcpy(c, t, sizeof(double) * n);
    qsort(c, n, sizeof(double), cmp_dbl);
    stats_t s = { c[0], (n % 2) ? c[n / 2] : 0.5 * (c[n / 2 - 1] + c[n / 2]), c[n - 1] };
    free(c);
    return s;
}

/* Следващ брой нишки в поредицата 1, 2, 4, 8, ..., maxp (maxp винаги е включен).
 * Пести време на машини с много ядра, без да губи формата на кривите. */
static inline int next_p(int p, int maxp) {
    if (p >= maxp) return maxp + 1;
    return (2 * p <= maxp) ? 2 * p : maxp;
}

/* Предотвратява премахването на изчисления от оптимизатора */
static volatile double g_sink;

#endif
