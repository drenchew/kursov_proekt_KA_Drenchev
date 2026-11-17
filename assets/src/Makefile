# Makefile — курсов проект „Модели за оценка на производителността“
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wno-unused-function
LDLIBS  = -lm
BINS    = peak stream cache_bw roofline_sweep kernels amdahl gustafson

all: $(BINS)

peak: peak.c common.h
	$(CC) $(CFLAGS) -fno-tree-vectorize -fno-tree-slp-vectorize $< -o $@ $(LDLIBS)
roofline_sweep: roofline_sweep.c common.h
	$(CC) $(CFLAGS) -mprefer-vector-width=512 $< -o $@ $(LDLIBS)
amdahl: amdahl.c common.h
	$(CC) -O2 -march=native -fopenmp $< -o $@ $(LDLIBS)
gustafson: gustafson.c common.h
	$(CC) -O2 -march=native -fopenmp $< -o $@ $(LDLIBS)
%: %.c common.h
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

clean:
	rm -f $(BINS)
.PHONY: all clean
