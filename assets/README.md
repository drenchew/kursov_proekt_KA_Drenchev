# Курсов проект по Компютърни архитектури — ТУ-София, ФКСТ
## Модели за измерване и оценка на производителността (Амдал, Густафсон–Барсис, Roofline)
Автор: Алек Дренчев, ф.№ 121224110, гр. 43а

### Съдържание на архива
- `src/` — изходен код (C/OpenMP + Python), Makefile, run_all.sh
- `results/` — CSV файлове с измерванията от тестовата система (Intel Xeon, 2 ядра, AVX-512), описани в Глава 5
- `results/old/` — междинни прогони (преди въвеждане на сдвоените измервания), запазени за прозрачност
- `figs/` — всички фигури от проекта (PNG, 200 dpi)

### Изисквания (Ubuntu/Debian)
    sudo apt install build-essential python3-numpy python3-matplotlib

### Бърз старт (за изпращане на резултатите)
    sudo apt install build-essential python3-numpy python3-matplotlib
    unzip kursov_proekt_KA_Drenchev.zip -d ka-proekt && cd ka-proekt/src
    bash run_all.sh                 # ~10–20 мин
    cd .. && zip -r rezultati.zip results

Кодът автоматично ползва AVX-512, ако процесорът го поддържа, иначе AVX2.

### Възпроизвеждане
    cd src
    ./run_all.sh            # компилира, измерва (~10 мин.) и генерира графиките
    # или поотделно:
    make && ./peak && ./stream && ./cache_bw && ./roofline_sweep && ./kernels
    ./amdahl 4 && ./gustafson 4
    python3 blas_bench.py > ../results/blas.csv
    python3 analysis.py ../results ../figs

Tips:`sudo cpupower frequency-set -g performance`.
