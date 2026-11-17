#!/usr/bin/env python3
"""
analysis.py — аналитични модели и графики за курсовия проект
„Модели за измерване и оценка на производителността (Амдал, Густафсон–Барсис, Roofline)“
ТУ-София, ФКСТ, Компютърни архитектури. Автор: Алек Дренчев, ф.№ 121224110, гр. 43а

Употреба:  python3 analysis.py [папка_с_резултати] [папка_за_фигури]
           (по подразбиране ../results и ../figs)
Изисква:   numpy, matplotlib (pip install numpy matplotlib)

Скриптът:
  1) пресмята аналитичните модели (Амдал, Густафсон, Sun–Ni, Hill–Marty, Roofline);
  2) чете CSV файловете, генерирани от C бенчмарковете (run_all.sh);
  3) извежда обобщени числа в конзолата и записва фигурите като PNG.
"""
import csv
import os
import sys
import math
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "../results"
FIG = sys.argv[2] if len(sys.argv) > 2 else "../figs"
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- стил ----
# Категорийна палитра (фиксиран ред, валидирана за цветна слепота) + сиво
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY, INK, INK2 = "#8a8985", "#0b0b0b", "#52514e"
BLUES = ["#c6dbf3", "#9cc0ea", "#6fa3df", "#3f84d1", "#2a6bb8", "#1c4f8c", "#12355e"]  # последователна (светло → тъмно)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.labelcolor": INK2, "axes.edgecolor": "#b9b8b3",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5e1",
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "savefig.dpi": 200,
    "savefig.bbox": "tight", "figure.figsize": (7.6, 4.6),
})


def save(fig, name, source):
    fig.text(0.01, -0.02, source, fontsize=7.5, color=GREY, ha="left", va="top")
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print(f"  [фигура] {name}")


def read_csv(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


# ======================================================= 1. МОДЕЛИ ========
def amdahl(s, p):
    return 1.0 / (s + (1.0 - s) / p)


def gustafson(sp, p):
    return p - sp * (p - 1)


def sun_ni(s, p, G):
    return (s + (1 - s) * G) / (s + (1 - s) * G / p)


def amdahl_overhead(s, p, c):
    return 1.0 / (s + (1.0 - s) / p + c * p)


def hm_sym(f, n, r):
    pr = np.sqrt(r)
    return 1.0 / ((1 - f) / pr + f * r / (pr * n))


def hm_asym(f, n, r):
    pr = np.sqrt(r)
    return 1.0 / ((1 - f) / pr + f / (pr + n - r))


def hm_dyn(f, n, r):
    pr = np.sqrt(r)
    return 1.0 / ((1 - f) / pr + f / n)


def karp_flatt(S, p):
    return (1.0 / S - 1.0 / p) / (1.0 - 1.0 / p)


def roofline(I, P_peak, B_peak):
    """Горна граница на производителността: min(P_peak, I·B_peak)."""
    return np.minimum(P_peak, I * B_peak)


def fit_k(fs, S2):
    """Уточнен модел S = 1/(f + (1-f)/(2k)); k по метода на най-малките квадрати."""
    ks = np.linspace(0.8, 1.05, 501)
    err = [sum((y - 1 / (f + (1 - f) / (2 * k))) ** 2 for f, y in zip(fs, S2)) for k in ks]
    return float(ks[int(np.argmin(err))])


P = np.unique(np.round(np.logspace(0, np.log10(4096), 400)))
SS = [0.5, 0.25, 0.1, 0.05, 0.01, 0.001]

print("== Таблица: закон на Амдал ==")
for s in SS:
    row = [amdahl(s, p) for p in (2, 4, 16, 64, 256, 1024)]
    print(f"  s={s:<6} " + " ".join(f"{x:8.2f}" for x in row) + f"   max={1/s:.0f}")

# ---- Фиг. 2.1 Амдал: ускорение
fig, ax = plt.subplots()
ax.plot(P, P, color=GREY, lw=1.2, ls=":", label="идеално (S = p)")
for i, s in enumerate(SS):
    col = BLUES[i + 1]
    ax.plot(P, amdahl(s, P), color=col, label=f"s = {s:g}")
    ax.axhline(1 / s, color=col, lw=0.8, ls="--", alpha=0.7)
    ax.text(4300, 1 / s, f"1/s = {1/s:g}", va="center", fontsize=8, color=INK2)
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xlim(1, 4096); ax.set_ylim(1, 16384)
ax.set_xlabel("брой процесори p"); ax.set_ylabel("ускорение S(p)")
ax.set_title("Закон на Амдал: ускорението се насища при 1/s")
ax.legend(loc="upper left", fontsize=8.5, ncol=2)
save(fig, "fig2_1_amdahl_speedup.png", "Модел: S = 1 / (s + (1 − s)/p). Пунктир — асимптоти 1/s.")

# ---- Фиг. 2.2 Амдал: ефективност
fig, ax = plt.subplots()
for i, s in enumerate(SS):
    ax.plot(P, amdahl(s, P) / P * 100, color=BLUES[i + 1], label=f"s = {s:g}")
ax.axhline(50, color=GREY, lw=1, ls="--"); ax.text(1.1, 52, "E = 50%", color=INK2, fontsize=8)
ax.set_xscale("log", base=2); ax.set_xlim(1, 4096); ax.set_ylim(0, 102)
ax.set_xlabel("брой процесори p"); ax.set_ylabel("ефективност E(p), %")
ax.set_title("Ефективността пада под 50% при p > 1 + 1/s")
ax.legend(loc="upper right", fontsize=8.5)
save(fig, "fig2_2_amdahl_efficiency.png", "Модел: E = 1 / (1 + s(p − 1)).")

# ---- Фиг. 2.3 Амдал с режийни разходи
fig, ax = plt.subplots()
s0 = 0.01
for i, c in enumerate([0, 1e-5, 1e-4, 1e-3]):
    y = amdahl_overhead(s0, P, c)
    ax.plot(P, y, color=C[i] if c else GREY, label=("без режийни разходи" if c == 0 else f"c = {c:g}"))
    if c:
        ps = math.sqrt((1 - s0) / c); sm = amdahl_overhead(s0, ps, c)
        ax.plot([ps], [sm], "o", ms=8, color=C[i], mec="white", mew=2)
        ax.annotate(f"p* = {ps:.0f}, S = {sm:.1f}", (ps, sm), xytext=(8, 6), textcoords="offset points", fontsize=8, color=INK)
ax.set_xscale("log", base=2); ax.set_xlim(1, 4096); ax.set_ylim(0, 105)
ax.set_xlabel("брой процесори p"); ax.set_ylabel("ускорение S(p)")
ax.set_title("С режийни разходи c·p ускорението има максимум при p* = √((1 − s)/c)")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig2_3_amdahl_overhead.png", "Модел: S = 1 / (s + (1 − s)/p + c·p), s = 0,01.")

# ---- Фиг. 2.4 Hill–Marty
n = 256
R = np.logspace(0, np.log10(n), 300)
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
for ax, f in zip(axs, [0.975, 0.99]):
    for j, (fn, lab) in enumerate([(hm_sym, "симетричен"), (hm_asym, "асиметричен"), (hm_dyn, "динамичен")]):
        y = fn(f, n, R); k = int(np.argmax(y))
        ax.plot(R, y, color=C[j], label=lab)
        ax.plot([R[k]], [y[k]], "o", ms=7, color=C[j], mec="white", mew=2)
        endp = R[k] > n * 0.6
        ax.annotate(f"{y[k]:.0f} (r = {R[k]:.0f})", (R[k], y[k]), xytext=(-6 if endp else 4, 6), textcoords="offset points",
                    fontsize=8, ha="right" if endp else "left")
    ax.set_xscale("log", base=2); ax.set_xlim(1, n)
    ax.set_title(f"f = {f}"); ax.set_xlabel("ресурси на ядро r, BCE")
axs[0].set_ylabel("ускорение спрямо 1 BCE"); axs[0].legend(loc="upper left", fontsize=8.5)
fig.suptitle("Hill–Marty, n = 256 BCE: асиметричният чип печели 2–2,5 пъти", fontweight="bold", y=1.02)
save(fig, "fig2_4_hill_marty.png", "Модел на Hill & Marty (2008), perf(r) = √r. Точките — оптимален размер на ядрото.")
print("== Hill–Marty, n=256 (оптимум, непрекъснат r) ==")
for f in (0.5, 0.9, 0.975, 0.99, 0.999):
    out = []
    for fn in (hm_sym, hm_asym, hm_dyn):
        y = fn(f, n, R); k = int(np.argmax(y)); out.append(f"{y[k]:6.1f}@r={R[k]:5.1f}")
    print(f"  f={f}: " + "  ".join(out))

# ---- Фиг. 3.1 Амдал срещу Густафсон
fig, ax = plt.subplots()
P2 = P[P <= 1024]
ax.plot(P2, P2, color=GREY, lw=1.2, ls=":", label="идеално")
for i, s in enumerate([0.01, 0.05, 0.1, 0.25]):
    ax.plot(P2, amdahl(s, P2), color=C[i], label=f"Амдал, s = {s:g}")
    ax.plot(P2, gustafson(s, P2), color=C[i], ls="--", label=f"Густафсон, s′ = {s:g}")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xlim(1, 1024); ax.set_ylim(1, 1024)
ax.set_xlabel("брой процесори p"); ax.set_ylabel("ускорение")
ax.set_title("Силно (Амдал) срещу слабо (Густафсон) мащабиране")
ax.legend(loc="upper left", fontsize=7.8, ncol=2)
save(fig, "fig3_1_amdahl_vs_gustafson.png", "Модели: S_A = 1/(s + (1 − s)/p), S_G = p − s′(p − 1).")

# ---- Фиг. 3.2 Sun–Ni
fig, ax = plt.subplots()
s0 = 0.05
for i, (G, lab) in enumerate([(lambda p: np.ones_like(p), "G(p) = 1  (Амдал)"), (np.sqrt, "G(p) = √p"),
                              (lambda p: p, "G(p) = p  (Густафсон)"), (lambda p: p ** 1.5, "G(p) = p^1.5  (DGEMM)")]):
    ax.plot(P2, sun_ni(s0, P2, G(P2)), color=C[i], label=lab)
ax.plot(P2, P2, color=GREY, lw=1.2, ls=":", label="идеално")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xlim(1, 1024); ax.set_ylim(1, 1024)
ax.set_xlabel("брой процесори p"); ax.set_ylabel("ускорение")
ax.set_title("Sun–Ni: по-бърз растеж на работата → по-близо до идеалното")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig3_2_sun_ni.png", "Модел на Sun & Ni (1993), s = 0,05.")

# ============================================== 2. ИЗМЕРВАНИЯ ============
peak = read_csv("peak.csv"); stream = read_csv("stream.csv"); cbw = read_csv("cache_bw.csv")
sweep = read_csv("roofline_sweep.csv"); kern = read_csv("kernels.csv")
amd = read_csv("amdahl.csv"); gus = read_csv("gustafson.csv"); blas = read_csv("blas.csv")


def cache_sizes():
    """Размери на кешовете (KiB на ядро за L1/L2, общо за L3) от lscpu.txt."""
    d = {"L1": 48, "L2": 1280, "L3": 12288}
    env = os.environ.get("CACHE_KIB")          # напр. CACHE_KIB=48,1280,12288 при хибридни процесори
    if env:
        a, b, c = (float(x) for x in env.split(","))
        return {"L1": a, "L2": b, "L3": c}
    try:
        for line in open(os.path.join(RES, "lscpu.txt")):
            for key, tag in (("L1", "L1d cache:"), ("L2", "L2 cache:"), ("L3", "L3 cache:")):
                if line.startswith(tag):
                    parts = line.split(":")[1].split()
                    val = float(parts[0]) * (1024 if parts[1].startswith("MiB") else 1)
                    inst = int(line.split("(")[1].split()[0]) if "(" in line else 1
                    d[key] = val / inst if key != "L3" else val
    except (OSError, ValueError, IndexError):
        pass
    return d


CS = cache_sizes()
pk = {(r["variant"], int(r["threads"])): float(r["gflops_best"]) for r in peak}
st = {(r["kernel"], int(r["threads"])): float(r["GBs_best"]) for r in stream}
PS = sorted({t for _, t in pk})
best_var = "AVX512_FMA" if any(v == "AVX512_FMA" for v, _ in pk) else "AVX2_FMA"
Ppeak = max(pk.values()) if pk else 0                     # най-висока измерена производителност
p_at_peak = max((t for (v, t), g in pk.items() if g == Ppeak), default=1)
B1 = st.get(("Triad", 1), 0)
Bpeak = max((b for (k, t), b in st.items() if k == "Triad"), default=0)
p_at_bw = max((t for (k, t), b in st.items() if k == "Triad" and b == Bpeak), default=1)
print(f"== Машина: P_peak = {Ppeak:.1f} GFLOP/s (p={p_at_peak}), B_triad = {Bpeak:.1f} GB/s (p={p_at_bw}), "
      f"ridge = {Ppeak/Bpeak:.2f} FLOP/B; кеш: {CS}")
for (v, t), g in sorted(pk.items()):
    print(f"  peak {v:<13} p={t:<2}: {g:7.2f} GFLOP/s")
for (k, t), b in sorted(st.items()):
    print(f"  stream {k:<6} p={t:<2}: {b:6.2f} GB/s")

# ---- Фиг. 5.1 пикова производителност
if pk:
    names = [n for n in ["scalar_noFMA", "scalar_FMA", "AVX2_FMA", "AVX512_ADD", "AVX512_FMA"] if any(v == n for v, _ in pk)]
    labels = {"scalar_noFMA": "скаларен\nбез FMA", "scalar_FMA": "скаларен\nFMA", "AVX2_FMA": "AVX2\nFMA",
              "AVX512_ADD": "AVX-512\nсамо ADD", "AVX512_FMA": "AVX-512\nFMA"}
    x = np.arange(len(names)); w = 0.8 / len(PS)
    fig, ax = plt.subplots()
    for j, t in enumerate(PS):
        vals = [pk.get((nm, t), 0) for nm in names]
        bars = ax.bar(x + (j - (len(PS) - 1) / 2) * w, vals, w * 0.92, color=BLUES[1 + j * (len(BLUES) - 2) // max(1, len(PS) - 1)],
                      label=f"{t} {'нишка' if t == 1 else 'нишки'}")
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 3, f"{v:.0f}", ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([labels[n] for n in names], fontsize=8.5)
    ax.set_ylabel("GFLOP/s (двойна точност)"); ax.grid(axis="x", visible=False)
    ax.set_title(f"Пикова производителност: максимум {Ppeak:.0f} GFLOP/s при {p_at_peak} нишки")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "fig5_1_peak.png", "Измерване: peak.c, 12 независими акумулатора, най-добро от 7 повторения.")

# ---- Фиг. 5.2 честотна лента по нива
lvl = {}
if cbw:
    fig, ax = plt.subplots()
    th = sorted({int(r["threads"]) for r in cbw})
    for j, t in enumerate(th):
        pts = [(float(r["working_set_KiB"]), float(r["GBs_best"])) for r in cbw if int(r["threads"]) == t]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "-o", ms=3.5, color=[BLUES[3], BLUES[6]][j % 2], label=f"{t} {'нишка' if t == 1 else 'нишки'}")
        def plateau(lo, hi):
            v = [y for x_, y in pts if lo <= x_ <= hi]
            return float(np.median(v)) if v else float("nan")
        lvl[t] = {"L1": max([y for x_, y in pts if x_ <= CS["L1"]] or [float("nan")]),
                  "L2": plateau(4 * CS["L1"], 0.8 * CS["L2"]),
                  "L3": plateau(1.5 * CS["L2"], 0.5 * CS["L3"]),
                  "DRAM": plateau(8 * CS["L3"], 1e12)}
    ymax = max(float(r["GBs_best"]) for r in cbw) * 1.2
    for xv, lab in [(CS["L1"], f"L1d = {CS['L1']:.0f} KiB"), (CS["L2"], f"L2 = {CS['L2']/1024:.2f} MiB"),
                    (CS["L3"], f"L3 = {CS['L3']/1024:.0f} MiB")]:
        ax.axvline(xv, color=GREY, lw=0.9, ls="--"); ax.text(xv * 1.1, ymax * 0.98, lab, fontsize=7.5, color=INK2, rotation=90, va="top")
    ax.set_xscale("log", base=2); ax.set_ylim(0, ymax)
    ax.set_xlabel("работно множество (3 масива), KiB"); ax.set_ylabel("честотна лента, GB/s (Triad, 24 B/елемент)")
    ax.set_title("Честотната лента пада на стъпала при всяко ниво на кеша")
    ax.legend(loc="center right")
    save(fig, "fig5_2_cache_bw.png", "Измерване: cache_bw.c, ядро Triad, най-добро от 5 повторения. Размерите на кеша са за P-ядро (lscpu).")
    print("== Плата на честотната лента (GB/s) ==")
    for t, d in lvl.items():
        print(f"  p={t}: " + "  ".join(f"{k}={v:.1f}" for k, v in d.items()))

I = np.logspace(-2, 2.3, 400)
# ---- Фиг. 4.1 Roofline с тавани
if pk and st:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ceil = [(v, max(g for (vv, t), g in pk.items() if vv == v)) for v in
            ["AVX512_FMA", "AVX2_FMA", "AVX512_ADD", "scalar_FMA", "scalar_noFMA"] if any(vv == v for vv, _ in pk)]
    ceil.sort(key=lambda z: -z[1])
    labs = {"AVX512_FMA": "AVX-512 + FMA", "AVX2_FMA": "AVX2 + FMA", "AVX512_ADD": "AVX-512 без FMA",
            "scalar_FMA": "скаларен FMA", "scalar_noFMA": "скаларен без FMA"}
    for k, (v, Pc) in enumerate(ceil):
        ax.plot(I, np.minimum(Pc, Bpeak * I), color=C[0] if k == 0 else GREY, lw=2.4 if k == 0 else 1.1, ls="-" if k == 0 else "--")
        ax.text(150, Pc * 1.06, f"{labs[v]}{' (пик)' if k == 0 else ''}: {Pc:.0f}", ha="right", fontsize=8, color=INK if k == 0 else INK2)
    ax.plot(I, np.minimum(Ppeak, B1 * I), color=GREY, lw=1.1, ls="--")
    ax.text(0.012, B1 * 0.012 * 0.55, f"DRAM, 1 нишка: {B1:.1f} GB/s", fontsize=8, color=INK2, rotation=29)
    ax.text(0.012, Bpeak * 0.012 * 1.35, f"DRAM, максимум ({p_at_bw} нишки): {Bpeak:.1f} GB/s", fontsize=8, color=INK, rotation=29)
    ridge = Ppeak / Bpeak
    ax.axvline(ridge, color=GREY, lw=0.8, ls=":"); ax.text(ridge * 1.07, 0.35, f"ridge point\nI* = {ridge:.1f}", fontsize=8, color=INK2)
    ax.text(0.03, 120, "ограничено от паметта", fontsize=9, color=INK2, style="italic")
    ax.text(18, 1.2, "ограничено от\nизчисленията", fontsize=9, color=INK2, style="italic")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.01, 200); ax.set_ylim(0.1, 800)
    ax.set_xlabel("аритметична интензивност I, FLOP/B"); ax.set_ylabel("производителност, GFLOP/s")
    ax.set_title(f"Roofline на тестовата система: ridge point при {ridge:.1f} FLOP/B")
    save(fig, "fig4_1_roofline_ceilings.png", "Тавани: максимумът по брой нишки за всеки вариант на peak.c; DRAM от stream.c (Triad).")

# ---- Фиг. 4.2 йерархичен roofline (едно P-ядро)
if lvl and pk:
    d = lvl[1]; P1 = max(g for (v, t), g in pk.items() if t == 1)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for k, (name, col) in enumerate([("L1", C[0]), ("L2", C[2]), ("L3", C[3]), ("DRAM", C[1])]):
        b = d[name]
        ax.plot(I, np.minimum(P1, b * I), color=col, lw=2.0, label=f"{name}: {b:.0f} GB/s (ridge {P1/b:.1f})")
    ax.axhline(P1, color=INK, lw=1); ax.text(0.012, P1 * 1.08, f"пик на 1 ядро: {P1:.0f} GFLOP/s", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.01, 200); ax.set_ylim(0.1, 300)
    ax.set_xlabel("аритметична интензивност спрямо даденото ниво, FLOP/B"); ax.set_ylabel("производителност, GFLOP/s")
    ax.set_title("Йерархичен Roofline на едно P-ядро: всяко ниво има свой покрив")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "fig4_2_roofline_hierarchical.png", "Честотни ленти: плата от cache_bw.c (1 нишка); пик от peak.c (1 нишка).")

# ---- Фиг. 5.3 емпиричен roofline (sweep)
if sweep:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for j, t in enumerate(sorted({int(r["threads"]) for r in sweep})):
        rows = [r for r in sweep if int(r["threads"]) == t]
        ai = np.array([float(r["AI"]) for r in rows]); g = np.array([float(r["GFLOPs_best"]) for r in rows])
        Bm = np.median([float(r["GBs_best"]) for r in rows if float(r["AI"]) <= 2]); Pm = g.max()
        col = [BLUES[3], BLUES[6]][j % 2]
        ax.plot(I, np.minimum(Pm, Bm * I), color=col, lw=1.0, ls="--")
        ax.plot(ai, g, "o", ms=6.5, color=col, mec="white", mew=1.5, label=f"{t} {'нишка' if t == 1 else 'нишки'}: B ≈ {Bm:.1f} GB/s, P ≈ {Pm:.0f} GFLOP/s")
        print(f"  sweep p={t}: B_eff={Bm:.2f} GB/s, P_max={Pm:.1f}, ridge={Pm/Bm:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.08, 100); ax.set_ylim(0.8, 500)
    ax.set_xlabel("аритметична интензивност I = d/8, FLOP/B"); ax.set_ylabel("производителност, GFLOP/s")
    ax.set_title("Емпиричен Roofline: полином от степен d, измерено")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "fig5_3_roofline_sweep.png", "Измерване: roofline_sweep.c (схема на Хорнер, 16 B/елемент). Пунктир — модел min(P, I·B) с измерените P и B.")

# ---- Фиг. 5.4 реални ядра върху roofline (при p = броя на нишките с най-голяма честотна лента)
lab = {"DAXPY": "DAXPY", "DOT": "DOT", "SpMV_CSR": "SpMV (CSR)", "Stencil3D_7pt": "3D шаблон 7 т.",
       "MatMul_naive_ijk_N1024": "MatMul ijk", "MatMul_ikj_N2048": "MatMul ikj", "MatMul_blocked64_N2048": "MatMul блок. 64"}
def klab(k):
    if k.startswith("MatMul_regblock"): return "MatMul рег. блок."
    if k.startswith("MatMul_packed"): return "MatMul пакетиран"
    if k.startswith("OpenBLAS"): return "OpenBLAS DGEMM"
    return lab.get(k, k)
if kern and pk:
    t = p_at_bw
    rows = [r for r in kern if int(r["threads"]) == t]
    Pt = max(g for (v, tt), g in pk.items() if tt == t)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(I, np.minimum(Pt, Bpeak * I), color=C[0], lw=2.2)
    Bwa = Bpeak * 32 / 24
    ax.plot(I, np.minimum(Pt, Bwa * I), color=C[0], lw=1, ls=":")
    ax.text(0.75, Bwa * 0.75 * 1.35, f"DRAM с write-allocate: {Bwa:.1f} GB/s", fontsize=7.5, color=INK2, rotation=34)
    ax.text(1.3, Bpeak * 1.3 * 0.42, f"DRAM (STREAM): {Bpeak:.1f} GB/s", fontsize=7.5, color=INK, rotation=34)
    ax.text(0.012, Pt * 1.07, f"пик при {t} нишки: {Pt:.0f} GFLOP/s", fontsize=7.5, color=INK)
    off = {"DAXPY": (-8, 0, "right"), "DOT": (6, 9, "left"), "SpMV_CSR": (6, -9, "left"), "Stencil3D_7pt": (8, 0, "left"),
           "MatMul_blocked64_N2048": (-8, 5, "right"), "MatMul_ikj_N2048": (-8, -6, "right")}
    for r in rows:
        a, g = float(r["AI"]), float(r["GFLOPs_best"]); mm = r["kernel"].startswith("MatMul")
        ax.plot([a], [g], "s" if mm else "o", ms=7.5, color=C[1] if mm else C[2], mec="white", mew=1.5)
        o = off.get(r["kernel"], (-8, 0, "right"))
        ax.annotate(f"{klab(r['kernel'])}: {g:.1f}", (a, g), xytext=o[:2], textcoords="offset points", fontsize=7.5, ha=o[2], va="center", color=INK)
        print(f"  ядро {r['kernel']:<30} p={t} AI={a:8.3f}  P={g:7.2f}  граница={min(Pt, Bwa * a):7.1f}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.01, 400); ax.set_ylim(0.1, 800)
    ax.set_xlabel("алгоритмична аритметична интензивност, FLOP/B"); ax.set_ylabel("производителност, GFLOP/s")
    ax.set_title(f"Реални ядра върху Roofline ({t} нишки на P-ядрата)")
    save(fig, "fig5_4_roofline_kernels.png", "Измерване: kernels.c; кръгове — ядра с ниска AI, квадрати — матрично умножение.")

# ---- Фиг. 5.5 Амдал: измерено срещу модела с ефективен брой процесори
if amd:
    S = {(float(r["f"]), int(r["threads"])): float(r["S_paired_median"]) for r in amd}
    fsx = sorted({f for f, _ in S}); pps = sorted({p for _, p in S})
    peff = {p: S[(0.0, p)] for p in pps}           # калибриране по f = 0
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4))
    ax = axs[0]
    for i, f in enumerate([f for f in fsx if f in (0.0, 0.05, 0.2, 0.5)]):
        col = C[i]
        ax.plot(pps, [amdahl(f, p) if f > 0 else p for p in pps], color=col, lw=1.0, ls=":")
        ax.plot(pps, [1 / (f + (1 - f) / peff[p]) for p in pps], color=col, lw=1.4, ls="--")
        ax.plot(pps, [S[(f, p)] for p in pps], "o", ms=5.5, color=col, mec="white", mew=1.2, label=f"f = {f:g}")
    ax.axvspan(4.5, 8.5, color="#f0efec", zorder=0); ax.axvspan(8.5, max(pps) + 0.5, color="#e7f1fb", zorder=0)
    ax.text(6.5, 0.4, "+ E-ядра", ha="center", fontsize=8, color=INK2); ax.text((8.5 + max(pps)) / 2 + 0.25, 0.4, "+ HT", ha="center", fontsize=8, color=INK2)
    ax.set_xlim(0.5, max(pps) + 0.5); ax.set_ylim(0, 8.5); ax.set_xlabel("брой нишки p"); ax.set_ylabel("ускорение S(p)")
    ax.set_title("S(p): измерено и модели"); ax.legend(loc="upper left", fontsize=8)
    ax = axs[1]
    for i, f in enumerate([0.0, 0.1, 0.3]):
        if (f, 2) in S:
            ax.plot(pps[1:], [karp_flatt(S[(f, p)], p) for p in pps[1:]], "o-", ms=5, lw=1.2, color=C[i], mec="white", mew=1.2, label=f"f = {f:g}")
            ax.axhline(f, color=C[i], lw=0.8, ls=":")
    ax.axvspan(4.5, 8.5, color="#f0efec", zorder=0); ax.axvspan(8.5, max(pps) + 0.5, color="#e7f1fb", zorder=0)
    ax.set_xlim(1.5, max(pps) + 0.5); ax.set_xlabel("брой нишки p"); ax.set_ylabel("Karp–Flatt e")
    ax.set_title("Karp–Flatt e(p): скок при p = 5"); ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Проверка на закона на Амдал на хибриден процесор (amdahl.c)", fontweight="bold", y=1.02)
    save(fig, "fig5_5_amdahl_measured.png", "Измерване: amdahl.c, 31 сдвоени повторения. Точков пунктир — класически Амдал; пунктир — Амдал с p_eff = S(p, f=0).")
    res = [S[(f, p)] - 1 / (f + (1 - f) / peff[p]) for f in fsx if f > 0 for p in pps if p > 1]
    cl = [S[(f, p)] - amdahl(f, p) for f in fsx if f > 0 for p in pps if p > 1]
    print(f"  Амдал: RMS класически = {math.sqrt(np.mean(np.square(cl))):.3f}, RMS с p_eff = {math.sqrt(np.mean(np.square(res))):.3f}")
    print("  p_eff/p:", {p: round(peff[p] / p, 3) for p in pps})

# ---- Фиг. 5.6 Густафсон: измерено
if gus:
    fig, ax = plt.subplots()
    alphas = sorted({float(r["alpha"]) for r in gus}); pmx = max(int(r["threads"]) for r in gus)
    ax.plot([1, pmx], [1, pmx], color=GREY, lw=1, ls=":", label="идеално")
    for i, a in enumerate(alphas):
        rows = [r for r in gus if float(r["alpha"]) == a]
        pp = [int(r["threads"]) for r in rows]; Sv = [float(r["S_scaled"]) for r in rows]
        SG = [float(r["S_gustafson"]) for r in rows]
        ax.plot(pp, SG, color=C[i], lw=1.3, ls="--")
        ax.plot(pp, Sv, "o-", ms=6.5, color=C[i], mec="white", mew=1.5, lw=1.0, label=f"α = {a:g}")
    ax.axvspan(4.5, 8.5, color="#f0efec", zorder=0); ax.axvspan(8.5, pmx + 0.5, color="#e7f1fb", zorder=0)
    ax.set_xlim(0.5, pmx + 0.5); ax.set_ylim(0, pmx + 0.5)
    ax.set_xlabel("брой нишки p"); ax.set_ylabel("мащабирано ускорение S_s(p)")
    ax.set_title("Слабо мащабиране: измерено (точки) и Густафсон (пунктир)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig5_6_gustafson_measured.png", "Измерване: gustafson.c, медиана на 9 сдвоени повторения. Сиво — E-ядра, синьо — Hyper-Threading.")

# ---- Фиг. 6.1 мащабиране на реални ядра: памет срещу изчисления
if kern and st:
    ps_k = sorted({int(r["threads"]) for r in kern})
    G = {(r["kernel"], int(r["threads"])): float(r["GFLOPs_best"]) for r in kern}
    fig, ax = plt.subplots()
    ax.plot(ps_k, ps_k, color=GREY, lw=1.1, ls=":", label="идеално (S = p)")
    bsat = Bpeak / B1
    ax.plot(ps_k, [min(p, bsat) for p in ps_k], color=GREY, lw=1.6, ls="--", label=f"граница на паметта B_max/B₁ = {bsat:.2f}")
    sel = [k for k in ["DAXPY", "Stencil3D_7pt", "DOT", "SpMV_CSR", "MatMul_blocked64_N2048"] if (k, 1) in G]
    sel += [k for k in {kk for kk, _ in G} if k.startswith("MatMul_packed")]
    for i, k in enumerate(sel):
        ax.plot(ps_k, [G[(k, p)] / G[(k, 1)] for p in ps_k], "o-", ms=5.5, lw=1.4, color=C[i], mec="white", mew=1.2, label=klab(k))
    ax.plot(ps_k, [st[("Triad", p)] / B1 for p in ps_k if ("Triad", p) in st], "s--", ms=5, lw=1, color=INK2, label="STREAM Triad (GB/s)")
    ax.axvspan(4.5, 8.5, color="#f0efec", zorder=0); ax.axvspan(8.5, max(ps_k) + 0.5, color="#e7f1fb", zorder=0)
    ax.set_xlim(0.5, max(ps_k) + 0.5); ax.set_ylim(0, 6.5); ax.set_xticks(ps_k)
    ax.set_xlabel("брой нишки p"); ax.set_ylabel("ускорение спрямо 1 нишка")
    ax.set_title("Ядрата с ниска I спират да се ускоряват след 1–2 нишки")
    ax.legend(loc="upper left", fontsize=7.6, ncol=2)
    save(fig, "fig6_1_amdahl_roofline.png", "Измерване: kernels.c и stream.c. Сиво — E-ядра, синьо — Hyper-Threading.")
    for k in sel:
        print("  мащабиране", k, [round(G[(k, p)] / G[(k, 1)], 2) for p in ps_k])

print("Готово.")
