"""Step 5. Figures and checks beyond R2 for one or more models (model = <formulation>_<data>).

F1 parity on the test cells (R2), F2 profiles in the column, F3 error vs temperature, F4 zoom on the calcite front
(all models given, PHREEQC in black). Also writes results/checks_<model>.json: front shift (cells), Ca peak error,
relative L2 of Ca and column inventory error; the first model given is the one shown in F1-F3.
Run: python 05_figures_and_checks.py hybrid_base_loop2 [hybrid_control ...]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

R = Path(__file__).parent / "results"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
models = sys.argv[1:]
main = models[0]
UNITS = {"Ca": "mol/L", "C": "mol/L", "Mg": "mol/L", "calcite": "mol/L", "dolomite": "mol/L", "pH": ""}
INTERP = (17.5, 25.0, 32.5, 47.5, 62.5, 77.5)


def front(x, v):
    """Position where calcite reaches half of its downstream value (linear interpolation between cells)."""
    h = 0.5 * v[-1]; i = int(np.argmax(v >= h))
    return x[i - 1] + (h - v[i - 1]) / (v[i] - v[i - 1]) * (x[i] - x[i - 1])


# checks
for m in models:
    p = np.load(R / f"profiles_{m}.npz"); x = p["x"]; dx = x[1] - x[0]
    rows = []
    for T in INTERP:
        g = lambda s, k: p[f"{s}_{T}_{k}"]
        inv = {}
        for el, (wc, wd) in {"Ca": (1, 1), "C": (1, 2), "Mg": (0, 1)}.items():
            tot = lambda s: (g(s, el) + wc * g(s, "calcite") + wd * g(s, "dolomite")).sum()
            inv[el] = 100 * (tot("model") / tot("phreeqc") - 1)
        rows.append({"T": T,
                     "front_shift_cells": (front(x, g("model", "calcite")) - front(x, g("phreeqc", "calcite"))) / dx,
                     "Ca_peak_error_pct": 100 * (g("model", "Ca").max() / g("phreeqc", "Ca").max() - 1),
                     "Ca_L2_pct": 100 * np.linalg.norm(g("model", "Ca") - g("phreeqc", "Ca")) / np.linalg.norm(g("phreeqc", "Ca")),
                     **{f"inventory_{k}_pct": v for k, v in inv.items()}})
    mean = {k: float(np.mean([abs(r[k]) for r in rows])) for k in rows[0] if k != "T"}
    (R / f"checks_{m}.json").write_text(json.dumps({"per_temperature": rows, "mean_abs": mean}, indent=1))
    print(f"{m:22s} mean |front shift| {mean['front_shift_cells']:.2f} cells   mean |Ca peak| {mean['Ca_peak_error_pct']:.2f} %   "
          f"mean L2 Ca {mean['Ca_L2_pct']:.2f} %   max |inventory Ca| {max(abs(r['inventory_Ca_pct']) for r in rows):.3f} %")

# F1 parity (the hybrid uses the test data of its balance forest)
pt = main.replace("hybrid", "balance")
t = np.load(R / f"test_predictions_{pt}.npz"); r2 = json.loads((R / f"training_{pt}.json").read_text())["R2_test"]
idx = np.random.default_rng(0).choice(len(t["T"]), min(20000, len(t["T"])), replace=False)
fig, ax = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
for a, k in zip(ax.flat, UNITS):
    ph, f = t[f"phreeqc_{k}"], t[f"forest_{k}"]
    sc = a.scatter(ph[idx], f[idx], c=t["T"][idx], s=3, cmap="coolwarm", vmin=5, vmax=90, rasterized=True)
    a.plot([ph.min(), ph.max()], [ph.min(), ph.max()], "k-", lw=0.8)
    a.set_title(f"{k}   R² = {r2[k]:.4f}"); a.set_xlabel(f"PHREEQC {UNITS[k]}"); a.set_ylabel(f"model {UNITS[k]}")
    a.ticklabel_format(style="sci", scilimits=(-3, 3))
fig.colorbar(sc, ax=ax, shrink=0.6, label="temperature (°C)")
fig.suptitle(f"F1. {pt}: held-out test cells (20 %), state after one step", fontsize=10)
fig.savefig(R / f"F1_parity_{main}.png", dpi=130); plt.close(fig)

# F2 profiles
p = np.load(R / f"profiles_{main}.npz"); x = p["x"]; Ts = (25.0, 47.5, 77.5)
fig, ax = plt.subplots(len(Ts), 4, figsize=(14, 9))
for i, T in enumerate(Ts):
    for a, k in zip(ax[i], ("Ca", "calcite", "dolomite", "pH")):
        a.plot(x, p[f"phreeqc_{T}_{k}"], "k-", lw=2.2, label="PHREEQC")
        a.plot(x, p[f"model_{T}_{k}"], "--", lw=1.6, color="#D55E00", label=main)
        a.set_title(f"{k}, {T:g} °C", fontsize=10)
for a in ax[-1]: a.set_xlabel("x (m)")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.suptitle("F2. Benchmark flow (never trained) after 40 steps, model inside the 1D transport loop", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(R / f"F2_profiles_{main}.png", dpi=130); plt.close(fig)

# F3 error vs temperature
tab = json.loads((R / f"errors_{main}.json").read_text())
fig, a = plt.subplots(figsize=(7, 4))
for k, c in zip(UNITS, ("#0072B2", "#56B4E9", "#E69F00", "#D55E00", "#009E73", "#CC79A7")):
    a.plot([r["T"] for r in tab], [max(100 * r[k], 1e-3) for r in tab], "o-", color=c, label=k)
a.axhline(5, color="k", ls=":", lw=1); a.axvspan(90, 102, color="0.92"); a.set_yscale("log")
a.set_xlabel("temperature (°C)"); a.set_ylabel("max error / range (%)"); a.legend(frameon=False, ncol=3, fontsize=8)
a.set_title(f"F3. {main}: error in the loop (dotted: 5 % criterion; grey: outside training)", fontsize=10)
fig.tight_layout(); fig.savefig(R / f"F3_error_vs_temperature_{main}.png", dpi=130); plt.close(fig)

# F4 zoom on the front: full column with the zoom box on top, zoom below
colors = ["#D55E00", "#999999", "#0072B2", "#009E73"]
fig, ax = plt.subplots(2, 4, figsize=(17, 7))
for j, (T, k) in enumerate(((47.5, "Ca"), (47.5, "calcite"), (77.5, "Ca"), (77.5, "calcite"))):
    for m, col in zip(models, colors):
        p = np.load(R / f"profiles_{m}.npz"); x = p["x"]
        ax[0, j].plot(x, p[f"model_{T}_{k}"], "--", color=col, label=m); ax[1, j].plot(x, p[f"model_{T}_{k}"], "--s", ms=3, color=col)
    r = p[f"phreeqc_{T}_{k}"]
    ax[0, j].plot(x, r, "k-", lw=1.5, label="PHREEQC"); ax[1, j].plot(x, r, "k-o", ms=3)
    x0 = x[np.argmax(r)] if k == "Ca" else x[np.argmax(r > 0.5 * r[-1])]
    lo, hi, ylo, yhi = x0 - 0.04, x0 + 0.1, (0.8 * r.max() if k == "Ca" else 0.6 * r[-1]), 1.04 * r.max()
    ax[0, j].add_patch(Rectangle((lo, ylo), hi - lo, yhi - ylo, fill=False, ec="0.4", ls=":")); ax[0, j].set_title(f"{k}, {T:g} °C")
    ax[1, j].set_xlim(lo, hi); ax[1, j].set_ylim(ylo, yhi); ax[1, j].set_xlabel("x (m)"); ax[1, j].set_title("zoom (markers = cells)")
ax[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("F4. Calcite front: full column (box = zoom) and zoom", fontsize=10)
fig.tight_layout(); fig.savefig(R / f"F4_front_zoom_{main}.png", dpi=110); plt.close(fig)
print("figures in results/")
