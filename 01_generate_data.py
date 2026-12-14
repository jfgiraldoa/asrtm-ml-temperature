"""Step 1. PHREEQC + transport runs at several flows and temperatures; every chemistry call is stored.

Writes data/<name>.npz (one row per cell per step). Run: python 01_generate_data.py base     (or: control)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import cases
from chemistry import Recorder, ThermalEngesgaard

HERE = Path(__file__).parent
cfg = json.loads((HERE / "config.json").read_text())
name = sys.argv[1] if len(sys.argv) > 1 else "base"
design = cfg["data"][name]
dx = cases.LENGTH / cases.CELLS
flows = [(c, d) for c in cfg["flows"]["courant"] for d in cfg["flows"]["diffusion_number"] if (c, d) != (1.0, 1.33916)]

# one different temperature per run, stratified over the range; run k of every flow comes from the k-th block
rng = np.random.default_rng(cfg["seed"])
n, (lo, hi) = design["runs_per_flow"], design["range"]
t = lo + (hi - lo) * (np.arange(n * len(flows)) + rng.random(n * len(flows))) / (n * len(flows))
temps = np.stack([rng.permutation(block) for block in t.reshape(n, len(flows))], axis=1)

(HERE / "data").mkdir(exist_ok=True)
t0, rows, run, total = time.time(), [], 0, n * len(flows)
for (courant, dn), ts in zip(flows, temps):
    for T in ts:
        engine = Recorder(ThermalEngesgaard(cells=cases.CELLS, database=cases.DATABASE, temperature=T))
        cases.run_1d(engine, velocity=courant * dx / cases.DT, diffusion=dn * dx**2 / cases.DT)
        rows += [{**r, "run": np.full(cases.CELLS, run), "cell": np.arange(cases.CELLS)} for r in engine.rows]
        run += 1
        print(f"run {run}/{total}  Courant {courant}  D* {dn}  T {T:.1f} C  {time.time() - t0:.0f} s", flush=True)
data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
for el, (wc, wd) in {"Ca": (1, 1), "C": (1, 2), "Mg": (0, 1)}.items():
    a = data[f"in_{el}"] + wc * data["in_calcite"] + wd * data["in_dolomite"]
    b = data[f"out_{el}"] + wc * data["out_calcite"] + wd * data["out_dolomite"]
    print(f"mass balance {el}: max error {np.abs(a - b).max():.1e} mol/L")
np.savez_compressed(HERE / "data" / f"{name}.npz", **data)
print(f"data/{name}.npz: {len(data['T'])} rows", flush=True)
