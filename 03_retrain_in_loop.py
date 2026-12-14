"""Step 3. Retrain on the states the model itself visits inside the loop.

The hybrid model runs the training flows at new temperatures. At every step a PHREEQC engine ("shadow") receives the same
transported water and the model's minerals and gives the right answer for that state. Those rows are added to the data
and both forests (balance, fraction) are retrained. The benchmark flow is never used.
Needs: forest_balance_base and forest_fraction_base (step 2). Writes data/base_loop<k>.npz and the forests *_base_loop<k>.
Run: python 03_retrain_in_loop.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import cases
from chemistry import COMPONENTS, ThermalEngesgaard
from surrogate import SurrogateEngine, load_model

HERE = Path(__file__).parent
cfg = json.loads((HERE / "config.json").read_text())
dx = cases.LENGTH / cases.CELLS
flows = [(c, d) for c in cfg["flows"]["courant"] for d in cfg["flows"]["diffusion_number"] if (c, d) != (1.0, 1.33916)]
iterations, per_flow = cfg["loop_retraining"]["iterations"], cfg["loop_retraining"]["runs_per_flow"]


class Shadow:
    """The model advances the column; PHREEQC labels the model's states."""

    def __init__(self, model_engine, phreeqc):
        self.m, self.p, self.rows = model_engine, phreeqc, []
        self.boundary, self.temperature = model_engine.boundary, model_engine.temperature

    @property
    def snapshot(self):
        return self.m.snapshot

    def react(self, transported, *, time_step):
        before = self.m.snapshot
        self.p.set_minerals(before.calcite, before.dolomite)
        ref = self.p.react(transported, time_step=time_step)
        row = {f"in_{c}": np.asarray(transported[c], float).reshape(-1).copy() for c in COMPONENTS}
        row.update(in_calcite=before.calcite.copy(), in_dolomite=before.dolomite.copy(), T=self.temperature.copy())
        row.update({f"out_{c}": ref.concentrations[c].copy() for c in COMPONENTS})
        row.update(out_calcite=ref.calcite.copy(), out_dolomite=ref.dolomite.copy(), out_pH=ref.ph.copy())
        self.rows.append(row)
        return self.m.react(transported, time_step=time_step)


name = "base"
for it in range(1, iterations + 1):
    model = load_model(HERE / "results", "hybrid", name)
    old = np.load(HERE / "data" / f"{name}.npz"); old = {k: old[k] for k in old.files}
    rng = np.random.default_rng(cfg["seed"] + it)
    rows, run, first, total = [], int(old["run"].max()) + 1, int(old["run"].max()) + 1, len(flows) * per_flow
    for courant, dn in flows:
        for T in rng.uniform(5, 90, per_flow):
            new = lambda: ThermalEngesgaard(cells=cases.CELLS, database=cases.DATABASE, temperature=T)
            sh = Shadow(SurrogateEngine(new(), model, "hybrid"), new())
            cases.run_1d(sh, velocity=courant * dx / cases.DT, diffusion=dn * dx**2 / cases.DT)
            rows += [{**r, "run": np.full(cases.CELLS, run), "cell": np.arange(cases.CELLS)} for r in sh.rows]
            run += 1
            print(f"iteration {it}/{iterations}  run {run - first}/{total}  T {T:.1f} C", flush=True)
    add = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    name = f"base_loop{it}"
    np.savez_compressed(HERE / "data" / f"{name}.npz", **{k: np.concatenate([old[k], add[k]]) for k in old})
    print(f"data/{name}.npz: {len(old['T']) + len(add['T'])} rows ({len(add['T'])} from the loop)", flush=True)
    for form in ("balance", "fraction"):
        subprocess.run([sys.executable, str(HERE / "02_train.py"), form, name], check=True)
