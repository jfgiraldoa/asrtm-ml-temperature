"""Step 4. Benchmark flow (never trained): PHREEQC vs the model inside the 1D transport loop, 40 steps, at the test
temperatures. Writes results/profiles_<model>.npz and errors_<model>.json (model = <formulation>_<data>).
Run: python 04_test_column.py <formulation> <data>      e.g. python 04_test_column.py hybrid base_loop2
"""
import json
import sys
from pathlib import Path

import numpy as np
import cases
from chemistry import ThermalEngesgaard
from surrogate import SurrogateEngine, load_model

HERE = Path(__file__).parent
cfg = json.loads((HERE / "config.json").read_text())
form, name = sys.argv[1], sys.argv[2]
tag = f"{form}_{name}"
temps = cfg["test_temperatures"]["interpolation"] + cfg["test_temperatures"]["extrapolation"]
fields = {"Ca": lambda s: s.concentrations["Ca"], "C": lambda s: s.concentrations["C"], "Mg": lambda s: s.concentrations["Mg"],
          "calcite": lambda s: s.calcite, "dolomite": lambda s: s.dolomite, "pH": lambda s: s.ph}
model = load_model(HERE / "results", form, name)
new = lambda T: ThermalEngesgaard(cells=cases.CELLS, database=cases.DATABASE, temperature=T)
out, table = {}, []
for i, T in enumerate(temps, 1):
    ref = new(T); x = cases.run_1d(ref)
    eng = SurrogateEngine(new(T), model, form); cases.run_1d(eng)
    err = {}
    for k, f in fields.items():
        a, b = f(ref.snapshot), f(eng.snapshot)
        out[f"phreeqc_{T}_{k}"], out[f"model_{T}_{k}"] = a, b
        err[k] = float(np.abs(a - b).max() / (a.max() - a.min()))
    ok = max(err[k] for k in ("Ca", "calcite", "dolomite", "pH")) <= 0.05
    table.append({"T": T, **err, "pass": ok})
    print(f"{tag}  T {T:5.1f}  " + "  ".join(f"{k} {v:6.1%}" for k, v in err.items()) + ("  pass" if ok else "  FAIL"), flush=True)
np.savez(HERE / "results" / f"profiles_{tag}.npz", x=x, **out)
(HERE / "results" / f"errors_{tag}.json").write_text(json.dumps(table, indent=1))
