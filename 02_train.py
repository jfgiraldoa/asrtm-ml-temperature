"""Step 2. Train one random forest and test it on held-out cells: R2 and parity data.

80/20 split by cell (no cell in both sets). Writes results/forest_<formulation>_<data>.npz, training_*.json, test_predictions_*.npz
Run: python 02_train.py <formulation> <data>      e.g. python 02_train.py balance base
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from surrogate import APPLY, COMPONENTS, FEATURES, NumpyForest, targets

HERE = Path(__file__).parent
cfg = json.loads((HERE / "config.json").read_text())
form, name = sys.argv[1], sys.argv[2]
tag = f"{form}_{name}"
d = np.load(HERE / "data" / f"{name}.npz")
d = {k: d[k] for k in d.files}
X = FEATURES[form](d["in_Ca"], d["in_C"], d["in_Cl"], d["in_Mg"], d["in_calcite"], d["in_dolomite"], d["T"])
Y = targets(d, form)
train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=cfg["seed"]).split(X, groups=d["run"] * 1000 + d["cell"]))
scaler = StandardScaler().fit(Y[train])
model = RandomForestRegressor(n_estimators=75, max_depth=20, min_samples_leaf=2, random_state=cfg["seed"], n_jobs=4)
print(f"{tag}: training on {len(train)} rows, testing on {len(test)}", flush=True)
t0 = time.time(); model.fit(X[train], scaler.transform(Y[train])); fit = time.time() - t0
(HERE / "results").mkdir(exist_ok=True)
path = HERE / "results" / f"forest_{tag}.npz"
NumpyForest.export(model, scaler, path)
pred = NumpyForest.load(path).predict(X[test])
assert np.allclose(pred, scaler.inverse_transform(model.predict(X[test])), rtol=0, atol=1e-9 * scaler.scale_.max())

# state after the step, PHREEQC vs forest, on the test cells
new = APPLY[form](pred, {c: d[f"in_{c}"][test] for c in COMPONENTS}, d["in_calcite"][test], d["in_dolomite"][test])
new["pH"] = pred[:, -1]
names = ("Ca", "C", "Mg", "calcite", "dolomite", "pH")
out = {"T": d["T"][test], **{f"phreeqc_{k}": d[f"out_{k}"][test] for k in names}, **{f"forest_{k}": new[k] for k in names}}
r2 = {k: round(float(r2_score(out[f"phreeqc_{k}"], out[f"forest_{k}"])), 5) for k in names}
np.savez(HERE / "results" / f"test_predictions_{tag}.npz", **out)
(HERE / "results" / f"training_{tag}.json").write_text(json.dumps({"rows_train": len(train), "rows_test": len(test), "fit_s": round(fit, 1), "R2_test": r2}, indent=1))
print(f"{tag}: fit {fit:.0f} s   test R2 " + "  ".join(f"{k} {v:.4f}" for k, v in r2.items()), flush=True)
