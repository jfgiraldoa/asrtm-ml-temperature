"""The trained model, usable in place of PHREEQC.

`SurrogateEngine` has the interface of the PHREEQC engine in chemistry.py (`snapshot`, `react`, `boundary`), so the transport code
receives it instead of `ThermalEngesgaard` and does not know which one it is calling. The forest is stored as plain arrays
and evaluated with numpy.

Formulations (what the forest predicts; everything else follows from stoichiometry where possible)
  increment: the change of Ca, C, Mg, calcite, dolomite over the step, and the pH. Baseline: drifts in the loop.
  balance:   Ca in solution after the step, dolomite formed, pH. Calcite, C and Mg by stoichiometry; mass is conserved.
  fraction:  fraction (0-1) of the Ca and C available after dolomite that ends as calcite, dolomite formed, pH.
  hybrid:    balance, plus calcite set to zero where the fraction forest says it is gone (reference model).
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

COMPONENTS = ("Ca", "C", "Cl", "Mg")
CHANGES = ("Ca", "C", "Mg", "calcite", "dolomite")


def make_features(ca, c, cl, mg, calcite, dolomite, temperature):
    """7 raw inputs + log10 of the 4 dissolved totals (the pH depends on log10 C; see the first project)."""
    raw = np.column_stack([ca, c, cl, mg, calcite, dolomite, temperature])
    return np.column_stack([raw, np.log10(np.clip(raw[:, :4], 1e-12, None))])


class NumpyForest:
    """A scikit-learn random forest as arrays; `predict` returns the values in physical units."""

    def __init__(self, arrays):
        self.a = {k: arrays[k] for k in ("feature", "threshold", "left", "right", "value", "roots")}

    @staticmethod
    def export(model, scaler, path):
        feature, threshold, left, right, value, roots, shift = [], [], [], [], [], [], 0
        for e in model.estimators_:
            t = e.tree_
            roots.append(shift); feature.append(t.feature); threshold.append(t.threshold)
            left.append(t.children_left + shift); right.append(t.children_right + shift)
            value.append(scaler.inverse_transform(t.value[:, :, 0])); shift += t.node_count
        np.savez(path, feature=np.concatenate(feature).astype(np.int32), threshold=np.concatenate(threshold),
                 left=np.concatenate(left).astype(np.int32), right=np.concatenate(right).astype(np.int32),
                 value=np.concatenate(value), roots=np.array(roots))

    @classmethod
    def load(cls, path):
        return cls(np.load(path))

    def predict(self, X):
        a, X = self.a, X.astype(np.float32)                      # scikit-learn compares in single precision
        node = np.tile(a["roots"], (len(X), 1))                  # (rows, trees)
        row = np.arange(len(X))[:, None]
        while True:
            f = a["feature"][node]
            inner = f >= 0
            if not inner.any():
                return a["value"][node].mean(axis=1)
            go_left = X[row, np.where(inner, f, 0)] <= a["threshold"][node]
            node = np.where(inner, np.where(go_left, a["left"][node], a["right"][node]), node)


def balance_features(*args):
    """As make_features, plus the Ca and C available to the aqueous phase (dissolved + calcite)."""
    X = make_features(*args)
    return np.column_stack([X, X[:, 0] + X[:, 4], X[:, 1] + X[:, 4]])


FEATURES = {"increment": make_features, "balance": balance_features, "fraction": balance_features}


def targets(d, formulation):
    if formulation == "increment":
        return np.column_stack([d[f"out_{k}"] - d[f"in_{k}"] for k in CHANGES] + [d["out_pH"]])
    g = d["out_dolomite"] - d["in_dolomite"]
    if formulation == "fraction":
        room = np.minimum(d["in_Ca"] + d["in_calcite"] - g, d["in_C"] + d["in_calcite"] - 2 * g)
        frac = np.where(room > 1e-12, d["out_calcite"] / np.maximum(room, 1e-12), 0.0)
        return np.column_stack([np.clip(frac, 0.0, 1.0), g, d["out_pH"]])
    return np.column_stack([d["out_Ca"], g, d["out_pH"]])


def apply_increment(p, tot, calcite, dolomite):
    before = {**tot, "calcite": calcite, "dolomite": dolomite}
    return {k: np.clip(before[k] + p[:, j], 0.0, None) for j, k in enumerate(CHANGES)}


def _dolomite(p, tot, calcite, dolomite):
    """Dolomite formed: cannot dissolve more than there is, nor take more Mg, Ca or C than available."""
    ca, c, mg = tot["Ca"], tot["C"], tot["Mg"]
    return np.clip(p[:, 1], -dolomite, np.minimum(np.minimum(mg, ca + calcite), 0.5 * (c + calcite)))


def _finish(b, g, tot, calcite, dolomite):
    """CaCO3 = Ca + C ; CaMg(CO3)2 = Ca + Mg + 2 C. b = calcite formed, g = dolomite formed (both signed)."""
    ca, c, mg = tot["Ca"], tot["C"], tot["Mg"]
    b = np.maximum(np.minimum(np.minimum(b, ca - g), c - 2 * g), -calcite)
    return {"Ca": ca - g - b, "C": c - 2 * g - b, "Mg": mg - g, "calcite": calcite + b, "dolomite": dolomite + g}


def apply_balance(p, tot, calcite, dolomite):
    g = _dolomite(p, tot, calcite, dolomite)
    return _finish(tot["Ca"] - g - np.clip(p[:, 0], 0.0, None), g, tot, calcite, dolomite)


def apply_fraction(p, tot, calcite, dolomite):
    g = _dolomite(p, tot, calcite, dolomite)
    room = np.clip(np.minimum(tot["Ca"] + calcite - g, tot["C"] + calcite - 2 * g), 0.0, None)
    return _finish(np.clip(p[:, 0], 0.0, 1.0) * room - calcite, g, tot, calcite, dolomite)


def apply_hybrid(p, tot, calcite, dolomite, gate=0.02):
    """p columns: Ca in solution, dolomite formed, calcite fraction, pH."""
    new = apply_balance(p[:, [0, 1, 3]], tot, calcite, dolomite)
    gone = p[:, 2] < gate
    if gone.any():
        b = np.where(gone, -calcite, new["calcite"] - calcite)
        new = _finish(b, new["dolomite"] - dolomite, tot, calcite, dolomite)
    return new


APPLY = {"increment": apply_increment, "balance": apply_balance, "fraction": apply_fraction, "hybrid": apply_hybrid}


class HybridForest:
    """Columns: Ca in solution, dolomite formed (balance forest), calcite fraction (fraction forest), pH (balance)."""

    def __init__(self, balance, fraction):
        self.balance, self.fraction = balance, fraction

    def predict(self, X):
        b = self.balance.predict(X)
        return np.column_stack([b[:, 0], b[:, 1], self.fraction.predict(X)[:, 0], b[:, 2]])


def load_model(results, formulation, data):
    """The forest(s) of a model: results/forest_<formulation>_<data>.npz (hybrid: the balance and fraction forests)."""
    if formulation == "hybrid":
        return HybridForest(NumpyForest.load(Path(results) / f"forest_balance_{data}.npz"),
                            NumpyForest.load(Path(results) / f"forest_fraction_{data}.npz"))
    return NumpyForest.load(Path(results) / f"forest_{formulation}_{data}.npz")


class SurrogateEngine:
    """Chemistry by the forest. `start` is the engine whose initial state and inlet water are used (PHREEQC, t = 0)."""

    def __init__(self, start, forest, formulation):
        self.forest, self.formulation = forest, formulation
        self.temperature, self.boundary, self.snapshot = start.temperature, start.boundary, start.snapshot

    def react(self, transported, *, time_step):
        tot = {c: np.asarray(transported[c], float).reshape(-1) for c in COMPONENTS}
        s = self.snapshot
        X = balance_features if self.formulation == "hybrid" else FEATURES[self.formulation]
        p = self.forest.predict(X(*(tot[c] for c in COMPONENTS), s.calcite, s.dolomite, self.temperature))
        new = APPLY[self.formulation](p, tot, s.calcite, s.dolomite)
        self.snapshot = SimpleNamespace(
            concentrations={"Ca": new["Ca"], "C": new["C"], "Cl": tot["Cl"].copy(), "Mg": new["Mg"]},
            calcite=new["calcite"], dolomite=new["dolomite"], ph=p[:, -1])
        return self.snapshot
