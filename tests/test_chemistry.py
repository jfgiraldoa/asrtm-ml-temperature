"""Checks of the chemistry. Run: python tests/test_chemistry.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chemistry import COMPONENTS, ThermalEngesgaard
import cases

dt = 533.0
# 1. the coupled column at 25 and 62.5 C equals the stored reference (at 25 C it matches the ASRTM Engesgaard benchmark)
ref = np.load(Path(__file__).parent / "column_reference.npz")
worst = 0.0
for T in (25.0, 62.5):
    e = ThermalEngesgaard(cells=cases.CELLS, database=cases.DATABASE, temperature=T)
    x = cases.run_1d(e); s = e.snapshot
    got = {**s.concentrations, "calcite": s.calcite, "dolomite": s.dolomite, "pH": s.ph}
    for k in ("Ca", "C", "Cl", "Mg", "calcite", "dolomite", "pH"):
        r = ref[f"{T}_{k}"]
        worst = max(worst, np.abs(got[k] - r).max() / np.abs(r).max())
print(f"1. column at 25 and 62.5 C equals the stored reference: max relative difference {worst:.1e}")
assert worst < 1e-8

T = np.array([5.0, 25, 45, 65, 85])
mixed = ThermalEngesgaard(cells=5, database=cases.DATABASE, temperature=T)
single = [ThermalEngesgaard(cells=1, database=cases.DATABASE, temperature=t) for t in T]
tot0 = {"Ca": 1.0e-4, "C": 1.0e-4, "Cl": 1.0e-3, "Mg": 5.0e-4}
for _ in range(3):
    m = mixed.react({c: np.full(5, v) for c, v in tot0.items()}, time_step=dt)
    s = [e.react({c: np.full(1, v) for c, v in tot0.items()}, time_step=dt) for e in single]
d = max(np.abs(m.dolomite - [k.dolomite[0] for k in s]).max() / m.dolomite.max(), np.abs(m.calcite - [k.calcite[0] for k in s]).max() / m.calcite.max())
print(f"2. cells at different T in one engine = separate engines: {d:.1e}")
assert d < 1e-8
print("3. response to temperature (same totals, 3 steps)")
for i, t in enumerate(T):
    print(f"   {t:4.0f} C  Ca {m.concentrations['Ca'][i]:.3e}  calcite {m.calcite[i]:.3e}  dolomite {m.dolomite[i]:.3e}  pH {m.ph[i]:.2f}  SI_cal {m.saturation_index_calcite[i]:+.1e}")
print("   (dolomite is not monotonic in T: where calcite is exhausted the water is no longer supersaturated)")

# 4. the rate itself, against the formula evaluated by hand with the pH and SI returned by PHREEQC (1 s step)
e = ThermalEngesgaard(cells=5, database=cases.DATABASE, temperature=T)
tot = {"Ca": np.full(5, 1.2e-4), "C": np.full(5, 1.2e-4), "Cl": np.full(5, 2e-3), "Mg": np.full(5, 1e-3)}
e.react(tot, time_step=1.0)                                             # first call: equilibrate with calcite
keep = {c: e.snapshot.concentrations[c].copy() for c in COMPONENTS}
before = e.snapshot.dolomite.copy()
r = e.react(keep, time_step=1.0)                                        # second call: only the kinetics act
grown = r.dolomite - before
TK = T + 273.15
arr = lambda ea: np.exp(-ea / 8.314462618 * (1 / TK - 1 / 298.15))
k = 10**-3.19 * arr(36100) * np.sqrt(10**-r.ph) + 10**-7.53 * arr(52200)
hand = -0.001 * k * (1 - 10**r.saturation_index_dolomite)
err = np.abs(grown / hand - 1).max()
print("4. dolomite rate, PHREEQC / hand formula:", np.round(grown / hand, 6), "\n   SI dolomite", np.round(r.saturation_index_dolomite, 2), " moles in 1 s", hand)
assert err < 1e-3
