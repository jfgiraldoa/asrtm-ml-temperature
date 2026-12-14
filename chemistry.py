"""PHREEQC chemistry with temperature, on top of the asrtm-phreeqc Engesgaard engine.

`ThermalEngesgaard` is `asrtm_dg.EngesgaardPhreeqcRM` with two additions:
  1. a temperature per cell (PhreeqcRM.SetTemperature), so PHREEQC corrects the solubilities (phreeqc.dat:
     analytic expression for calcite, van 't Hoff for dolomite);
  2. an Arrhenius factor in the two mechanisms of the dolomite rate. The engine's constants (log k25 = -3.19 and
     -7.53) are those of Palandri & Kharaka (2004) for sedimentary dolomite; the activation energies below were
     entered as those of the same source and must still be checked against the paper (open task). At 25 C the factor is 1 and the original engine is recovered.
Everything else (units, SetConcentrations, time stepping) is the parent class, not copied.
"""
import numpy as np
from asrtm_dg import EngesgaardPhreeqcRM
from asrtm_dg.native_output import call_quietly_unless_failed

COMPONENTS = ("Ca", "C", "Cl", "Mg")
EA_ACID, EA_NEUTRAL = 36100.0, 52200.0      # J/mol
R_GAS = 8.314462618


class ThermalEngesgaard(EngesgaardPhreeqcRM):
    def __init__(self, *, cells, database, temperature=25.0, **kw):
        self.temperature = np.broadcast_to(np.asarray(temperature, float), (cells,)).copy()      # C
        super().__init__(cells=cells, database=database, **kw)
        # the cells start from pore water equilibrated with calcite at their own temperature
        self._check(self._rm.SetTemperature(self.temperature), "set temperature")
        self._check(self._rm.RunCells(), "equilibrate initial chemistry at the cell temperature")
        self._snapshot = self._read_snapshot()

    def _initial_phreeqc_input(self):
        text = EngesgaardPhreeqcRM._initial_phreeqc_input()
        for log_k, ea in (("mech_a = (10^logK25)", EA_ACID), ("mech_b = (10^logK25)", EA_NEUTRAL)):
            if log_k not in text:
                raise RuntimeError("the rate expression of the parent engine changed; update chemistry.py")
            text = text.replace(log_k, f"{log_k} * EXP(-{ea}/{R_GAS} * (1/TK - 1/298.15))")
        return text

    def set_minerals(self, calcite, dolomite):
        """Overwrite the calcite and dolomite of every cell (mol per cell = mol/L water here)."""
        text = "".join(f"EQUILIBRIUM_PHASES_MODIFY {i}\n -component Calcite\n -moles {c:.12e}\n"
                       f"KINETICS_MODIFY {i}\n -component Dolomite\n -m {d:.12e}\n"
                       for i, (c, d) in enumerate(zip(np.asarray(calcite, float), np.asarray(dolomite, float))))
        self._check(self._rm.RunString(True, False, False, text + "END\n"), "set mineral amounts")

    def react(self, transported, *, time_step):
        flat = {c: np.asarray(transported[c], float).reshape(-1) for c in COMPONENTS}      # also takes (ny, nx)
        # PHREEQC warns when a cell without minerals receives exactly zero Ca or C (inlet cells); harmless
        step = super().react
        return call_quietly_unless_failed(lambda: step(flat, time_step=time_step))


class Recorder:
    """Wraps an engine and stores every chemistry call: state before (totals sent + minerals + T) and after."""

    def __init__(self, engine):
        self.engine, self.rows = engine, []
        self.boundary = engine.boundary

    @property
    def snapshot(self):
        return self.engine.snapshot

    def react(self, transported, *, time_step):
        before = self.engine.snapshot
        after = self.engine.react(transported, time_step=time_step)
        row = {f"in_{c}": np.asarray(transported[c], float).reshape(-1).copy() for c in COMPONENTS}
        row.update(in_calcite=before.calcite, in_dolomite=before.dolomite, T=self.engine.temperature.copy())
        row.update({f"out_{c}": after.concentrations[c] for c in COMPONENTS})
        row.update(out_calcite=after.calcite, out_dolomite=after.dolomite, out_pH=after.ph)
        self.rows.append(row)
        return after
