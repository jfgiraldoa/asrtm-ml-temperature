"""PHREEQC chemistry for the Engesgaard calcite-dolomite column, with temperature (PhreeqcRM).

`ThermalEngesgaard` keeps one PHREEQC cell per grid cell:
  - initial pore water equilibrated with calcite, dolomite as a kinetic mineral (rate of Palandri & Kharaka 2004);
  - inlet water with Mg and Cl, no Ca or C;
  - a temperature per cell (PhreeqcRM.SetTemperature): PHREEQC corrects the solubilities (phreeqc.dat: analytic
    expression for calcite, van 't Hoff for dolomite);
  - an Arrhenius factor on the two mechanisms of the dolomite rate. At 25 C the factor is 1. The activation energies
    below must still be checked against Palandri & Kharaka (2004) (open task).
Units: dissolved totals in mol/L of water; one litre of pore water per cell, so minerals are mol per litre of water.

Interface used by the transport loop (adaptdg) and by the ML model: `snapshot`, `react(transported, time_step=)`,
`boundary`. `Recorder` wraps an engine and stores every chemistry call (training data).
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

COMPONENTS = ("Ca", "C", "Cl", "Mg")          # transported totals
POROSITY = 0.32
INITIAL_CALCITE = 1.220005e-4                 # mol/L water
EA_ACID, EA_NEUTRAL = 36100.0, 52200.0        # J/mol, dolomite (to be checked)
R_GAS = 8.314462618

PHREEQC_INPUT = f"""
SOLUTION 0 inlet water
    temp 25
    pH 7 charge
    pe 4
    units mol/kgw
    Ca 1e-10
    C 1e-10
    Cl 0.002
    Mg 0.001

SOLUTION 10 initial pore water
    temp 25
    pH 7 charge
    pe 4
    units mol/kgw
    Ca 1.23e-4
    C 1.23e-4
    Cl 1e-12
    Mg 1e-12

RATES
    Dolomite
    -start
    10 logK25 = -3.19
    20 ny = 0.5
    30 mech_a = (10^logK25) * EXP(-{EA_ACID}/{R_GAS} * (1/TK - 1/298.15)) * ACT("H+")^ny
    40 logK25 = -7.53
    50 mech_b = (10^logK25) * EXP(-{EA_NEUTRAL}/{R_GAS} * (1/TK - 1/298.15))
    60 rate = mech_a + mech_b
    70 teta = 1
    80 eta = 1
    90 Area = 0.001
    100 rate = Area * rate * (1 - SR("Dolomite")^teta)^eta
    110 delta_moles = rate * TIME
    120 SAVE delta_moles
    -end

EQUILIBRIUM_PHASES 1
    Calcite 0 {INITIAL_CALCITE:.7e}

KINETICS 1
    Dolomite
        -m 0
        -m0 0
END
"""

SELECTED_OUTPUT = """
SELECTED_OUTPUT 1
    -reset false
    -high_precision true
USER_PUNCH 1
    -headings Calcite Dolomite pH SI_Calcite SI_Dolomite
    10 PUNCH EQUI("Calcite")
    20 PUNCH KIN("Dolomite")
    30 PUNCH -LA("H+")
    40 PUNCH SI("Calcite")
    50 PUNCH SI("Dolomite")
END
"""


def quietly(call):
    """Run a PhreeqcRM call with its C-level output hidden; show it only if the call fails."""
    sys.stdout.flush(); sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with tempfile.TemporaryFile() as capture:
        os.dup2(capture.fileno(), 1); os.dup2(capture.fileno(), 2)
        try:
            status = call()
        finally:
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])
        if isinstance(status, int) and status < 0:
            capture.seek(0)
            sys.stderr.write(capture.read().decode(errors="replace"))
    return status


class ThermalEngesgaard:
    def __init__(self, *, cells, database, temperature=25.0):
        from phreeqcrm import PhreeqcRM
        self.cells = cells
        self.temperature = np.broadcast_to(np.asarray(temperature, float), (cells,)).copy()      # C
        self._time = 0.0
        rm = self._rm = PhreeqcRM(cells, 1)
        self._check(rm.SetErrorHandlerMode(0), "set error handler")
        self._check(rm.SetScreenOn(False), "screen off")
        self._check(rm.LoadDatabase(str(database)), "load database")
        self._check(rm.SetUnitsSolution(2), "units mol/L")
        self._check(rm.SetUnitsPPassemblage(1), "mineral units")
        self._check(rm.SetUnitsKinetics(1), "kinetic units")
        self._check(rm.SetPorosity(np.full(cells, POROSITY)), "porosity")
        self._check(rm.SetSaturationUser(np.ones(cells)), "saturation")
        self._check(rm.SetRepresentativeVolume(np.full(cells, 1.0 / POROSITY)), "volume")   # 1 L water per cell
        rm.UseSolutionDensityVolume(False)
        self._check(rm.RunString(True, True, True, PHREEQC_INPUT), "chemistry definition")
        self._check(rm.RunString(True, False, False, SELECTED_OUTPUT), "selected output")
        self._check(rm.SetSelectedOutputOn(True), "selected output on")
        if rm.FindComponents() <= 0:
            raise RuntimeError(f"PHREEQC components: {rm.GetErrorString()}")
        self.components = tuple(str(c) for c in rm.GetComponents())
        ic = np.full(7 * cells, -1, dtype=np.int32)
        ic[:cells] = 10                     # SOLUTION 10
        ic[cells:2 * cells] = 1             # EQUILIBRIUM_PHASES 1
        ic[6 * cells:] = 1                  # KINETICS 1
        self._check(rm.InitialPhreeqc2Module(ic), "initial chemistry")
        self._check(rm.SetTimeStep(0.0), "zero step"); self._check(rm.SetTime(0.0), "time 0")
        self._check(rm.RunCells(), "equilibrate at 25 C")
        inlet = np.asarray(rm.InitialPhreeqc2Concentrations(np.array([0], dtype=np.int32)), float)
        self.boundary = {c: float(inlet[i]) for i, c in enumerate(self.components)}
        # the cells start from pore water equilibrated with calcite at their own temperature
        self._check(rm.SetTemperature(self.temperature), "set temperature")
        self._check(rm.RunCells(), "equilibrate at the cell temperature")
        self.snapshot = self._read()

    def react(self, transported, *, time_step):
        """Replace the transported totals, advance one step, return the new state."""
        state = self._totals()
        for c in COMPONENTS:
            v = np.asarray(transported[c], float).reshape(-1)
            if v.shape != (self.cells,) or not np.all(np.isfinite(v)) or np.any(v < 0):
                raise ValueError(f"bad transported values for {c}")
            state[self.components.index(c)] = v
        rm = self._rm
        self._check(rm.SetConcentrations(state.reshape(-1)), "set totals")
        self._check(rm.SetTimeStep(float(time_step)), "time step")
        self._time += float(time_step)
        self._check(rm.SetTime(self._time), "time")
        self._check(quietly(rm.RunCells), "run cells")     # PHREEQC warns when an inlet cell gets exactly zero Ca or C
        self.snapshot = self._read()
        return self.snapshot

    def set_minerals(self, calcite, dolomite):
        """Overwrite the calcite and dolomite of every cell (used to label the model's states with PHREEQC)."""
        text = "".join(f"EQUILIBRIUM_PHASES_MODIFY {i}\n -component Calcite\n -moles {c:.12e}\n"
                       f"KINETICS_MODIFY {i}\n -component Dolomite\n -m {d:.12e}\n"
                       for i, (c, d) in enumerate(zip(np.asarray(calcite, float), np.asarray(dolomite, float))))
        self._check(self._rm.RunString(True, False, False, text + "END\n"), "set minerals")

    def _totals(self):
        return np.asarray(self._rm.GetConcentrations(), float).reshape(len(self.components), self.cells).copy()

    def _read(self):
        tot = self._totals()
        rm = self._rm
        self._check(rm.SetCurrentSelectedOutputUserNumber(1), "select output")
        head = [str(h) for h in rm.GetSelectedOutputHeadings()]
        col = np.asarray(rm.GetSelectedOutput(), float).reshape(len(head), self.cells)
        out = {h: col[i].copy() for i, h in enumerate(head)}
        return SimpleNamespace(concentrations={c: tot[i].copy() for i, c in enumerate(self.components)},
                               calcite=out["Calcite"], dolomite=out["Dolomite"], ph=out["pH"],
                               saturation_index_calcite=out["SI_Calcite"], saturation_index_dolomite=out["SI_Dolomite"])

    def _check(self, status, what):
        if isinstance(status, int) and status < 0:
            raise RuntimeError(f"PhreeqcRM failed ({what}): {self._rm.GetErrorString()}")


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
