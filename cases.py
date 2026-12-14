"""The 1D column: transport by adaptdg (1D residual-minimisation DG, numpy/scipy), chemistry by any engine.

The engine can be PHREEQC (chemistry.ThermalEngesgaard) or the trained model (surrogate.SurrogateEngine): both have
`snapshot`, `react` and `boundary`, so the transport loop does not know which one it is calling.
"""
from pathlib import Path

import numpy as np

DATABASE = Path(__file__).parent / "database" / "phreeqc.dat"      # standard PHREEQC database
LENGTH, CELLS, DT, STEPS = 0.5, 100, 533.0, 40
VELOCITY, DIFFUSION = 9.380863039399625e-6, 6.28125e-8              # Engesgaard benchmark
COMPONENTS = ("Ca", "C", "Cl", "Mg")


def run_1d(engine, *, velocity=VELOCITY, diffusion=DIFFUSION, steps=STEPS, callback=None):
    """Run the column on a fixed uniform mesh (one transport cell per chemistry cell); `engine.snapshot` holds the
    final state. Returns the cell centres."""
    from adaptdg.loops.one_d import Adap1DRun, Adap1DSettings
    settings = Adap1DSettings(initial_cells=CELLS, first_step_solves=1, step_solves=1, coarsen_tol=-1.0,
                              penalty=8.0, positivity="mixing")             # no adaptivity
    run = Adap1DRun(engine, COMPONENTS, 0.0, LENGTH, CELLS, DT, diffusion, velocity, settings)
    for k in range(steps):
        info = run.step()
        if callback:
            callback(k + 1, steps, info)
    return 0.5 * (run.chem_edges[:-1] + run.chem_edges[1:])
