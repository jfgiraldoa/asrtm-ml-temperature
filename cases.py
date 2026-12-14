"""Problem definitions and runs: transport by adaptdg through the asrtm-phreeqc coupling, chemistry by any engine.

The engine can be PHREEQC (chemistry.ThermalEngesgaard) or the trained model (surrogate.SurrogateEngine): both have
`snapshot`, `react` and `boundary`, so the transport code does not know which one it is calling.
  run_1d: Engesgaard column, adaptdg 1D residual-minimisation DG (numpy/scipy)
"""
from pathlib import Path

import numpy as np

DATABASE = Path(__file__).parent / "database" / "phreeqc.dat"      # standard PHREEQC database
LENGTH, CELLS, DT, STEPS = 0.5, 100, 533.0, 40
VELOCITY, DIFFUSION = 9.380863039399625e-6, 6.28125e-8        # Engesgaard benchmark


def run_1d(engine, *, velocity=VELOCITY, diffusion=DIFFUSION, steps=STEPS, callback=None):
    """Run the column; `engine.snapshot` holds the final state. Returns the cell centres."""
    from asrtm_dg import AdaptivitySettings1D, RunSettings1D, run_reactive_transport_1d
    from asrtm_dg.coupling_1d import chemistry_hooks_1d_from_engine
    hooks = chemistry_hooks_1d_from_engine(engine, components=("Ca", "C", "Cl", "Mg"))
    settings = RunSettings1D(lower=0.0, upper=LENGTH, chemistry_cells=CELLS, time_step=DT, steps=steps,
                             diffusion=diffusion, velocity=velocity, adaptivity=AdaptivitySettings1D.uniform(CELLS),
                             progress=callback)
    return run_reactive_transport_1d(settings, hooks).extra["chemistry_centres"]
