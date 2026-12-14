# Machine-learned chemistry with temperature in a 1D reactive-transport column

A random forest learns what PHREEQC does in one time step and then takes PHREEQC's place inside a transport code.
Case: the Engesgaard calcite-dolomite column (Mg/Cl water dissolves calcite, dolomite forms and dissolves), from 5 to 90 C.

- Chemistry: PHREEQC through PhreeqcRM (`chemistry.py`), with a temperature per cell and an Arrhenius dolomite rate.
- Transport: `adaptdg` 1D (numpy/scipy), installed at a fixed version. Everything else is in this repository.
- This repository is the **reference**: it runs, its numbers are below, and it has known limits (end of this file).

## Install
```bash
conda env create -f environment.yml
conda activate ml-rtm-temperature
python tests/test_chemistry.py          # 4 checks of the chemistry, about 20 s
```

## Run
`./run_reference.sh` does everything (about 12 min on a recent laptop). Step by step:

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python 01_generate_data.py base` | 198 PHREEQC + transport runs (11 flows, one temperature per run, 5-90 C); stores every chemistry call (264k rows) | 4 min |
| 2 | `python 02_train.py <formulation> base` | trains one forest; R2 and parity data on 20 % of cells held out | 1 min each |
| 3 | `python 03_retrain_in_loop.py` | runs the model in the column; PHREEQC labels the states it visits; retrains (2 rounds) | 4 min |
| 4 | `python 04_test_column.py <formulation> <data>` | the benchmark flow (never trained), PHREEQC vs model, 40 steps, 7 temperatures | 1 min |
| 5 | `python 05_figures_and_checks.py <model> [<model> ...]` | figures F1-F4 and the checks beyond R2 | 30 s |

A model is named `<formulation>_<data>`, e.g. `hybrid_base_loop2` (the reference). Everything goes to `results/`.

## Files
| File | Content |
|---|---|
| `chemistry.py` | `ThermalEngesgaard` (PHREEQC with temperature), `Recorder` (stores every chemistry call) |
| `surrogate.py` | inputs of the model, the formulations, `SurrogateEngine` (the model with PHREEQC's interface) |
| `cases.py` | the 1D column: 0.5 m, 100 cells, dt 533 s, 40 steps |
| `config.json` | flows, data designs, test temperatures and the pass criterion (written before training) |
| `database/phreeqc.dat` | standard PHREEQC database |
| `reference/` | the numbers and figures this version gives; your run should reproduce them |

## What the model predicts (formulation)
This matters more than the algorithm. All four are in `surrogate.py`:
- `increment`: the change of each quantity. Baseline. Test R2 is 0.99, but in the column a cell at rest loses its calcite (drift).
- `balance`: Ca in solution, dolomite formed and pH; calcite, C and Mg by stoichiometry, so mass is conserved.
- `fraction`: the fraction of the available Ca and C that ends as calcite. Calcite can never exceed what the cell holds,
  but the calcite front lags behind PHREEQC and a Ca peak builds up behind it.
- `hybrid` (reference): balance, plus calcite set to zero where the fraction forest says it is gone.

## Reference results (`reference/`)
1. **Test cells, one step:** R2 0.9999 or higher for Ca, C, Mg, calcite, dolomite and pH.

![Parity plots](reference/F1_parity_hybrid_base_loop2.png)

*Figure 1. PHREEQC (x axis) against the model (y axis) for the state after one chemistry step, on the 20 % of cells
held out from training, 5-90 C. Colour: temperature. Black line: perfect agreement. R2 in each title.*

2. **In the column, benchmark flow (never used for training), 40 steps.** Max error divided by the range of the PHREEQC profile:

| T (C) | Ca | calcite | dolomite | pH |
|---|---|---|---|---|
| 17.5 | 0.9 % | 0.7 % | 2.3 % | 1.4 % |
| 25 | 0.6 % | 1.3 % | 1.1 % | 5.5 % |
| 32.5 | 1.4 % | 1.6 % | 0.8 % | 2.4 % |
| 47.5 | 2.4 % | 9.2 % | 3.4 % | 2.2 % |
| 62.5 | 1.4 % | 3.8 % | 2.4 % | 3.4 % |
| 77.5 | 1.5 % | 6.1 % | 1.8 % | 1.1 % |
| 100 (outside training) | 5.6 % | 24.3 % | 150.9 % | 11.5 % |

![Profiles](reference/F2_profiles_hybrid_base_loop2.png)

*Figure 2. Benchmark flow after 40 steps (0.5 m column, 100 cells) at 25, 47.5 and 77.5 C: Ca in solution, calcite,
dolomite (mol/L water) and pH along the column. Black: PHREEQC. Orange dashed: the model in place of PHREEQC inside
the transport loop.*

3. **Checks beyond R2** (`reference/checks_*.json`, mean over 17.5-77.5 C): calcite front shift 0.13 cells, Ca peak 0.30 %,
   L2 of Ca 0.45 %, Ca in the column within 0.08 %. The `increment` baseline fails at every temperature (calcite error up to 98 %).
4. **Retraining in the loop**: L2 of Ca 0.45 % vs 0.81 % without it (`hybrid_base`), and 0.76 % with plain training on
   the same number of PHREEQC runs (control in `run_reference.sh`).

Main message so far: a high R2 on single steps does not guarantee a good result inside the transport loop.

## Known limits (where to start)
- At 47.5 C, behind the calcite front, Ca is about 3 % low and calcite high by the same amount (F4).
- Outside 5-90 C the model fails (100 C is reported as extrapolation).
- One inlet water, one time step (dt is not an input), uniform temperature in each run.
- H and O are not transported (as in the parent engine), so the pH is not fully determined by the inputs.
- The dolomite activation energies (36.1 and 52.2 kJ/mol, `chemistry.py`) must be checked against Palandri & Kharaka (2004).
- Only random forests so far; a forest does not interpolate smoothly between temperatures.

## License
MIT (see LICENSE). `database/phreeqc.dat` is the standard database distributed with PHREEQC (USGS).
