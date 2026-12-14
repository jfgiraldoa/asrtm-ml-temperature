#!/usr/bin/env bash
# The whole reference: data, baseline and reference models, column test, figures. About 12 min on a recent laptop.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python tests/test_chemistry.py
python 01_generate_data.py base                     # 198 PHREEQC runs
python 02_train.py increment base                   # baseline: predicts the change (drifts)
python 02_train.py balance base
python 02_train.py fraction base
python 03_retrain_in_loop.py                        # 2 x 66 runs, retrains balance and fraction
python 04_test_column.py increment base
python 04_test_column.py hybrid base
python 04_test_column.py hybrid base_loop2          # reference model
python 05_figures_and_checks.py hybrid_base_loop2 hybrid_base
# optional control, same PHREEQC budget without loop retraining (330 runs, about 15 min more):
#   python 01_generate_data.py control && python 02_train.py balance control && python 02_train.py fraction control
#   python 04_test_column.py hybrid control && python 05_figures_and_checks.py hybrid_base_loop2 hybrid_control
