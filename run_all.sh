#!/usr/bin/env bash
# Reproduces every experiment (5 or 10 seeds) and every figure. About 8 hours on one CPU core.
# Experiments 7, 9 and 10 need data/SP500.csv and data/VIXCLS.csv (see data/README.md).
set -e
rm -f results_*.csv points_exp6.csv
python3 exp12.py 0 10
python3 exp34.py 0 10
python3 exp5.py 0 5
python3 exp6.py 0 5
python3 exp7.py 0 5
python3 exp8.py 0 5
python3 exp9.py 0 5
python3 exp10.py 0 5
python3 exp11.py 0 5
for f in fig12 fig34 fig56 fig7 fig8 fig9 fig10; do python3 $f.py; done
