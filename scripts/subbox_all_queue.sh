#!/bin/bash
# Re-measure P0, P2, B0 in the full box and 8 sub-boxes (500 Mpc/h), all 3 axes: ZA sets 0-499, nwLH 0-1999.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
for s in fiducial_ZA Mnu_p Mnu_pp Mnu_ppp; do $PY scripts/subbox_measure_all.py $s 0 499 >> runs/subbox_all/measure.log 2>&1; done
$PY scripts/subbox_measure_all.py latin_hypercube_nwLH 0 1999 >> runs/subbox_all/measure.log 2>&1
echo done > runs/subbox_all/measure.done
