#!/bin/bash
# NLE with near-fiducial ZA sets + Planck 2018 prior (w fixed): P, B, P+B. Waits for PID 3401427 first.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python

for st in pkbk bk pk; do
  $PY scripts/run_nle.py --stats $st --compressor mlp --transform asinh --add-local 300 --mnu-min 0 --ntest-za 100 \
      --fix-w --planck-prior data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz >> logs/nle_planck_suite.log 2>&1
done
