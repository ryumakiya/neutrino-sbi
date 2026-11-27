#!/bin/bash
# Item (c) follow-up: Gaussian likelihood with (i) constant covariance from fiducial_ZA (ZA ICs, realizations 400-499)
# and (ii) covariance interpolated in Mnu between the four ZA sets (with the ln|C| term). Setup B, emcee stretch 32x6000
# as the NLE runs (chains extended to N/tau >= 50), 100 tests per set. Order B, P+B, P.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ST in bk pkbk pk; do for CV in za interp; do
  $PY scripts/gauss_like_resample.py ${ST}_mlp_wfixed_local300_asinh_planck --emu mlp --cov $CV --prior B --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 >> logs/paper_gauss_cov${CV}_${ST}.log 2>&1
done; done
