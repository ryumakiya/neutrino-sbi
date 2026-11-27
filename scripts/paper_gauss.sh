#!/bin/bash
# Item (c): Gaussian-likelihood MCMC on the same compressed summaries (MLP mean emulator, constant fiducial covariance),
# setup B, emcee stretch 32x6000, 100 tests per set. Runs after the retraining queue (paper_retrain.sh): P+B, B, P.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f paper_retrain.sh >/dev/null; do sleep 60; done
for ST in pkbk bk pk; do
  $PY scripts/gauss_like_resample.py ${ST}_mlp_wfixed_local300_asinh_planck --emu mlp --prior B --nwalk 32 --nstep 6000 --ntest 100 >> logs/paper_gauss_${ST}.log 2>&1
done
