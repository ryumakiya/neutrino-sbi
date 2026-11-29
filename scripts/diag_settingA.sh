#!/bin/bash
# Why is the setting-A NLE posterior wider than the setting-A Fisher forecast? (coordinator request 11/29 10:20)
#  (2) Gaussian likelihood (Mnu-interpolated covariance) under prior A on the same t, 30 tests, Mnu_p and Mnu_ppp
#  (3) full posterior samples (all parameters) for 8 tests at Mnu_ppp, prior A and prior B, to compare correlations
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T=pkbk_mlp_wfixed_local300_asinh_planck
$PY scripts/gauss_like_resample.py $T --emu mlp --cov interp --prior A --nwalk 32 --nstep 6000 --ntest 30 --min-n-over-tau 50 --sets Mnu_p Mnu_ppp --suffix _diagA >> logs/diag_settingA.log 2>&1
for PR in A B; do
  $PY scripts/resample_nle.py $T --prior $PR --moves stretch --nwalk 32 --nstep 6000 --ntest 8 --min-n-over-tau 50 --device cpu --sets Mnu_ppp --save-flat --suffix _diagflat >> logs/diag_settingA.log 2>&1
done
