#!/bin/bash
# Likelihood with the simulations' empirical shape (gauss_like_resample.py --cov interp --shape kde) vs the Gaussian
# with the same mean and covariance. (1) no-Planck corner cases (P+B, B; 0.1 / 0.4 eV; realizations 300-302),
# (2) fixed-truth coverage under setup B (centred, as table 6), 100 tests, 0.1 and 0.4 eV. Starts after the Gaussian SBC.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while [ ! -f runs/diag_none/sbc.done ]; do sleep 60; done
mkdir -p runs/kde/logs
for t in pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck; do
  $PY scripts/gauss_like_resample.py $t --prior none --moves mix --cov interp --shape kde --sets Mnu_p Mnu_ppp --ntest 3 \
      --nwalk 32 --nstep 6000 --min-n-over-tau 50 --save-flat --out-dir runs/corner/$t > runs/kde/logs/none_$t.log 2>&1
done
for t in pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck; do
  $PY scripts/gauss_like_resample.py $t --prior B --cov interp --shape kde --sets Mnu_p Mnu_ppp --ntest 100 \
      --nwalk 32 --nstep 6000 --out-dir runs/kde/$t > runs/kde/logs/B_$t.log 2>&1 &
done
wait; echo done > runs/kde/kde.done
