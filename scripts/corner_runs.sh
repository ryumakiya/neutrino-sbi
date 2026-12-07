#!/bin/bash
# Full-parameter posteriors for the corner plots (scripts/figures/fig_corner.py). No training: saved NLE ensembles and
# compressors; the Gaussian-likelihood mean MLP is refit with the fixed seed exactly as in gauss_like_resample.py.
# Test realizations 300-302 (z axis), true Mnu = 0.1 and 0.4 eV, priors A / B / none, likelihoods NLE, Gaussian with
# constant (fiducial 2LPT) covariance, Gaussian with Mnu-interpolated covariance. Outputs: runs/corner/<tag>/.
# Two queues: NLE on the GPU, Gaussian likelihood on the CPU.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
TAGS="pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck pk_mlp_wfixed_local300_asinh_planck"
COMMON="--sets Mnu_p Mnu_ppp --ntest 3 --nwalk 32 --nstep 6000 --min-n-over-tau 50 --save-flat"
mkdir -p runs/corner/logs
(
for t in $TAGS; do for pr in A none B; do
  mv=stretch; [ $pr = none ] && mv=mix
  $PY scripts/resample_nle.py $t --prior $pr --moves $mv $COMMON --out-dir runs/corner/$t > runs/corner/logs/nle_${t}_$pr.log 2>&1
done; done
echo done > runs/corner/logs/nle.done
) &
(
for t in $TAGS; do for pr in A none B; do
  mv=stretch; [ $pr = none ] && mv=mix
  for cv in fid interp; do
    $PY scripts/gauss_like_resample.py $t --prior $pr --moves $mv --cov $cv $COMMON --out-dir runs/corner/$t > runs/corner/logs/gauss_${cv}_${t}_$pr.log 2>&1
  done
done; done
echo done > runs/corner/logs/gauss.done
) &
wait
