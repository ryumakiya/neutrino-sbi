#!/bin/bash
# Gaussian likelihood with the all-parameter covariance model (scripts/cov_theta.py; gauss_like_resample.py --cov full)
# on the corner-plot cases: P+B and B, Mnu 0.1 / 0.4 eV, realizations 300-302. Priors: none (first), B shifted, B4.
# Variants: derivatives from all realizations / half 1 / half 2; offsets clamped to +-1 derivative step.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
COMMON="--sets Mnu_p Mnu_ppp --ntest 3 --nwalk 32 --nstep 6000 --min-n-over-tau 50 --save-flat --cov full"
run() { # tag prior extra-args name
  $PY scripts/gauss_like_resample.py $1 $COMMON $3 --out-dir runs/corner/$1 > runs/corner/logs/gfull_$1_$2_$4.log 2>&1; }
for t in pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck; do
  ( for v in "all:" "h1:--dlogc dlogC_half1" "h2:--dlogc dlogC_half2" "clip1:--clip-steps 1"; do
      run $t none "--prior none --moves mix ${v#*:}" ${v%%:*}; done
    run $t Bshift "--prior B --shift-prior --suffix _shift" all
    run $t B4 "--prior B4 --moves mix" all
    run $t Bshift "--prior B --shift-prior --suffix _shift --clip-steps 1" clip1
    run $t B4 "--prior B4 --moves mix --clip-steps 1" clip1 ) &
done
wait
echo done > runs/corner/logs/gfull.done
