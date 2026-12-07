#!/bin/bash
# Answer key, second part (12/8): empirical-shape likelihood (--shape kde) vs the Gaussian with the same mean and
# covariance (--cov interp), 100 fixed-truth tests at 0.1 / 0.4 eV, P+B and B, under the shifted Planck prior
# (setup B, seed 9000+j as table 3b) and under no Planck prior (box; mixed moves, N/tau >= 50).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while [ ! -f runs/kde/kde.done ]; do sleep 60; done
C="--sets Mnu_p Mnu_ppp --ntest 100 --nwalk 32 --nstep 6000"
for t in pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck; do
 ( for sh in kde gauss; do
     $PY scripts/gauss_like_resample.py $t --prior B --shift-prior --suffix _shift --cov interp --shape $sh $C --out-dir runs/kde/$t > runs/kde/logs/Bshift_${sh}_$t.log 2>&1
     $PY scripts/gauss_like_resample.py $t --prior none --moves mix --min-n-over-tau 50 --cov interp --shape $sh $C --out-dir runs/kde/$t > runs/kde/logs/none_${sh}_$t.log 2>&1
   done ) &
done
wait; echo done > runs/kde/kde2.done
