#!/bin/bash
# Second CPU queue, after item (b) (paper_sbc_cpu2.sh, pid 597287) and the retraining (items d-f):
# setup-B emcee stretch 32x6000, 100 tests per set, for the retrained P+B runs:
#  (e) MOPED, (d) nwLH 500 / 1000 (Mnu>0 sets: sigma and coverage), (f) VMIM, IMNN
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while kill -0 597287 2>/dev/null || pgrep -f "scripts/paper_retrain" >/dev/null; do sleep 60; done
R="--prior B --nwalk 32 --moves stretch --nstep 6000 --ntest 100 --device cpu --suffix _stretch"
$PY scripts/resample_nle.py pkbk_moped_wfixed_local300_asinh_planck $R >> logs/paper_stretch_moped.log 2>&1
for N in 500 1000; do
  $PY scripts/resample_nle.py pkbk_mlp_wfixed_local300_asinh_planck_nw$N $R --sets Mnu_p Mnu_pp Mnu_ppp >> logs/paper_stretch_nw$N.log 2>&1
done
for C in vmim imnn; do
  $PY scripts/resample_nle.py pkbk_${C}_wfixed_local300_asinh_planck $R >> logs/paper_stretch_$C.log 2>&1
done
