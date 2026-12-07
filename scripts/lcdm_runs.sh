#!/bin/bash
# LCDM "quick version" (12/7): saved NLE ensembles / compressors, Mnu fixed to 0 and w = -1 in the inference
# (free: Om, Ob, h, ns, s8). Test data: fiducial_ZA realizations 300-399 (z axis). Priors: none (box; DE+stretch mix)
# and P5 = Planck 6x6 conditioned on Mnu = 0, mean shifted from the truth by a draw from that covariance (stretch).
# Likelihoods: NLE (GPU, two queues), Gaussian with constant 2LPT and constant ZA covariance (CPU). Outputs runs/lcdm/<tag>/.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
C="--sets fiducial_ZA --ntest 100 --nwalk 32 --nstep 6000 --min-n-over-tau 50 --save-flat --fix-mnu"
mkdir -p runs/lcdm/logs
nle() { $PY scripts/resample_nle.py $1 $C $2 --out-dir runs/lcdm/$1 > runs/lcdm/logs/nle_$1_$3.log 2>&1; }
gau() { $PY scripts/gauss_like_resample.py $1 $C $2 --out-dir runs/lcdm/$1 > runs/lcdm/logs/gauss_$1_$3.log 2>&1; }
T1=pkbk_mlp_wfixed_local300_asinh_planck; T2=bk_mlp_wfixed_local300_asinh_planck; T3=pk_mlp_wfixed_local300_asinh_planck
( for t in $T1 $T2 $T3; do nle $t "--prior none --moves mix" none; done; echo done > runs/lcdm/logs/nleA.done ) &
( for t in $T1 $T2 $T3; do nle $t "--prior P5 --shift-prior --suffix _shift --moves stretch" P5shift; done; echo done > runs/lcdm/logs/nleB.done ) &
( while pgrep -f covfull_runs.sh >/dev/null; do sleep 30; done
  for t in $T1 $T2 $T3; do for cv in fid za; do
    gau $t "--prior none --moves mix --cov $cv" none_$cv
    gau $t "--prior P5 --shift-prior --suffix _shift --cov $cv" P5shift_$cv
  done; done; echo done > runs/lcdm/logs/gauss.done ) &
wait
