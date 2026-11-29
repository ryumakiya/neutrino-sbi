#!/bin/bash
# Compressor comparison under both priors (coordinator request 11/29 10:50, after the setting-A compression finding):
# P+B NLE, emcee stretch 32x6000 (extended to N/tau >= 50), 100 tests per set.
#   MOPED setting A -> VMIM setting B -> IMNN setting B -> VMIM setting A -> IMNN setting A
# (replaces the VMIM/IMNN part of paper_cpu2_next.sh, whose shell was stopped after it had started nwLH-1000)
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu --suffix _stretch"
$PY scripts/resample_nle.py pkbk_moped_wfixed_local300_asinh_planck --prior A $X >> logs/paper_stretch_A_moped.log 2>&1
for PR in B A; do for C in vmim imnn; do
  $PY scripts/resample_nle.py pkbk_${C}_wfixed_local300_asinh_planck --prior $PR $X >> logs/paper_stretch_${PR}_$C.log 2>&1
done; done
