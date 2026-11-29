#!/bin/bash
# Split of paper_cmp_AB.sh: after MOPED setting A (pid 1782638), VMIM and IMNN under setting A.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while kill -0 1782638 2>/dev/null; do sleep 60; done
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu --suffix _stretch"
for C in vmim imnn; do
  $PY scripts/resample_nle.py pkbk_${C}_wfixed_local300_asinh_planck --prior A $X >> logs/paper_stretch_A_$C.log 2>&1
done
