#!/bin/bash
# Split of paper_cmp_AB.sh after the SBC queue freed a CPU (11/29 13:55): VMIM and IMNN under setting B start now.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu --suffix _stretch"
for C in vmim imnn; do
  $PY scripts/resample_nle.py pkbk_${C}_wfixed_local300_asinh_planck --prior B $X >> logs/paper_stretch_B_$C.log 2>&1
done
