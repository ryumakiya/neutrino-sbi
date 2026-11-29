#!/bin/bash
# P and B compressed separately and concatenated (14 summaries; and re-compressed to 7), NLE retrained, then
# setup A and setup B on the four fixed-truth sets (stretch 32x6000, extended to N/tau >= 50, 100 tests per set).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu --suffix _stretch"
$PY scripts/run_nle_concat.py >> logs/paper_concat14.log 2>&1
$PY scripts/run_nle_concat.py --recompress 7 >> logs/paper_concat7.log 2>&1
for K in 14 7; do for PR in A B; do
  $PY scripts/resample_nle.py pkbk_concat${K}_wfixed_local300_asinh_planck --prior $PR $X >> logs/paper_stretch_${PR}_concat$K.log 2>&1
done; done
