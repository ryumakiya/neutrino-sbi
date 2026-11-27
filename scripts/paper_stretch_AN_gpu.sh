#!/bin/bash
# Paper runs, item (a): fresh emcee-stretch MCMC (32x6000, 100 tests per set) under prior A (Planck 5x5, Mnu free)
# and prior "none" (box only). GPU queue: waits for the P fiducial_ZA queue (the 07:25 bash queue, pid 4178829), then P+B A, P+B none.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while kill -0 4178829 2>/dev/null; do sleep 60; done
for PR in A none; do
  $PY scripts/resample_nle.py pkbk_mlp_wfixed_local300_asinh_planck --prior $PR --nwalk 32 --moves stretch --nstep 6000 --ntest 100 --device cuda --suffix _stretch >> logs/paper_stretch_${PR}_pkbk.log 2>&1
done
