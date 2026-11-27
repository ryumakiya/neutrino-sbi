#!/bin/bash
# Paper runs, item (a), CPU queue: waits for the setup-B P run (pid 390729), then B A, B none, P A, P none.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while kill -0 390729 2>/dev/null; do sleep 60; done
for ST in bk pk; do for PR in A none; do
  $PY scripts/resample_nle.py ${ST}_mlp_wfixed_local300_asinh_planck --prior $PR --nwalk 32 --moves stretch --nstep 6000 --ntest 100 --device cpu --suffix _stretch >> logs/paper_stretch_${PR}_${ST}.log 2>&1
done; done
