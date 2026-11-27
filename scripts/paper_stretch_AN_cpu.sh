#!/bin/bash
# Paper runs, item (a), CPU queue (same settings as paper_stretch_AN_gpu.sh): waits for the setup-B P run
# (pid 390729), then B A, B none, P A, P none.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while kill -0 390729 2>/dev/null; do sleep 60; done
X="--nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --max-nstep 48000 --device cpu"
for ST in bk pk; do
  $PY scripts/resample_nle.py ${ST}_mlp_wfixed_local300_asinh_planck --prior A --moves stretch $X --suffix _stretch >> logs/paper_stretch_A_${ST}.log 2>&1
  $PY scripts/resample_nle.py ${ST}_mlp_wfixed_local300_asinh_planck --prior none --moves mix $X --suffix _mix >> logs/paper_mix_none_${ST}.log 2>&1
done
