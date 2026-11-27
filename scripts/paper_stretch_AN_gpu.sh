#!/bin/bash
# Paper runs, item (a): fresh MCMC (32 walkers, 6000 steps, 100 tests per set) under prior A (Planck 5x5, Mnu free)
# and prior "none" (box only). Chains are extended until N/tau >= 50 (up to 48000 steps).
#  A    : emcee stretch (as setup B); probe 05:00: N/tau 51-65, no stuck walkers
#  none : mixed moves (DE 0.4, snooker 0.1, stretch 0.5) as item (b); probe 05:00 with stretch: N/tau 34-47
# GPU queue: waits for the P fiducial_ZA queue (the 07:25 bash queue, pid 4178829), then P+B A, P+B none.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while kill -0 4178829 2>/dev/null; do sleep 60; done
X="--nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --max-nstep 48000 --device cuda"
$PY scripts/resample_nle.py pkbk_mlp_wfixed_local300_asinh_planck --prior A --moves stretch $X --suffix _stretch >> logs/paper_stretch_A_pkbk.log 2>&1
$PY scripts/resample_nle.py pkbk_mlp_wfixed_local300_asinh_planck --prior none --moves mix $X --suffix _mix >> logs/paper_mix_none_pkbk.log 2>&1
