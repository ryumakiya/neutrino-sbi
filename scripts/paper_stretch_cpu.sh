#!/bin/bash
# Paper runs, CPU queue: waits for the DE B run (pid 3664720) to finish, then B (all sets), then P (Mnu_pp, Mnu_ppp).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
A="--prior B --nwalk 32 --moves stretch --nstep 6000 --ntest 100"
while kill -0 3664720 2>/dev/null; do sleep 60; done
$PY scripts/resample_nle.py bk_mlp_wfixed_local300_asinh_planck $A --device cpu --suffix _stretch >> logs/paper_stretch_bk.log 2>&1
$PY scripts/resample_nle.py pk_mlp_wfixed_local300_asinh_planck $A --device cpu --sets Mnu_pp Mnu_ppp --suffix _stretch_b >> logs/paper_stretch_pk_b.log 2>&1
