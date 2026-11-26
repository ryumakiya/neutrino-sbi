#!/bin/bash
# Paper runs (setup B, emcee stretch 32 walkers x 6000 steps), GPU queue: P+B (all sets), then P (fiducial_ZA, Mnu_p).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
A="--prior B --nwalk 32 --moves stretch --nstep 6000 --ntest 100 --suffix _stretch"
$PY scripts/resample_nle.py pkbk_mlp_wfixed_local300_asinh_planck $A --device cuda >> logs/paper_stretch_pkbk.log 2>&1
$PY scripts/resample_nle.py pk_mlp_wfixed_local300_asinh_planck $A --device cuda --sets fiducial_ZA Mnu_p --suffix _stretch_a >> logs/paper_stretch_pk_a.log 2>&1
