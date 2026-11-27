#!/bin/bash
# Paper run (setup B, emcee stretch 32x6000, 100 tests): P fiducial_ZA on the GPU, after the P+B run (pid 4176997) ends.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while kill -0 4176997 2>/dev/null; do sleep 60; done
$PY scripts/resample_nle.py pk_mlp_wfixed_local300_asinh_planck --prior B --nwalk 32 --moves stretch --nstep 6000 --ntest 100 --device cuda --sets fiducial_ZA --suffix _stretch_a >> logs/paper_stretch_pk_a.log 2>&1
