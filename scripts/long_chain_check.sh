#!/bin/bash
# 10x longer chains (DE 20000 steps x 64 walkers; stretch 60000 steps x 32 walkers) for 2 test sims
# (P+B, setup B, Mnu_p realizations 300-301) to see which sigma(Mnu) the two samplers converge to.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
T=pkbk_mlp_wfixed_local300_asinh_planck
$PY scripts/resample_nle.py $T --prior B --device cuda --ntest 2 --sets Mnu_p --nwalk 64 --moves de --nstep 20000 --suffix _longDE >> logs/long_chain_check.log 2>&1
$PY scripts/resample_nle.py $T --prior B --device cuda --ntest 2 --sets Mnu_p --nwalk 32 --moves stretch --nstep 60000 --suffix _longST >> logs/long_chain_check.log 2>&1
