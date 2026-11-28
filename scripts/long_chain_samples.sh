#!/bin/bash
# Fig. B1 rerun with the samples kept: the same long chains as long_chain_check.sh / the 11/27 Metropolis run
# (P+B, setup B, Mnu_p realizations 300-301): Metropolis (GaussianMove, 32 x 40000), stretch (32 x 60000),
# DE (64 x 20000). Post-burn-in Mnu chains saved (thinned by 5) to chains_B_long*2_Mnu_p.npz.
# Low priority (nice 19), alongside the paper runs.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T=pkbk_mlp_wfixed_local300_asinh_planck
A="--prior B --device cuda --ntest 2 --sets Mnu_p --save-chain 5"
nice -n 19 $PY scripts/resample_nle.py $T $A --nwalk 32 --moves gauss --nstep 40000 --suffix _longGauss2 >> logs/long_chain_samples.log 2>&1
nice -n 19 $PY scripts/resample_nle.py $T $A --nwalk 32 --moves stretch --nstep 60000 --suffix _longST2 >> logs/long_chain_samples.log 2>&1
nice -n 19 $PY scripts/resample_nle.py $T $A --nwalk 64 --moves de --nstep 20000 --suffix _longDE2 >> logs/long_chain_samples.log 2>&1
