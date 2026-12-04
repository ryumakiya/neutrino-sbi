#!/bin/bash
# Remaining shifted-prior runs in parallel (12/05 05:10; the serial q1 of paper_extra.sh was stopped after it started
# B setup B, which continues as pid 2520749): B setup A, P setup B, P setup A.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu --shift-prior --suffix _shift"
T=wfixed_local300_asinh_planck
$PY scripts/resample_nle.py bk_mlp_$T --prior A $X >> logs/extra_shift_A_bk.log 2>&1 &
$PY scripts/resample_nle.py pk_mlp_$T --prior B $X >> logs/extra_shift_B_pk.log 2>&1 &
$PY scripts/resample_nle.py pk_mlp_$T --prior A $X >> logs/extra_shift_A_pk.log 2>&1 &
wait
