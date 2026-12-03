#!/bin/bash
# Extra runs after the paper draft v5 (user, 12/04: "run any additional calculations worth running").
# Four CPU queues, 1 thread each:
#  q1: realistic (shifted) Planck prior centre, setup B and A: P+B, then B, then P  -> honest coverage
#  q2: ensemble size 1 and 3 (P+B, setup B)                                         -> effect of the ensemble
#  q3: SBC/TARP/HPD for the separately-compressed P+B (concat14), nwLH 200, no Planck -> calibration of the fix
#  q4: compressor validation split by realization (retrain P+B MLP), then setup B and A -> removes a stated limitation
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu"
T=wfixed_local300_asinh_planck
q1() { for ST in pkbk bk pk; do for PR in B A; do
         $PY scripts/resample_nle.py ${ST}_mlp_$T --prior $PR $X --shift-prior --suffix _shift >> logs/extra_shift_${PR}_$ST.log 2>&1
       done; done; }
q2() { for K in 1 3; do $PY scripts/resample_nle.py pkbk_mlp_$T --prior B $X --n-ens $K --suffix _ens$K >> logs/extra_ens$K.log 2>&1; done; }
q3() { $PY scripts/sbc_tarp_nle.py pkbk_concat14_$T --nstep 8000 --ntest 200 --device cpu >> logs/extra_sbc_concat14.log 2>&1; }
q4() { OMP_NUM_THREADS=2 $PY scripts/run_nle.py --stats pkbk --compressor mlp --transform asinh --add-local 300 --mnu-min 0 --ntest-za 100 \
         --fix-w --planck-prior data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz --za-t-only --val-by-real >> logs/extra_valreal_train.log 2>&1
       for PR in B A; do $PY scripts/resample_nle.py pkbk_mlp_${T}_valreal --prior $PR $X --suffix _stretch >> logs/extra_valreal_$PR.log 2>&1; done; }
q1 & q2 & q3 & q4 & wait
