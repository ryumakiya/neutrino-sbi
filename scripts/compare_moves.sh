#!/bin/bash
# DE vs long stretch chains, setup B, 5 test sims per set, for P+B and B (GPU).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
for t in pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck; do
  $PY scripts/resample_nle.py $t --prior B --device cuda --ntest 5 --nwalk 64 --moves de --nstep 2000 --suffix _cmpDE >> logs/compare_moves.log 2>&1
  $PY scripts/resample_nle.py $t --prior B --device cuda --ntest 5 --nwalk 32 --moves stretch --nstep 6000 --suffix _cmpST >> logs/compare_moves.log 2>&1
done
