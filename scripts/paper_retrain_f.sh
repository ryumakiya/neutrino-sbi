#!/bin/bash
# Item (f): VMIM and IMNN compressors for P+B with the paper settings (otherwise as paper_retrain.sh).
# Starts after paper_retrain.sh.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while pgrep -f "scripts/paper_retrain.sh" >/dev/null; do sleep 60; done
A="--stats pkbk --transform asinh --add-local 300 --mnu-min 0 --ntest-za 100 --fix-w --planck-prior data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz --za-t-only"
for C in vmim imnn; do
  $PY scripts/run_nle.py $A --compressor $C >> logs/paper_retrain_$C.log 2>&1
done
