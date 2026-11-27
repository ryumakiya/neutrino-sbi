#!/bin/bash
# Items (d) and (e): retrain compressor + NLE ensemble for P+B with the paper settings (asinh, local300, Mnu>=0,
# w fixed, Planck prior in the run args), saving only the ZA test summaries t (sampling is done by resample_nle.py).
#  (d) learning curve: nwLH subsets of 500 and 1000 sims (same 200 test sims; 2000 = the existing paper run)
#  (e) MOPED compressor instead of the MLP compressor
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
A="--stats pkbk --transform asinh --add-local 300 --mnu-min 0 --ntest-za 100 --fix-w --planck-prior data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz --za-t-only"
for N in 500 1000; do
  $PY scripts/run_nle.py $A --compressor mlp --n-nwlh $N >> logs/paper_retrain_nw$N.log 2>&1
done
$PY scripts/run_nle.py $A --compressor moped >> logs/paper_retrain_moped.log 2>&1
