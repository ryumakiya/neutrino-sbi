#!/bin/bash
# NLE with near-fiducial ZA sets added to training (B0 only until the nwLH P is complete).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while pgrep -f "run_nle.py --stats bk --compressor mlp --ncov" >/dev/null; do sleep 30; done   # let the previous run finish
for c in mlp moped; do
  $PY scripts/run_nle.py --stats bk --compressor $c --transform asinh --add-local 300 --mnu-min 0 --ntest-za 100 >> logs/nle_local_suite.log 2>&1
done
