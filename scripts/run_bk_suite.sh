#!/bin/bash
# B0-only NLE runs while the nwLH P measurement finishes. Ncov limited to the fiducial files already downloaded.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
for args in "--compressor moped" "--compressor mlp" "--compressor moped --fix-w"; do
  $PY scripts/run_nle.py --stats bk $args --ncov 10500 >> logs/nle_bk_suite.log 2>&1
done
