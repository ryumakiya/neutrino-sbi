#!/bin/bash
# P0/P2 (3 axes) for nwLH as catalogues arrive; runs independently of the slow B0 loop.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
S=/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH
while true; do
  $PY scripts/measure_stats.py latin_hypercube_nwLH 0 1999 --axes 0 1 2 >> logs/nwLH_pk.log 2>&1
  n=$(ls $S/*.npz 2>/dev/null | wc -l); echo "$(date '+%F %T') pk=$n" >> logs/nwLH_pk_progress.log
  [ "$n" -ge 2000 ] && break
  sleep 600
done
