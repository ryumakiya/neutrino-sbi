#!/bin/bash
# Keep measuring nwLH P0/P2 (3 axes) and B0 (z axis) as catalogues arrive.
# Each pass skips finished / missing / incomplete catalogues; repeat every 10 min until all done.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
S=/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH
while true; do
  $PY scripts/measure_stats.py latin_hypercube_nwLH 0 1999 --axes 0 1 2 >> logs/nwLH_pk.log 2>&1
  $PY scripts/measure_bk.py latin_hypercube_nwLH 0 1999 --axis 2 >> logs/nwLH_bk.log 2>&1
  npk=$(ls $S/*.npz 2>/dev/null | wc -l); nbk=$(ls $S/bk_ax2/*.npz 2>/dev/null | wc -l)
  echo "$(date '+%F %T') pk=$npk bk=$nbk" >> logs/nwLH_progress.log
  [ "$npk" -ge 2000 ] && [ "$nbk" -ge 2000 ] && break
  sleep 600
done
