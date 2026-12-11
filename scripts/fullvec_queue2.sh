#!/bin/bash
# Stages 3-4 (GPU, one at a time): full-vector Gaussian likelihood with the local emulator under the shifted Planck
# prior; covariance constant / Mnu-dependent / all-parameter, with and without ln|C|; precision check from halves.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
LOG=runs/fullvec/queue.log
say() { echo "[$(date '+%m/%d %H:%M')] $*" | tee -a $LOG; }
commit() {
  $PY scripts/fullvec_summary.py > /dev/null 2>&1
  { echo; echo "#### 途中経過 $(date '+%m/%d %H:%M'): $1"; cat runs/fullvec/gauss_summary.md; } >> docs/worklog.md
  for f in docs/worklog.md scripts/fullvec_gauss.py scripts/fullvec_summary.py scripts/fullvec_queue2.sh; do git add $f 2>/dev/null; done
  cp runs/fullvec/gauss_*.json figures/ 2>/dev/null; git add figures/gauss_local_*.json 2>/dev/null
  git commit -qm "Full-vector Gaussian likelihood: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Rf9b4XUx1P36USHEcW4z4" >> $LOG 2>&1
  for k in 1 2 3 4; do git push -q >> $LOG 2>&1 && break; sleep $((5*k)); done
}
run() { say "start $1"; if $PY scripts/fullvec_gauss.py $2 >> runs/fullvec/$1.log 2>&1; then say "done $1"; else say "FAILED $1"; fi; commit "$1"; }
C="--prior B --ntest 50 --nstep 4000"
run s3_const "--cov const $C"
run s3_mnu "--cov mnu $C"
run s3_full "--cov full $C"
run s4_mnu_nologdet "--cov mnu --no-logdet $C"
run s4_full_nologdet "--cov full --no-logdet $C"
run s3_prec_mnu_half1 "--cov mnu --half 1 --prior B --ntest 25 --nstep 4000"
run s3_prec_mnu_half2 "--cov mnu --half 2 --prior B --ntest 25 --nstep 4000"
say "stages 3-4 finished"
