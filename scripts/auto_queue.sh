#!/bin/bash
# Self-running queue (12/8): one GPU job at a time; after each stage the summary is appended to docs/worklog.md and
# committed + pushed; a failing stage is logged and the queue continues. Does NOT start the production retraining
# (see docs/next_steps.md).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 LANG=C.UTF-8
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
LOG=runs/auto_queue.log; mkdir -p runs
say() { echo "[$(date '+%m/%d %H:%M')] $*" | tee -a $LOG; }
commit() {  # $1 = message, rest = files
  msg=$1; shift
  for f in "$@"; do git add "$f" 2>/dev/null; done
  git add docs/worklog.md && git commit -qm "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Rf9b4XUx1P36USHEcW4z4" >>$LOG 2>&1
  for k in 1 2 3 4; do git push -q >>$LOG 2>&1 && break; sleep $((5*k)); done
}
stage() {  # $1 = name, $2 = command, $3 = summary.md, $4 = commit message, rest = files to commit
  name=$1; cmd=$2; summ=$3; msg=$4; shift 4
  say "start $name"
  if bash -c "$cmd" >> runs/auto_queue_${name}.log 2>&1 && [ -f "$summ" ]; then
    { echo; cat "$summ"; } >> docs/worklog.md; say "done $name"
  else
    { echo; echo "### $name(自動追記): 失敗。ログ runs/auto_queue_${name}.log"; } >> docs/worklog.md; say "FAILED $name"
  fi
  commit "$msg" "$@"
}
# stage 0: wait for the running sub-box measurement (GPU)
while pgrep -f subbox_measure.py >/dev/null; do sleep 30; done
# the measurement must cover realizations 0-499 of all 4 sets; otherwise (e.g. it was interrupted) measure again
if ! $PY -c "import numpy as np,sys; sys.exit(0 if all(len(np.load(f'runs/subbox/{c}.npz')['full'])==500 for c in ['fiducial_ZA','Mnu_p','Mnu_pp','Mnu_ppp']) else 1)" 2>/dev/null; then
  say "sub-box measurement incomplete -> measuring again (0-499)"; $PY scripts/subbox_measure.py 0 499 >> runs/auto_queue_subbox_measure.log 2>&1
fi
stage subbox_analysis "$PY scripts/subbox_analysis.py" runs/subbox/summary.md \
  "Sub-box feasibility (8 x 500 Mpc/h): correlations, skewness vs volume, timing" scripts/subbox_measure.py scripts/subbox_analysis.py
cp runs/subbox/summary.json figures/subbox_summary.json 2>/dev/null; git add figures/subbox_summary.json 2>/dev/null
for s in pkbk bk; do
  stage shape2_$s "$PY scripts/pilot_shape2.py $s && cp runs/shape2/$s/result.json figures/shape2_$s.json" runs/shape2/$s/summary.md \
    "Shape learning round 2 ($s): Mnu-conditioned flows, Student-t base, wide-tail splines, sinh-arcsinh; judged on 3,000 held-out 2LPT sims" \
    scripts/pilot_shape2.py scripts/auto_queue.sh figures/shape2_$s.json
done
say "queue finished"
