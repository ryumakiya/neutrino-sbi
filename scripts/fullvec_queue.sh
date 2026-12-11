#!/bin/bash
# Full-data-vector plan (12/11): stages run in order; after each, the summary is appended to docs/worklog.md and
# committed + pushed; a failed stage is logged and the queue continues. GPU jobs one at a time.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
LOG=runs/fullvec/queue.log; mkdir -p runs/fullvec
say() { echo "[$(date '+%m/%d %H:%M')] $*" | tee -a $LOG; }
stage() {  # name, command, summary.md, commit message, files...
  name=$1; cmd=$2; summ=$3; msg=$4; shift 4
  say "start $name"
  if bash -c "$cmd" >> runs/fullvec/${name}.log 2>&1 && [ -f "$summ" ]; then
    { echo; cat "$summ"; } >> docs/worklog.md; say "done $name"
  else
    { echo; echo "### $name(自動追記): 失敗。ログ runs/fullvec/${name}.log"; } >> docs/worklog.md; say "FAILED $name"
  fi
  for f in docs/worklog.md "$@"; do git add "$f" 2>/dev/null; done
  git commit -qm "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Rf9b4XUx1P36USHEcW4z4" >> $LOG 2>&1
  for k in 1 2 3 4; do git push -q >> $LOG 2>&1 && break; sleep $((5*k)); done
}
stage s1_nongauss "$PY scripts/fullvec_nongauss.py && cp runs/fullvec/nongauss.json figures/fullvec_nongauss.json" runs/fullvec/nongauss.md \
  "Full data vector: bin-by-bin non-Gaussianity, Mahalanobis vs Gaussian reference, principal components" \
  scripts/fullvec_nongauss.py scripts/fullvec_queue.sh figures/fullvec_nongauss.json figures/fullvec_nongauss_bins.png
stage s2_covdep "$PY scripts/fullvec_covdep.py && cp runs/fullvec/covdep.json figures/fullvec_covdep.json" runs/fullvec/covdep.md \
  "Full data vector: parameter dependence of the covariance (diagonal and Fisher directions, with halves)" \
  scripts/fullvec_covdep.py figures/fullvec_covdep.json figures/fullvec_covdep_diag.png
# later stages are appended by scripts/fullvec_queue2.sh (started when ready)
say "stages 1-2 finished"
