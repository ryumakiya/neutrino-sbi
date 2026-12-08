#!/bin/bash
# After the sub-box re-measurement: run the sub-box NLE pilot, append the summary to the worklog, commit and push.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
while [ ! -f runs/subbox_all/measure.done ]; do sleep 60; done
if $PY scripts/pilot_subbox_nle.py > runs/subbox_nle_pilot.log 2>&1 && [ -f runs/subbox_nle/summary.md ]; then
  { echo; cat runs/subbox_nle/summary.md; } >> docs/worklog.md; cp runs/subbox_nle/result.json figures/subbox_nle.json
else
  { echo; echo "### 小箱での NLE の試験(自動追記): 失敗。ログ runs/subbox_nle_pilot.log"; } >> docs/worklog.md
fi
for f in docs/worklog.md scripts/pilot_subbox_nle.py scripts/subbox_nle_queue.sh figures/subbox_nle.json; do git add $f 2>/dev/null; done
git commit -qm "Sub-box NLE pilot: linear / PCA / MLP compressions, power check, shape judgement at the ZA points

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Rf9b4XUx1P36USHEcW4z4"
for k in 1 2 3 4; do git push -q && break; sleep $((5*k)); done
echo done > runs/subbox_nle/queue.done
