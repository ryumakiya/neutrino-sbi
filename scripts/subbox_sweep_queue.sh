#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
if $PY scripts/pilot_subbox_sweep.py > runs/subbox_sweep.log 2>&1 && [ -f runs/subbox_nle/sweep.md ]; then
  { echo; cat runs/subbox_nle/sweep.md; } >> docs/worklog.md; cp runs/subbox_nle/sweep.json figures/subbox_sweep.json
else
  { echo; echo "### 小箱 NLE の設定比較(自動追記): 失敗。ログ runs/subbox_sweep.log"; } >> docs/worklog.md
fi
for f in docs/worklog.md scripts/pilot_subbox_sweep.py scripts/subbox_sweep_queue.sh figures/subbox_sweep.json; do git add $f 2>/dev/null; done
git commit -qm "Sub-box NLE (PCA compression): flow-setting sweep against criterion A; LIN diagnosis

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Rf9b4XUx1P36USHEcW4z4"
for k in 1 2 3 4; do git push -q && break; sleep $((5*k)); done
echo done > runs/subbox_nle/sweep.done
