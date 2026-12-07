#!/bin/bash
# Corner plots, second plan (12/7): the priors used in the paper figure.
#  B + --shift-prior : Planck 6x6 (incl. Mnu), mean shifted from the truth by a draw from the Planck covariance
#                      (seed 9000 + test index, the same draw for NLE and both Gaussian likelihoods; as in table 3b)
#  B4                : Planck marginalised to (Om, Ob, h, ns), centred on the truth; s8 and Mnu box only
# P+B and B, true Mnu 0.1 / 0.4 eV, test realizations 300-302 (z axis). No training. Outputs: runs/corner/<tag>/.
# B4 uses the mixed DE + stretch moves (broad s8-Mnu posterior, as in the no-Planck runs).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
TAGS="pkbk_mlp_wfixed_local300_asinh_planck bk_mlp_wfixed_local300_asinh_planck"
COMMON="--sets Mnu_p Mnu_ppp --ntest 3 --nwalk 32 --nstep 6000 --min-n-over-tau 50 --save-flat"
(
for t in $TAGS; do for cv in fid interp; do
  $PY scripts/gauss_like_resample.py $t --prior B --shift-prior --suffix _shift --cov $cv $COMMON --out-dir runs/corner/$t > runs/corner/logs/gauss_${cv}_${t}_Bshift.log 2>&1
  $PY scripts/gauss_like_resample.py $t --prior B4 --moves mix --cov $cv $COMMON --out-dir runs/corner/$t > runs/corner/logs/gauss_${cv}_${t}_B4.log 2>&1
done; done
echo done > runs/corner/logs/gauss2.done
) &
(
while kill -0 577121 2>/dev/null; do sleep 20; done      # NLE B (no shift) for B from the first queue
for t in $TAGS; do
  $PY scripts/resample_nle.py $t --prior B --shift-prior --suffix _shift --moves stretch $COMMON --out-dir runs/corner/$t > runs/corner/logs/nle_${t}_Bshift.log 2>&1
  $PY scripts/resample_nle.py $t --prior B4 --moves mix $COMMON --out-dir runs/corner/$t > runs/corner/logs/nle_${t}_B4.log 2>&1
done
echo done > runs/corner/logs/nle2.done
) &
wait
