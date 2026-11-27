#!/bin/bash
# Item (b): SBC / TARP / HPD coverage on the 200 held-out nwLH sims, no Planck prior, 7 parameters free (w too),
# emcee 32 walkers, mixed moves (DE 0.4, DE snooker 0.1, stretch 0.5), 8000 steps, extended to N/tau>=50 (uniform
# start in the box). Extra CPU queue (1 thread): P+B, B, P.
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ST in pkbk bk pk; do
  $PY scripts/sbc_tarp_nle.py ${ST}_mlp_wfixed_local300_asinh_planck --nstep 8000 --ntest 200 --device cpu >> logs/paper_sbc_${ST}.log 2>&1
done
