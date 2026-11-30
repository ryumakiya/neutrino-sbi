#!/bin/bash
# Re-plan of paper_concat.sh (11/30 09:05) to give the concatenation test priority: VMIM setting A (pid 2376884) and
# IMNN setting B (pid 2472074) were paused with SIGSTOP; they are resumed (SIGCONT) when both queues below are done.
#   queue 1: (concat14 A, already running as pid 2455894) -> concat7 A
#   queue 2: concat14 B -> concat7 B
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
X="--moves stretch --nwalk 32 --nstep 6000 --ntest 100 --min-n-over-tau 50 --device cpu --suffix _stretch"
q1() { while kill -0 2455894 2>/dev/null; do sleep 60; done
       $PY scripts/resample_nle.py pkbk_concat7_wfixed_local300_asinh_planck --prior A $X >> logs/paper_stretch_A_concat7.log 2>&1; }
q2() { for K in 14 7; do $PY scripts/resample_nle.py pkbk_concat${K}_wfixed_local300_asinh_planck --prior B $X >> logs/paper_stretch_B_concat$K.log 2>&1; done; }
q1 & q2 & wait
kill -CONT 2376884 2472074 2>/dev/null
