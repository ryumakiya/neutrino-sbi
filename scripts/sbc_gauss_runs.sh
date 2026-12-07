#!/bin/bash
# Gaussian-likelihood SBC/TARP on the nwLH test sims (no Planck), same settings as the NLE SBC (sbc_tarp_nle.py).
cd "$(dirname "$0")/.."
PY=/home/ryu/miniconda3/envs/neutrino-sbi/bin/python
A="--nwalk 32 --nstep 8000 --ntest 200 --ndraw 1000 --moves mix --device cpu"
mkdir -p runs/diag_none
( $PY scripts/sbc_tarp_gauss.py pkbk_mlp_wfixed_local300_asinh_planck $A --cov interp > runs/diag_none/sbc_gauss_pkbk_interp.log 2>&1
  $PY scripts/sbc_tarp_gauss.py pkbk_mlp_wfixed_local300_asinh_planck $A --cov fid > runs/diag_none/sbc_gauss_pkbk_fid.log 2>&1 ) &
( $PY scripts/sbc_tarp_gauss.py bk_mlp_wfixed_local300_asinh_planck $A --cov interp > runs/diag_none/sbc_gauss_bk_interp.log 2>&1 ) &
wait; echo done > runs/diag_none/sbc.done
