#!/bin/bash
# Regenerate every paper figure from the saved results under runs/ (no computation besides summary statistics).
# Output: figures/<name>.{pdf,png,csv}
cd "$(dirname "$0")"
PY=${PY:-/home/ryu/miniconda3/envs/neutrino-sbi/bin/python}
set -e
$PY fig01_sbc_tarp.py
$PY fig03_sigma_mnu.py
$PY fig04_coverage.py
$PY fig05_cov_mnu.py
$PY fig07_nle_vs_gauss.py gauss_interp
$PY fig07_nle_vs_gauss.py gauss_fid
$PY fig08_compressors.py
$PY figA1_fisher_noise.py
$PY figB1_samplers.py
$PY fig06_prior.py
$PY fig_corner.py          # needs runs/corner/ (scripts/corner_runs.sh, corner_runs2.sh)
