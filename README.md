# neutrino-sbi

Constraining the sum of neutrino masses (Σmν) from galaxy-survey-like data with
simulation-based inference on the Quijote simulations.

## Goal

1. Measure, from Quijote halo catalogues in **redshift space**, the power-spectrum
   monopole and quadrupole (P0, P2) and the bispectrum monopole (B0).
2. Compress the summary statistics (e.g. score/MOPED-type or learned compression).
3. Estimate the posterior of Σmν with **neural likelihood estimation (NLE)** using
   normalizing flows.
4. Compare the resulting constraint with the Fisher forecasts of Hahn et al. 2020
   (arXiv:1909.11107, Table 2, k_max = 0.5 h/Mpc, 1 (Gpc/h)^3, no priors):
   σ(Mν) = 0.294 eV (P0+P2), 0.054 eV (B0; 0.0572 eV quoted in the abstract),
   0.035 eV (P0+P2+B0).
5. Validate calibration, in particular **coverage near Σmν ≈ 0** (the physical boundary).

## Data (not in this repo)

- Latin-hypercube halo catalogues with varying Mν (training set)
- `fiducial` halo catalogues (covariance / test set)
- `Mnu_p`, `Mnu_pp`, `Mnu_ppp` (+ `fiducial_ZA`) for Fisher derivatives

## Layout

```
src/neutrino_sbi/
  io.py           # reading Quijote halo catalogues
  statistics.py   # P_ell(k), B0 measurement (Pylians3)
  compression.py  # data compression
  nle.py          # normalizing-flow likelihood estimation
  validation.py   # coverage tests, Fisher comparison
```

## Environment

```
conda env create -f environment.yml
conda activate neutrino-sbi
pip install -e ~/Pylians3   # local Pylians3 checkout
pip install -e .
```
