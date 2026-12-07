"""Table: Gaussian likelihood with the all-parameter covariance model (scripts/cov_theta.py, gauss_like_resample.py
--cov full) against the NLE and the earlier Gaussian versions, on the corner-plot cases (runs/corner/<tag>/).

For each statistic (P+B, B), true Mnu (0.1, 0.4 eV), prior (none, Bshift, B4), realization (300-302) and parameter:
width ratio std(Gaussian)/std(NLE) and mean difference (mean(Gaussian) - mean(NLE)) / std(NLE), for
  fid     constant 2LPT covariance
  interp  Mnu-interpolated covariance
  full    all-parameter log-linear covariance (derivatives from all 500 realizations)
  full_h1 / full_h2   same, derivatives from realizations 0-249 / 250-499 only (derivative-noise check)
  full_clip1          same as full, parameter offsets clamped to +-1 derivative step (extrapolation check)
Output: figures/covfull_summary.csv; prints the 3-realization averages.
"""
import csv
import os

import numpy as np

import style as S

PN = ["Om", "Ob", "h", "ns", "s8", "Mnu"]
PF = {"none": "none", "Bshift": "B_shift", "B4": "B4"}
VAR = {"fid": "gauss_mlp_{pf}_{c}_flat.npz", "interp": "gauss_mlp_covinterp_{pf}_{c}_flat.npz",
       "full": "gauss_mlp_covfull_{pf}_{c}_flat.npz", "full_h1": "gauss_mlp_covfull_half1_{pf}_{c}_flat.npz",
       "full_h2": "gauss_mlp_covfull_half2_{pf}_{c}_flat.npz", "full_clip1": "gauss_mlp_covfull_clip1_{pf}_{c}_flat.npz"}
rows, summ = [], {}
for st in ("pkbk", "bk"):
    d = os.path.join(S.RUNS, "corner", S.TAG[st])
    for c in ("Mnu_p", "Mnu_ppp"):
        for pr, pf in PF.items():
            f0 = os.path.join(d, f"flat_{pf}_{c}.npz")
            if not os.path.exists(f0):
                continue
            N = np.load(f0)
            for v, pat in VAR.items():
                f = os.path.join(d, pat.format(pf=pf, c=c))
                if not os.path.exists(f):
                    continue
                G = np.load(f)
                for j in range(3):
                    x0, x1 = N[f"s{j}"], G[f"s{j}"]
                    w = x1.std(0) / x0.std(0); dm = (x1.mean(0) - x0.mean(0)) / x0.std(0)
                    for k in range(6):
                        rows.append([st, c, pr, 300 + j, PN[k], v, f"{w[k]:.3f}", f"{dm[k]:+.3f}"])
                    summ.setdefault((st, c, pr, v), []).append((w, dm))
with open(os.path.join(S.OUT, "covfull_summary.csv"), "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["stat", "set", "prior", "realization", "param", "gaussian_version", "std_ratio_gauss_over_nle",
                 "dmean_over_nle_std"])
    wr.writerows(rows)
print("3-realization averages; columns", PN)
for k, v in summ.items():
    w = np.mean([a for a, _ in v], 0); dm = np.mean([b for _, b in v], 0)
    print(f"{k[0]:4s} {k[1]:7s} {k[2]:6s} {k[3]:10s} n={len(v)}  width " + " ".join(f"{x:.2f}" for x in w)
          + "  | dmean " + " ".join(f"{x:+.2f}" for x in dm))
print("wrote figures/covfull_summary.csv")
