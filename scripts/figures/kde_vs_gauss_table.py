"""Answer key: does the simulations' empirical shape of p(t|theta) change the Mnu posteriors? Compares, test by test
(fixed-truth realizations 300-399, z axis, same walker seeds), the likelihood with the empirical marginal shape in the
whitened basis (gauss_like_resample.py --cov interp --shape kde) against the Gaussian with the same mean emulator and
the same Mnu-interpolated covariance (--cov interp). Priors: B (centred on the truth), B shifted (seed 9000+j), none.
Per (statistic, prior, true Mnu): median and 16-84% over tests of (mean_kde - mean_gauss)/sigma_gauss and
sigma_kde/sigma_gauss; median shift of the 95% upper limit in units of sigma_gauss; 68% / 95% coverage of both.
Output: figures/kde_vs_gauss.csv
"""
import csv
import json
import os

import numpy as np

import style as S

PR = {"B": ("runs/nle/{tag}/gauss_mlp_covinterp_B_{c}.npz", "runs/kde/{tag}/gauss_mlp_covinterp_kde_B_{c}.npz"),
      "Bshift": ("runs/kde/{tag}/gauss_mlp_covinterp_B_shift_{c}.npz", "runs/kde/{tag}/gauss_mlp_covinterp_kde_B_shift_{c}.npz"),
      "none": ("runs/kde/{tag}/gauss_mlp_covinterp_none_{c}.npz", "runs/kde/{tag}/gauss_mlp_covinterp_kde_none_{c}.npz")}
rows = []
for st in ("pkbk", "bk"):
    for pr, (fg, fk) in PR.items():
        for c, m in (("Mnu_p", 0.1), ("Mnu_ppp", 0.4)):
            pg, pk = (os.path.join(S.ROOT, f.format(tag=S.TAG[st], c=c)) for f in (fg, fk))
            if not (os.path.exists(pg) and os.path.exists(pk)):
                continue
            G, K = S.load_rows(pg), S.load_rows(pk)
            n = min(len(G), len(K)); G, K = G[:n], K[:n]
            sg = np.array([r["std"] for r in G]); sk = np.array([r["std"] for r in K])
            dm = (np.array([r["mean"] for r in K]) - np.array([r["mean"] for r in G])) / sg
            du = (np.array([r["ul95"] for r in K]) - np.array([r["ul95"] for r in G])) / sg
            cov = lambda R: (np.mean([0.16 <= r["rank"] <= 0.84 for r in R]), np.mean([0.025 <= r["rank"] <= 0.975 for r in R]))
            q = lambda a: np.percentile(a, [16, 50, 84]).round(3).tolist()
            row = [st, pr, m, n, q(dm), q(sk / sg), q(du), *[round(x, 2) for x in cov(G)], *[round(x, 2) for x in cov(K)]]
            rows.append(row)
            print(row, flush=True)
hdr = ["stat", "prior", "true_mnu", "n", "dmean_over_sigma_16_50_84", "width_ratio_16_50_84", "dul95_over_sigma_16_50_84",
       "cov68_gauss", "cov95_gauss", "cov68_kde", "cov95_kde"]
with open(os.path.join(S.OUT, "kde_vs_gauss.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(hdr); [w.writerow([json.dumps(x) if isinstance(x, list) else x for x in r]) for r in rows]
print("wrote figures/kde_vs_gauss.csv")
