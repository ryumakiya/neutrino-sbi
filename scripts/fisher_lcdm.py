"""Noise-robust Fisher forecast (Coulton & Wandelt 2023 combined estimator) for the LCDM check: 5 parameters
(Om, Ob, h, ns, s8), Mnu fixed to 0, w = -1, halo nuisance (Mmin, b1) fixed -- the same parameters the LCDM-mode MCMC
(resample_nle.py / gauss_like_resample.py --fix-mnu) samples. Same cache and derivative recipe as fisher_cw.py.
Priors: none, and P5 = Planck 6x6 (base_mnu lensing chain) conditioned on Mnu = 0 (precision sub-block).
Reports median and 16-84% over 20 random 50/50 splits of the marginalised sigma of each parameter.
Output: runs/fisher_lcdm.json
"""
import json

import numpy as np

from neutrino_sbi.compression import hartlap_precision
from neutrino_sbi.fisher import STEPS, compressed_fisher, geometric_mean

A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
names = ["Om", "Ob2", "h", "ns", "s8"]
pl = np.load("data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz")
P5 = np.linalg.inv(pl["cov6"])[:5, :5]


def derivs(stat, idx):
    g = lambda k: A[f"{stat}_{k}"][idx].reshape(-1, A[f"{stat}_{k}"].shape[-1])
    return np.array([(g(p + "_p").mean(0) - g(p + "_m").mean(0)) / STEPS[p] for p in names])


def sig(F, prior):
    F = F + (prior if prior is not None else 0)
    return np.sqrt(np.diag(np.linalg.inv(F)))


rng = np.random.default_rng(1)
res = {}
for label, stats in [("P0+P2", ["pk"]), ("B0", ["bk"]), ("P0+P2+B0", ["pk", "bk"])]:
    cov = np.concatenate([A[f"{s}_cov"] for s in stats], axis=1); Ci = hartlap_precision(cov)
    Fl = {"std": [], "comb": []}
    for r in range(20):
        p = rng.permutation(500); a, b = np.sort(p[:250]), np.sort(p[250:])
        Da = np.concatenate([derivs(s, a) for s in stats], axis=1); Db = np.concatenate([derivs(s, b) for s in stats], axis=1)
        Fs = Db @ Ci @ Db.T; Fc = compressed_fisher(Da, Db, Ci, cov)
        Fl["std"].append(Fs); Fl["comb"].append(geometric_mean(Fs, Fc))
    out = {}
    for pr_name, pr in [("no prior", None), ("Planck P5", P5)]:
        for k, L in Fl.items():
            S = np.array([sig(F, pr) for F in L])
            out[f"{pr_name} | {k}"] = {n: np.percentile(S[:, i], [16, 50, 84]).round(5).tolist() for i, n in enumerate(names)}
            print(label, pr_name, k, {n: round(float(np.median(S[:, i])), 4) for i, n in enumerate(names)}, flush=True)
    res[label] = out
res["planck_P5_alone_sigma"] = dict(zip(names, np.sqrt(np.diag(np.linalg.inv(P5))).round(5).tolist()))
print("Planck P5 alone:", res["planck_P5_alone_sigma"])
json.dump(res, open("runs/fisher_lcdm.json", "w"), indent=1)
