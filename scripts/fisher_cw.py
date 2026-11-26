"""Noise-robust Fisher forecasts (Coulton & Wandelt 2023) for the Hahn parameter set from the
cached public Quijote statistics (scripts/fisher_split_repeat.py cache), with optional Planck prior.

For each of N random 50/50 splits (alpha, beta) of the 500 derivative realizations:
  F_std(beta)     standard estimator with derivatives from beta only   (biased high)
  F_comp          compressed with alpha, Fisher with beta               (biased low)
  F_comb          geometric mean of the two                              (~unbiased)
Reports median and 16-84% of marginalized sigma(Mnu) for P0+P2, B0, P0+P2+B0, with nuisance
(Mmin, b1) marginalized or fixed, and with/without a Planck prior matrix (--planck file.npy, a
precision matrix on [Om, Ob, h, ns, s8] [, Mnu]).
"""
import argparse
import json
import numpy as np
from neutrino_sbi.compression import hartlap_precision
from neutrino_sbi.fisher import compressed_fisher, geometric_mean

import importlib.util, sys, os
spec = importlib.util.spec_from_file_location("fsr", os.path.join(os.path.dirname(__file__), "fisher_split_repeat.py"))
ap = argparse.ArgumentParser()
ap.add_argument("--nsplit", type=int, default=20)
ap.add_argument("--planck", default=None, help=".npy precision matrix on [Om,Ob,h,ns,s8] (5x5) or with Mnu (6x6)")
ap.add_argument("--out", default="runs/fisher_cw.json")
args = ap.parse_args()

A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
from neutrino_sbi.compression import mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS
names = ["Om", "Ob2", "h", "ns", "s8", "Mnu", "Mmin", "b1"]


def derivs(stat, idx):
    g = lambda k: A[f"{stat}_{k}"][idx].reshape(-1, A[f"{stat}_{k}"].shape[-1])
    d = {p: (g(p + "_p").mean(0) - g(p + "_m").mean(0)) / STEPS[p] for p in STEPS}
    d["Mnu"] = mnu_derivative_hahn(g("fiducial_ZA"), g("Mnu_p"), g("Mnu_pp"), g("Mnu_ppp"))
    d["Mmin"] = (g("Mmin3.3e13").mean(0) - g("Mmin3.1e13").mean(0)) / 0.2
    d["b1"] = (3.0 if stat == "bk" else 2.0) * g("fid500").mean(0)
    return np.array([d[n] for n in names])


Fp = None
if args.planck:
    P = np.load(args.planck); Fp = np.zeros((8, 8)); Fp[:P.shape[0], :P.shape[0]] = P   # order Om,Ob,h,ns,s8[,Mnu]


def sig(F, keep, prior):
    Fk = F[np.ix_(keep, keep)].copy()
    if prior is not None:
        Fk += prior[np.ix_(keep, keep)]
    try:
        if np.linalg.eigvalsh(Fk).min() <= 0:
            return np.nan
        return float(np.sqrt(np.linalg.inv(Fk)[keep.index(5), keep.index(5)]))
    except np.linalg.LinAlgError:
        return np.nan


rng = np.random.default_rng(1)
res = {}
for label, stats in [("P0+P2", ["pk"]), ("B0", ["bk"]), ("P0+P2+B0", ["pk", "bk"])]:
    cov = np.concatenate([A[f"{s}_cov"] for s in stats], axis=1); Ci = hartlap_precision(cov)
    Dall = np.concatenate([derivs(s, np.arange(500)) for s in stats], axis=1)
    out = {}
    rows = {k: [] for k in ["std500", "std_beta", "comp", "comb"]}
    for r in range(args.nsplit):
        p = rng.permutation(500); a, b = np.sort(p[:250]), np.sort(p[250:])
        Da = np.concatenate([derivs(s, a) for s in stats], axis=1); Db = np.concatenate([derivs(s, b) for s in stats], axis=1)
        Fs = Db @ Ci @ Db.T; Fc = compressed_fisher(Da, Db, Ci, cov)
        rows["std_beta"].append(Fs); rows["comp"].append(Fc); rows["comb"].append(geometric_mean(Fs, Fc))
    rows["std500"] = [Dall @ Ci @ Dall.T]
    for setup, keep in [("8 params (Mmin,b1 marginalized)", list(range(8))), ("6 cosmo (nuisance fixed)", list(range(6)))]:
        for pr_name, pr in [("no prior", None), ("Planck prior", Fp)]:
            if pr_name == "Planck prior" and Fp is None:
                continue
            for k, Fs_list in rows.items():
                v = [sig(F, keep, pr) for F in Fs_list]
                v = [x for x in v if np.isfinite(x)]
                out[f"{setup} | {pr_name} | {k}"] = (np.percentile(v, [16, 50, 84]).round(4).tolist() if v else None,
                                                      f"{len(v)}/{len(Fs_list)} valid")
    res[label] = out
    for k, v in out.items():
        print(label, "|", k, v, flush=True)
json.dump(res, open(args.out, "w"), indent=1)
