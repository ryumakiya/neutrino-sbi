"""Fisher sigma(Mnu) of the raw statistics at each true-Mnu base point with several finite-difference rules for the
Mnu derivative (coordinator request 11/30), to bracket the reference value against which NLE widths are compared.
  base 0   : forward (p - fid)/0.1 ; Hahn+2020 4-point stencil
  base 0.1 : backward (p - fid)/0.1 ; forward (pp - p)/0.1 ; central (pp - fid)/0.2
  base 0.2 : backward (pp - p)/0.1 ; forward (ppp - pp)/0.2 ; central (ppp - p)/0.3
  base 0.4 : backward (ppp - pp)/0.2 only
LCDM derivatives from the +/- sets around Mnu = 0 (only ones available). Covariance: 15000 fiducial sims.
Estimators: standard with 500 realizations x 3 axes ("std500") and the Coulton & Wandelt combined estimator (median of
20 half splits, "comb"). Priors: setup A (Planck 5x5) and setup B (Planck 6x6). Statistics: P0+P2+B0, B0, P0+P2.
Also tabulates the NLE median sigma(Mnu) per true Mnu for every finished compressor run (P+B).
Output: runs/fisher_mnu_rules.json and figures/tab_fisher_rules.csv
"""
import csv
import json
import os

import numpy as np

from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS, compressed_fisher, geometric_mean

root = os.path.join(os.path.dirname(__file__), "..")
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
pl = np.load(os.path.join(root, "data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz"))
PRI = {"A": np.pad(np.linalg.inv(pl["cov"]), ((0, 1), (0, 1))), "B": np.linalg.inv(pl["cov6"])}
m = lambda g, c: g(c).mean(0)
RULES = {
    0.0: {"forward": lambda g: (m(g, "Mnu_p") - m(g, "fiducial_ZA")) / 0.1,
          "hahn4": lambda g: mnu_derivative_hahn(g("fiducial_ZA"), g("Mnu_p"), g("Mnu_pp"), g("Mnu_ppp"))},
    0.1: {"backward": lambda g: (m(g, "Mnu_p") - m(g, "fiducial_ZA")) / 0.1,
          "forward": lambda g: (m(g, "Mnu_pp") - m(g, "Mnu_p")) / 0.1,
          "central": lambda g: (m(g, "Mnu_pp") - m(g, "fiducial_ZA")) / 0.2},
    0.2: {"backward": lambda g: (m(g, "Mnu_pp") - m(g, "Mnu_p")) / 0.1,
          "forward": lambda g: (m(g, "Mnu_ppp") - m(g, "Mnu_pp")) / 0.2,
          "central": lambda g: (m(g, "Mnu_ppp") - m(g, "Mnu_p")) / 0.3},
    0.4: {"backward": lambda g: (m(g, "Mnu_ppp") - m(g, "Mnu_pp")) / 0.2}}
rng = np.random.default_rng(1)
splits = [rng.permutation(500) for _ in range(20)]


def sig(F, pr):
    Fk = F + PRI[pr]
    return float(np.sqrt(np.linalg.inv(Fk)[5, 5])) if np.linalg.eigvalsh(Fk).min() > 0 else float("nan")


res = {"fisher": {}, "nle": {}}
rows = []
for label, stats in [("P0+P2+B0", ["pk", "bk"]), ("B0", ["bk"]), ("P0+P2", ["pk"])]:
    cov = np.concatenate([A[f"{s}_cov"] for s in stats], 1); Ci = hartlap_precision(cov)
    get = lambda c, idx: np.concatenate([A[f"{s}_{c}"][idx].reshape(-1, A[f"{s}_{c}"].shape[-1]) for s in stats], 1)

    def D(idx, rule):
        g = lambda c: get(c, idx)
        return np.array([(m(g, p + "_p") - m(g, p + "_m")) / STEPS[p] for p in STEPS] + [rule(g)])
    for base, rules in RULES.items():
        for rn, rule in rules.items():
            Dall = D(np.arange(500), rule); F500 = Dall @ Ci @ Dall.T
            comb = []
            for p in splits:
                a, b = np.sort(p[:250]), np.sort(p[250:])
                Da, Db = D(a, rule), D(b, rule)
                comb.append(geometric_mean(Db @ Ci @ Db.T, compressed_fisher(Da, Db, Ci, cov)))
            for pr in PRI:
                v = {"std500": round(sig(F500, pr), 4), "comb": round(float(np.nanmedian([sig(F, pr) for F in comb])), 4)}
                res["fisher"][f"{label}|{pr}|{base}|{rn}"] = v
                rows.append(["fisher", label, pr, base, rn, v["std500"], v["comb"]])
                print(label, pr, base, rn, v, flush=True)

TRUE = [("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]
for comp in ["mlp", "moped", "vmim", "imnn"]:
    for pr in ["A", "B"]:
        f = os.path.join(root, "runs/nle", f"pkbk_{comp}_wfixed_local300_asinh_planck", f"resample_{pr}_stretch.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        for c, mt in TRUE:
            if c in d:
                res["nle"][f"{comp}|{pr}|{mt}"] = round(d[c]["median_sigma"], 4)
                rows.append(["nle_P+B", comp, pr, mt, "", round(d[c]["median_sigma"], 4), d[c].get("cov68", "")])
json.dump(res, open(os.path.join(root, "runs", "fisher_mnu_rules.json"), "w"), indent=1)
with open(os.path.join(root, "figures", "tab_fisher_rules.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["kind", "stat_or_compressor", "prior", "base_or_true_Mnu", "rule", "sigma_std500_or_nle", "sigma_comb_or_cov68"])
    w.writerows(rows)
print(json.dumps(res["nle"], indent=0))
