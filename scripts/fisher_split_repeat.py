"""Repeat the split-half cross-Fisher check over many random half-partitions of the 500 derivative
realizations (same partition for all sets, keeping the seed pairing), to see the scatter of the
noise-debiased marginalized sigma(Mnu). Caches the loaded public data in an .npz.
"""
import json
import os
import numpy as np
from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS
from neutrino_sbi.official import load_set

CACHE = "/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz"
AX = [0, 1, 2]
SETS = ["fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"] + [p + s for p in STEPS for s in ("_p", "_m")]
if not os.path.exists(CACHE):
    arr = {}
    for stat in ("pk", "bk"):
        arr[f"{stat}_cov"] = load_set("fiducial", range(15000), [2], stat=stat)
        for c in SETS:
            arr[f"{stat}_{c}"] = np.stack([load_set(c, [i], AX, stat=stat) for i in range(500)])   # (500, 3, N)
        sub = "Bk_RS" if stat == "bk" else "Pk_RS"
        for m in ("3.1e13", "3.3e13"):
            arr[f"{stat}_Mmin{m}"] = np.stack([load_set("fiducial", [i], AX, stat=stat, sub=f"{sub}_Mmin{m}") for i in range(500)])
        arr[f"{stat}_fid500"] = np.stack([load_set("fiducial", [i], AX, stat=stat) for i in range(500)])
        print("cached", stat, flush=True)
    np.savez(CACHE, **arr)
A = np.load(CACHE)
names = ["Om", "Ob2", "h", "ns", "s8", "Mnu", "Mmin", "b1"]


def derivs(stat, idx):
    g = lambda k: A[f"{stat}_{k}"][idx].reshape(-1, A[f"{stat}_{k}"].shape[-1])
    d = {p: (g(p + "_p").mean(0) - g(p + "_m").mean(0)) / STEPS[p] for p in STEPS}
    d["Mnu"] = mnu_derivative_hahn(g("fiducial_ZA"), g("Mnu_p"), g("Mnu_pp"), g("Mnu_ppp"))
    d["Mmin"] = (g("Mmin3.3e13").mean(0) - g("Mmin3.1e13").mean(0)) / 0.2
    d["b1"] = (3.0 if stat == "bk" else 2.0) * g("fid500").mean(0)
    return np.array([d[n] for n in names])


rng = np.random.default_rng(0)
res = {}
for label, stats in [("B0", ["bk"]), ("P0+P2+B0", ["pk", "bk"]), ("P0+P2", ["pk"])]:
    Ci = hartlap_precision(np.concatenate([A[f"{s}_cov"] for s in stats], axis=1))
    out = {"cross_marg": [], "cross_unmarg": [], "half_marg": [], "n_not_pd": 0}
    for r in range(30):
        p = rng.permutation(500); a, b = np.sort(p[:250]), np.sort(p[250:])
        Da = np.concatenate([derivs(s, a) for s in stats], axis=1); Db = np.concatenate([derivs(s, b) for s in stats], axis=1)
        Fc = 0.5 * (Da @ Ci @ Db.T + Db @ Ci @ Da.T); Fa = Da @ Ci @ Da.T
        out["half_marg"].append(float(np.sqrt(np.linalg.inv(Fa)[5, 5])))
        out["cross_unmarg"].append(float(1 / np.sqrt(Fc[5, 5])) if Fc[5, 5] > 0 else float("nan"))
        if np.linalg.eigvalsh(Fc).min() > 0:
            out["cross_marg"].append(float(np.sqrt(np.linalg.inv(Fc)[5, 5])))
        else:
            out["n_not_pd"] += 1
    s = {k: (np.percentile(v, [16, 50, 84]).round(4).tolist() if isinstance(v, list) and v else v) for k, v in out.items()}
    res[label] = s
    print(label, json.dumps(s), flush=True)
json.dump(res, open("runs/fisher_split_repeat.json", "w"), indent=1)
