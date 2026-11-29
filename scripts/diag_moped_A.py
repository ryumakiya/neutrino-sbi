"""Consistency check of the setting-A widths (coordinator request 11/30): is MOPED's sigma(Mnu)=0.10 at 0.1 eV, below
the raw Fisher at that base point (0.178), real?
 (1) scatter of the posterior means over the 100 test realizations vs the median posterior sigma, per set
 (2) raw P0+P2+B0 Fisher at base 0.1 eV with different Mnu derivatives: (p-fid)/0.1, (pp-p)/0.1, (pp-fid)/0.2;
     standard estimator (500 x 3 axes) and the spread over 20 random half splits (standard on each half)
 (3) how often the posterior touches the Mnu = 0 edge (2.5% point < 0.01 eV) or the upper box edge (97.5% > 0.95)
Output: runs/diag_moped_A.json
"""
import json
import os

import numpy as np

from neutrino_sbi.compression import hartlap_precision
from neutrino_sbi.fisher import STEPS

root = os.path.join(os.path.dirname(__file__), "..")
out = {"(1)_(3)": {}, "(2)": {}}
SETS = [("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]
for tag, pr, sfx in [("pkbk_moped_wfixed_local300_asinh_planck", "A", "_stretch"), ("pkbk_mlp_wfixed_local300_asinh_planck", "A", "_stretch"),
                     ("pkbk_moped_wfixed_local300_asinh_planck", "B", "_stretch"), ("pkbk_mlp_wfixed_local300_asinh_planck", "B", "_stretch")]:
    for c, m in SETS:
        rows = json.loads(str(np.load(os.path.join(root, "runs/nle", tag, f"resampled_{pr}{sfx}_{c}.npz"))["rows"]))
        mean = np.array([r["mean"] for r in rows]); sd = np.array([r["std"] for r in rows]); q = np.array([r["q"] for r in rows])
        d = {"std_of_means": round(float(mean.std()), 4), "median_sigma": round(float(np.median(sd)), 4),
             "ratio": round(float(mean.std() / np.median(sd)), 3), "bias": round(float(mean.mean() - m), 4),
             "frac_touch_0": float(np.mean(q[:, 0] < 0.01)), "frac_touch_top": float(np.mean(q[:, 4] > 0.95))}
        out["(1)_(3)"][f"{tag.split('_')[1]}|{pr}|{m}"] = d
        print(tag.split("_")[1], pr, m, d, flush=True)

A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
pl = np.load(os.path.join(root, "data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz"))
PA = np.pad(np.linalg.inv(pl["cov"]), ((0, 1), (0, 1)))
stats = ["pk", "bk"]
cov = np.concatenate([A[f"{s}_cov"] for s in stats], 1); Ci = hartlap_precision(cov)
get = lambda c, idx: np.concatenate([A[f"{s}_{c}"][idx].reshape(-1, A[f"{s}_{c}"].shape[-1]) for s in stats], 1)
DM = {"(p-fid)/0.1": lambda g: (g("Mnu_p").mean(0) - g("fiducial_ZA").mean(0)) / 0.1,
      "(pp-p)/0.1": lambda g: (g("Mnu_pp").mean(0) - g("Mnu_p").mean(0)) / 0.1,
      "(pp-fid)/0.2": lambda g: (g("Mnu_pp").mean(0) - g("fiducial_ZA").mean(0)) / 0.2}
rng = np.random.default_rng(2)
halves = [np.sort(rng.permutation(500)[:250]) for _ in range(20)]


def sigA(idx, dm):
    g = lambda c: get(c, idx)
    D = np.array([(g(p + "_p").mean(0) - g(p + "_m").mean(0)) / STEPS[p] for p in STEPS] + [dm(g)])
    F = D @ Ci @ D.T + PA
    return float(np.sqrt(np.linalg.inv(F)[5, 5]))


for name, dm in DM.items():
    s500 = sigA(np.arange(500), dm); sh = [sigA(h, dm) for h in halves]
    out["(2)"][name] = {"std500": round(s500, 4), "half_median": round(float(np.median(sh)), 4),
                        "half_p16_p84": np.percentile(sh, [16, 84]).round(4).tolist()}
    print(name, out["(2)"][name], flush=True)
json.dump(out, open(os.path.join(root, "runs", "diag_moped_A.json"), "w"), indent=1)
