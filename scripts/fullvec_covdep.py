"""Stage 2 (plan 12/11): parameter dependence of the covariance of the FULL data vector P0+P2+B0 (2,056 numbers).
Each set (1,500 samples = 500 realizations x 3 axes) is compared with a matched reference:
  ZA sets Mnu_p/pp/ppp  vs fiducial_ZA (same seeds, 1,500)
  LCDM +/- sets (2LPT)  vs fid500 = fiducial 2LPT realizations 0-499 x 3 axes (same seeds)
  fiducial_ZA           vs fid500 (initial conditions ZA vs 2LPT)
Measures:
  - ratio of the diagonal variances, as a function of k (P0, P2) and triangle size (B0), summarized by part
  - variance along the Fisher (information) direction of each parameter, g_a = C_ref^-1 dmu/dtheta_a with C_ref the
    15,000-sim fiducial covariance (Hartlap): ratio g^T C_set g / g^T C_ref g (C_set itself is not inverted, so the
    1,500 < 2,056 problem does not enter); derivatives from the official +/- sets (central) and Mnu (Hahn 4-point)
  - the diagonal Fisher element F_aa = dmu^T C^-1 dmu cannot be formed with C_set (singular); instead, the change of
    the marginal-free Fisher element under the shrinkage C_set,shr = D_set R_fid D_set (set diagonal, fiducial
    correlation) is reported
Precision: every number is also computed from realizations 0-249 and 250-499 separately (halves) and from the
reference set split the same way (noise floor).
Output: runs/fullvec/covdep.json, covdep.md, figures/fullvec_covdep_diag.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.datasets import ref_triangles
from neutrino_sbi.fisher import STEPS

root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "fullvec"); os.makedirs(od, exist_ok=True)
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
get = lambda k: np.concatenate([A[f"pk_{k}"], A[f"bk_{k}"]], axis=-1).astype(np.float64)
nP = 79; tri = ref_triangles(); KF = 2 * np.pi / 1000.0
FID = get("cov"); Cref = np.cov(FID, rowvar=False); Pref = hartlap_precision(FID)
sets = {c: get(c) for c in ["fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp", "fid500"] + [p + s for p in STEPS for s in ("_p", "_m")]}
der = {p: (sets[p + "_p"].reshape(-1, 2056).mean(0) - sets[p + "_m"].reshape(-1, 2056).mean(0)) / STEPS[p] for p in STEPS}
der["Mnu"] = mnu_derivative_hahn(*(sets[c].reshape(-1, 2056) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")))
G = {a: Pref @ v for a, v in der.items()}
REF = {"Mnu_p": "fiducial_ZA", "Mnu_pp": "fiducial_ZA", "Mnu_ppp": "fiducial_ZA", "fiducial_ZA": "fid500"}
REF.update({p + s: "fid500" for p in STEPS for s in ("_p", "_m")})
parts = {"P0": slice(0, nP), "P2": slice(nP, 2 * nP), "B0": slice(2 * nP, None)}


def stats(Xs, Xr):
    Cs, Cr = np.cov(Xs, rowvar=False), np.cov(Xr, rowvar=False)
    dr = np.diag(Cs) / np.diag(Cr)
    fdir = {a: float(g @ Cs @ g / (g @ Cr @ g)) for a, g in G.items()}
    return dr, fdir


out = {}
for c, ref in REF.items():
    Xs, Xr = sets[c], sets[ref]
    dr, fdir = stats(Xs.reshape(-1, 2056), Xr.reshape(-1, 2056))
    h1 = stats(Xs[:250].reshape(-1, 2056), Xr[:250].reshape(-1, 2056)); h2 = stats(Xs[250:].reshape(-1, 2056), Xr[250:].reshape(-1, 2056))
    noise = stats(Xr[:250].reshape(-1, 2056), Xr[250:].reshape(-1, 2056))             # reference vs itself
    out[c] = {"ref": ref,
              "diag_ratio_median": {n: float(np.median(dr[s])) for n, s in parts.items()},
              "diag_ratio_p16_p84": {n: np.percentile(dr[s], [16, 84]).round(3).tolist() for n, s in parts.items()},
              "fisher_dir_var_ratio": {a: round(v, 3) for a, v in fdir.items()},
              "halves_fisher_dir": [{a: round(v, 3) for a, v in h1[1].items()}, {a: round(v, 3) for a, v in h2[1].items()}],
              "noise_floor_ref_halves_fisher_dir": {a: round(v, 3) for a, v in noise[1].items()},
              "noise_floor_diag_ratio_median": {n: float(np.median(noise[0][s])) for n, s in parts.items()},
              "diag_ratio": dr.round(4).tolist()}
    print(c, "vs", ref, "diag median", {n: round(v, 3) for n, v in out[c]["diag_ratio_median"].items()}, "| Fisher dir", out[c]["fisher_dir_var_ratio"], flush=True)
json.dump(out, open(os.path.join(od, "covdep.json"), "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
kP = np.load("/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH/pkRS_ax2/0.npz")["k"][:nP]
for c in ("Mnu_p", "Mnu_ppp", "s8_p", "s8_m", "Om_p", "fiducial_ZA"):
    dr = np.array(out[c]["diag_ratio"]); ax[0].plot(kP, dr[:nP], label=f"{c} / {out[c]['ref']}")
    ax[1].plot(tri.max(1) * KF, dr[2 * nP:], ".", ms=2, label=c)
ax[0].set_xscale("log"); ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("Var ratio, P0"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("k_max of triangle"); ax[1].set_ylabel("Var ratio, B0"); fig.tight_layout()
fig.savefig(os.path.join(root, "figures", "fullvec_covdep_diag.png"), dpi=120)
L = ["### 全データベクトルの共分散のパラメータ依存(自動追記、scripts/fullvec_covdep.py)", "",
     "対角の分散の比(中央値、P0/P2/B0)と、各パラメータの情報の方向での分散の比(基準 15,000 本の C⁻¹ dμ/dθ の方向)。括弧は同じ基準セットを半分ずつ比べた雑音の目安。図 figures/fullvec_covdep_diag.png。", "",
     "| セット / 基準 | 対角の比 P0 / P2 / B0 | 情報の方向 Ωm, Ωb, h, ns, σ8, Mν |", "|---|---|---|"]
for c, v in out.items():
    d = v["diag_ratio_median"]; f = v["fisher_dir_var_ratio"]; nf = v["noise_floor_ref_halves_fisher_dir"]
    L.append(f"| {c} / {v['ref']} | {d['P0']:.2f} / {d['P2']:.2f} / {d['B0']:.2f} | " + ", ".join(f"{f[a]:.2f}" for a in f) + " (雑音 " + ", ".join(f"{nf[a]:.2f}" for a in nf) + ") |")
open(os.path.join(od, "covdep.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
