"""Part 1 redone with smaller k_max (plan 12/11): the observational setting uses P up to ~0.2 and B up to ~0.1 h/Mpc.
Data vector = P0 + P2 (k <= kP) + B0 (all three sides k_i <= kB), official Quijote measurements (no re-measurement:
bins and triangles are cut from the k <= 0.5 files). Sets: fiducial 2LPT (15,000, z axis) and the 4 ZA sets (500 x 3).

For each (kP, kB) in the scan {(0.1,0.1), (0.15,0.15), (0.2,0.2), (0.3,0.3), (0.5,0.5)} and the main setting (0.2, 0.1):
  - dimension; per-bin skewness / excess kurtosis summary (median |skew|, max, fraction > 3 sigma) for P0, P2, B0
  - whitened squared Mahalanobis distance with the covariance from one half and evaluation on the other half, vs a
    Gaussian with the same covariance through the same procedure (KS p, both orderings of the halves); for the
    fiducial 2LPT (7,500 + 7,500) and, where the dimension allows, the ZA sets (750 + 750 per set, pooled)
  - skewness of the first 10 principal components (fit half / other half)
For the main setting only, also the covariance dependence (as scripts/fullvec_covdep.py): diagonal variance ratio and
variance along each parameter's information direction, with the half-vs-half noise level.
Output: runs/fullvec/kmax.json, kmax.md
"""
import json
import os

import numpy as np
from scipy import stats as ss

from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.datasets import ref_triangles
from neutrino_sbi.fisher import STEPS

root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "fullvec"); os.makedirs(od, exist_ok=True)
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
get = lambda k: np.concatenate([A[f"pk_{k}"], A[f"bk_{k}"]], axis=-1).astype(np.float64)
nP = 79
kP_all = np.load("/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH/pkRS_ax2/0.npz")["k"][:nP]
tri = ref_triangles(); KF = 2 * np.pi / 1000.0
FID = get("cov")
ZA = {c: get(c) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}
rng = np.random.default_rng(0)


def select(kp, kb):
    mp = kP_all <= kp; mb = tri.max(1) * KF <= kb
    idx = np.r_[np.where(mp)[0], nP + np.where(mp)[0], 2 * nP + np.where(mb)[0]]
    parts = {"P0": slice(0, mp.sum()), "P2": slice(mp.sum(), 2 * mp.sum()), "B0": slice(2 * mp.sum(), None)}
    return idx, parts


def mahal_split(X):
    h = len(X) // 2; a, b = X[:h], X[h:]
    P = np.linalg.inv(np.cov(a, rowvar=False)) * (h - X.shape[1] - 2) / (h - 1)
    r = b - a.mean(0); return np.einsum("ni,ij,nj->n", r, P, r)


def mahal_test(X):
    X = X[rng.permutation(len(X))]
    L = np.linalg.cholesky(np.cov(X, rowvar=False)); G = X.mean(0) + rng.standard_normal(X.shape) @ L.T
    d1, g1 = mahal_split(X), mahal_split(G); d2, g2 = mahal_split(X[::-1]), mahal_split(G[::-1])
    return {"mean_sims": float(d1.mean()), "mean_gauss": float(g1.mean()), "std_sims": float(d1.std()), "std_gauss": float(g1.std()),
            "skew_sims": float(ss.skew(d1)), "skew_gauss": float(ss.skew(g1)),
            "ks_p": float(ss.ks_2samp(d1, g1).pvalue), "ks_p_swapped": float(ss.ks_2samp(d2, g2).pvalue)}


out = {"scan": {}}
settings = [(0.1, 0.1), (0.15, 0.15), (0.2, 0.2), (0.3, 0.3), (0.5, 0.5), (0.2, 0.1)]
for kp, kb in settings:
    idx, parts = select(kp, kb); X = FID[:, idx]; d = len(idx)
    sk, ku = ss.skew(X, axis=0), ss.kurtosis(X, axis=0); se = np.sqrt(6 / len(X))
    row = {"dim": d, "nP_bins": int(parts["P0"].stop), "nB_tri": int(d - 2 * parts["P0"].stop),
           "bins": {n: {"median_abs_skew": float(np.median(np.abs(sk[s]))) if sk[s].size else None,
                        "max_abs_skew": float(np.abs(sk[s]).max()) if sk[s].size else None,
                        "frac_gt_3se": float(np.mean(np.abs(sk[s]) > 3 * se)) if sk[s].size else None,
                        "max_abs_exkurt": float(np.abs(ku[s]).max()) if sk[s].size else None} for n, s in parts.items()},
           "mahal_fid2LPT": mahal_test(X)}
    if d < 700:
        XZ = np.concatenate([(Z[:, :, idx] - Z[:, :, idx].reshape(-1, d).mean(0)).reshape(-1, d) for Z in ZA.values()])   # pooled, mean-subtracted
        row["mahal_ZA_pooled"] = mahal_test(XZ)
    h = len(X) // 2; mu, sdv = X[:h].mean(0), X[:h].std(0); ev, V = np.linalg.eigh(np.cov((X[:h] - mu) / sdv, rowvar=False)); V = V[:, ::-1][:, :10]
    row["pca_skew_fit_half"] = ss.skew(((X[:h] - mu) / sdv) @ V, axis=0).round(3).tolist()
    row["pca_skew_other_half"] = ss.skew(((X[h:] - mu) / sdv) @ V, axis=0).round(3).tolist()
    out["scan"][f"kP{kp}_kB{kb}"] = row
    print(kp, kb, "dim", d, "Mahal fid KS p", round(row["mahal_fid2LPT"]["ks_p"], 3), round(row["mahal_fid2LPT"]["ks_p_swapped"], 3),
          "| ZA", round(row.get("mahal_ZA_pooled", {}).get("ks_p", np.nan), 3), "| bins", {n: v["max_abs_skew"] for n, v in row["bins"].items()},
          "| PCA max", round(float(np.abs(row["pca_skew_other_half"]).max()), 2), flush=True)

# covariance dependence for the main setting
idx, parts = select(0.2, 0.1); d = len(idx)
FIDs = FID[:, idx]; Pref = hartlap_precision(FIDs)
S = {c: get(c)[:, :, idx] for c in ["fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp", "fid500"] + [p + s for p in STEPS for s in ("_p", "_m")]}
der = {p: (S[p + "_p"].reshape(-1, d).mean(0) - S[p + "_m"].reshape(-1, d).mean(0)) / STEPS[p] for p in STEPS}
der["Mnu"] = mnu_derivative_hahn(*(S[c].reshape(-1, d) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")))
G = {a: Pref @ v for a, v in der.items()}
REF = {"Mnu_p": "fiducial_ZA", "Mnu_pp": "fiducial_ZA", "Mnu_ppp": "fiducial_ZA", "fiducial_ZA": "fid500"}
REF.update({p + s: "fid500" for p in STEPS for s in ("_p", "_m")})
cov = {}
for c, ref in REF.items():
    Cs, Cr = np.cov(S[c].reshape(-1, d), rowvar=False), np.cov(S[ref].reshape(-1, d), rowvar=False)
    Cn1, Cn2 = np.cov(S[ref][:250].reshape(-1, d), rowvar=False), np.cov(S[ref][250:].reshape(-1, d), rowvar=False)
    dr = np.diag(Cs) / np.diag(Cr)
    cov[c] = {"ref": ref, "diag_ratio_median": {n: float(np.median(dr[s])) for n, s in parts.items()},
              "fisher_dir": {a: round(float(g @ Cs @ g / (g @ Cr @ g)), 3) for a, g in G.items()},
              "noise_fisher_dir": {a: round(float(g @ Cn1 @ g / (g @ Cn2 @ g)), 3) for a, g in G.items()}}
out["covdep_kP0.2_kB0.1"] = cov
json.dump(out, open(os.path.join(od, "kmax.json"), "w"), indent=1)
L = ["### 第 1 部を k_max を下げてやり直し(自動追記、scripts/fullvec_kmax.py)", "",
     "公式の測定(k ≤ 0.5)からビン・三角形を切り出し(測り直し不要)。2LPT 基準点 15,000 本と ZA 4 点(1,500 個、点ごとに平均を引いてまとめた)。白色化距離: 共分散を半分で推定し残り半分で評価、同じ手順の正規分布と KS 検定(半分を入れ替えた p も)。", "",
     "| k_max (P / B) | 次元(P ビン数 × 2 + 三角形数) | 白色化距離 KS p: 2LPT(入れ替え) | ZA | ビンの歪度 最大 P0 / P2 / B0 | 主成分の歪度 最大(残り半分) |", "|---|---|---|---|---|---|"]
for k, r in out["scan"].items():
    b = r["bins"]; za = r.get("mahal_ZA_pooled")
    L.append(f"| {k.replace('kP', '').replace('_kB', ' / ')} | {r['dim']}({r['nP_bins']} × 2 + {r['nB_tri']}) | {r['mahal_fid2LPT']['ks_p']:.3f}({r['mahal_fid2LPT']['ks_p_swapped']:.3f}) | "
             + (f"{za['ks_p']:.3f}" if za else "—") + f" | {b['P0']['max_abs_skew']:.2f} / {b['P2']['max_abs_skew']:.2f} / " + (f"{b['B0']['max_abs_skew']:.2f}" if b['B0']['max_abs_skew'] is not None else "—")
             + f" | {np.abs(r['pca_skew_other_half']).max():.2f} |")
L += ["", "- 共分散のパラメータ依存(P k ≤ 0.2、B k ≤ 0.1): 対角の比の中央値 P0 / P2 / B0 と、情報の方向での分散の比(Ωm, Ωb, h, ns, σ8, Mν)。括弧は基準セットの半分どうしの比(雑音)。"]
for c, v in cov.items():
    dd = v["diag_ratio_median"]
    L.append(f"  - {c} / {v['ref']}: {dd['P0']:.2f} / {dd['P2']:.2f} / {dd['B0']:.2f}; " + ", ".join(f"{x:.2f}" for x in v["fisher_dir"].values())
             + "(雑音 " + ", ".join(f"{x:.2f}" for x in v["noise_fisher_dir"].values()) + ")")
open(os.path.join(od, "kmax.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
