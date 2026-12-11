"""Stage 1 (plan 12/11): bin-by-bin non-Gaussianity of the FULL data vector P0+P2+B0 (2,056 numbers; official Quijote
estimator: P_l k<=0.5, 79 bins; B0 1,898 triangles), no compression.

Sets: fiducial 2LPT (15,000 sims, z axis; official cache), the 4 ZA sets (500 x 3 axes; skewness errors by bootstrap
over realizations), and our sub-box measurements (runs/subbox_all, 13 bins / 294 triangles, full box and 500 Mpc/h).
Outputs (runs/fullvec/nongauss.json, nongauss.md, figures/fullvec_nongauss_*.png):
  (a) per-bin skewness / excess kurtosis vs k (P0, P2) and vs triangle size / shape (B0), with the Gaussian-field
      expectation for P0: the average of N independent exponential variables has skewness 2/sqrt(N), excess kurtosis
      6/N, N = Nmodes/2 (Pylians Nmodes counts k and -k); also the same from the measured fractional variance
      (2 sigma/P), which includes shot noise and connected terms
  (b) whitened squared Mahalanobis distance d2 = (d - mean)^T C^-1 (d - mean) with C from one half of the 15,000
      fiducial sims and d from the other half, compared with the same statistic for Gaussian samples drawn with the
      same covariance and the same split (so the estimation noise of C in 2,056 dimensions is in both)
  (c) skewness / kurtosis of the projections on the first 20 principal components (fiducial 2LPT; ZA; sub-boxes with
      and without the asinh transform used in the earlier sub-box NLE test -- the 0.13 vs 0.4 discrepancy)
Precision: every covariance-based number is also computed from two halves of the sims and both are reported.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as ss

from neutrino_sbi.datasets import ref_triangles

root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "fullvec"); os.makedirs(od, exist_ok=True)
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
get = lambda k: np.concatenate([A[f"pk_{k}"], A[f"bk_{k}"]], axis=-1).astype(np.float64)
FID = get("cov")                                                  # (15000, 2056)
ZA = {c: get(c) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}   # (500, 3, 2056)
nP = 79; tri = ref_triangles(); KF = 2 * np.pi / 1000.0
d0 = np.load("/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH/pkRS_ax2/0.npz"); m = d0["k"] <= 0.5
kP, Nm = d0["k"][m], d0["Nmodes"][m]
rng = np.random.default_rng(0); out = {}

# (a) per-bin moments
def moments(X):
    return ss.skew(X, axis=0), ss.kurtosis(X, axis=0)
skF, kuF = moments(FID)
seF = np.sqrt(6 / len(FID)); seKF = np.sqrt(24 / len(FID))
Nind = Nm / 2
out["fiducial_2LPT"] = {
    "P0": {"k": kP.round(4).tolist(), "skew": skF[:nP].round(3).tolist(), "exkurt": kuF[:nP].round(3).tolist(),
           "skew_gauss_field": (2 / np.sqrt(Nind)).round(3).tolist(), "exkurt_gauss_field": (6 / Nind).round(3).tolist(),
           "skew_from_fracvar": (2 * FID[:, :nP].std(0) / FID[:, :nP].mean(0)).round(3).tolist()},
    "P2": {"skew": skF[nP:2 * nP].round(3).tolist(), "exkurt": kuF[nP:2 * nP].round(3).tolist()},
    "B0": {"skew": skF[2 * nP:].round(3).tolist(), "exkurt": kuF[2 * nP:].round(3).tolist()},
    "se_skew": seF, "se_exkurt": seKF,
    "summary": {f"{n}_frac_bins_abs_skew_gt_3se": float(np.mean(np.abs(skF[s]) > 3 * seF)) for n, s in
                (("P0", slice(0, nP)), ("P2", slice(nP, 2 * nP)), ("B0", slice(2 * nP, None)))}}
for n, s in (("P0", slice(0, nP)), ("P2", slice(nP, 2 * nP)), ("B0", slice(2 * nP, None))):
    out["fiducial_2LPT"]["summary"][f"{n}_median_abs_skew"] = float(np.median(np.abs(skF[s])))
    out["fiducial_2LPT"]["summary"][f"{n}_max_abs_skew"] = float(np.abs(skF[s]).max())
for c, Z in ZA.items():
    X = Z.reshape(-1, Z.shape[-1]); sk, ku = moments(X)
    B = rng.integers(0, len(Z), size=(200, len(Z)))
    se = np.array([ss.skew(Z[b].reshape(-1, Z.shape[-1]), axis=0) for b in B]).std(0)
    out[c] = {"median_abs_skew": {n: float(np.median(np.abs(sk[s]))) for n, s in (("P0", slice(0, nP)), ("P2", slice(nP, 2 * nP)), ("B0", slice(2 * nP, None)))},
              "frac_abs_skew_gt_3se": {n: float(np.mean(np.abs(sk[s]) > 3 * se[s])) for n, s in (("P0", slice(0, nP)), ("P2", slice(nP, 2 * nP)), ("B0", slice(2 * nP, None)))},
              "skew_P0_first10": sk[:10].round(3).tolist(), "se_P0_first10": se[:10].round(3).tolist()}
# figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(kP, skF[:nP], "o", ms=3, label="P0 (15,000 2LPT)"); ax[0].plot(kP, 2 / np.sqrt(Nind), "-", label="Gaussian field 2/sqrt(N)")
ax[0].plot(kP, skF[nP:2 * nP], "s", ms=3, label="P2"); ax[0].set_xscale("log"); ax[0].axhspan(-3 * seF, 3 * seF, color="0.9"); ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel("skewness"); ax[0].legend()
kmax_t = tri.max(1) * KF; shape = tri.min(1) / tri.max(1)
sc = ax[1].scatter(kmax_t, skF[2 * nP:], c=shape, s=4, cmap="viridis"); ax[1].set_xlabel("k_max of triangle [h/Mpc]"); ax[1].set_ylabel("B0 skewness"); plt.colorbar(sc, ax=ax[1], label="k_min/k_max")
ax[1].axhspan(-3 * seF, 3 * seF, color="0.9")
ax[2].scatter(kmax_t, kuF[2 * nP:], c=shape, s=4, cmap="viridis"); ax[2].set_xlabel("k_max of triangle"); ax[2].set_ylabel("B0 excess kurtosis")
fig.tight_layout(); fig.savefig(os.path.join(root, "figures", "fullvec_nongauss_bins.png"), dpi=120)

# (b) Mahalanobis with split covariance, vs Gaussian reference with the same procedure
def mahal_split(X):
    h = len(X) // 2; a, b = X[:h], X[h:]
    mu = a.mean(0); C = np.cov(a, rowvar=False); P = np.linalg.inv(C) * (h - X.shape[1] - 2) / (h - 1)
    r = b - mu; return np.einsum("ni,ij,nj->n", r, P, r)
Xs = FID[rng.permutation(len(FID))]
d2 = mahal_split(Xs)
L = np.linalg.cholesky(np.cov(FID, rowvar=False)); G = FID.mean(0) + rng.standard_normal(FID.shape) @ L.T
d2g = mahal_split(G)
out["mahalanobis"] = {"dim": FID.shape[1], "sims": {"mean": float(d2.mean()), "std": float(d2.std()), "skew": float(ss.skew(d2)),
                                                   "q01": float(np.quantile(d2, 0.01)), "q99": float(np.quantile(d2, 0.99))},
                      "gauss_same_C_same_split": {"mean": float(d2g.mean()), "std": float(d2g.std()), "skew": float(ss.skew(d2g)),
                                                  "q01": float(np.quantile(d2g, 0.01)), "q99": float(np.quantile(d2g, 0.99))},
                      "ks_p_sims_vs_gauss": float(ss.ks_2samp(d2, d2g).pvalue)}
# halves: repeat with the other half as the covariance half
d2b = mahal_split(Xs[::-1]); d2gb = mahal_split(G[::-1])
out["mahalanobis"]["swap_halves"] = {"sims_mean": float(d2b.mean()), "gauss_mean": float(d2gb.mean()), "ks_p": float(ss.ks_2samp(d2b, d2gb).pvalue)}
print("Mahalanobis:", json.dumps(out["mahalanobis"]), flush=True)

# (c) principal components
def pc_moments(X, k=20, fitX=None):
    fitX = X if fitX is None else fitX
    mu, sd = fitX.mean(0), fitX.std(0); Z = (fitX - mu) / sd
    ev, V = np.linalg.eigh(np.cov(Z, rowvar=False)); V = V[:, ::-1][:, :k]
    T = ((X - mu) / sd) @ V
    return ss.skew(T, axis=0), ss.kurtosis(T, axis=0)
h = len(FID) // 2
s1, k1 = pc_moments(FID[:h]); s2, k2 = pc_moments(FID[h:], fitX=FID[:h])
out["pca_fiducial_2LPT"] = {"skew_fit_half": s1.round(3).tolist(), "skew_other_half": s2.round(3).tolist(), "exkurt_fit_half": k1.round(3).tolist(), "se_skew": float(np.sqrt(6 / h))}
for c, Z in ZA.items():
    s, k = pc_moments(Z.reshape(-1, Z.shape[-1]), k=7)
    out.setdefault("pca_ZA", {})[c] = {"skew": s.round(3).tolist(), "exkurt": k.round(3).tolist()}
# sub-box: with / without asinh (the earlier 0.13 vs 0.4 discrepancy)
sub = {c: np.load(os.path.join(root, "runs", "subbox_all", f"{c}.npz"))["sub"] for c in ZA}
X0 = sub["fiducial_ZA"].reshape(-1, sub["fiducial_ZA"].shape[-1])
sc_ = np.median(np.abs(sub["fiducial_ZA"][:100].reshape(-1, X0.shape[1])), 0)
fit_idx = sub["fiducial_ZA"][:100].reshape(-1, X0.shape[1]); test_idx = sub["fiducial_ZA"][400:].reshape(-1, X0.shape[1])
sr, kr = pc_moments(test_idx, k=7, fitX=fit_idx)
sa, ka = pc_moments(np.arcsinh(test_idx / sc_), k=7, fitX=np.arcsinh(fit_idx / sc_))
sf, kf_ = pc_moments(X0, k=7)
out["pca_subbox_fiducial_ZA"] = {"raw_fit0-99_test400-499": {"skew": sr.round(3).tolist(), "exkurt": kr.round(3).tolist()},
                                  "asinh_fit0-99_test400-499": {"skew": sa.round(3).tolist(), "exkurt": ka.round(3).tolist()},
                                  "raw_fit_all": {"skew": sf.round(3).tolist(), "exkurt": kf_.round(3).tolist()},
                                  "frac_negative_values_P2": float(np.mean(X0[:, 13:26] < 0)), "frac_negative_values_B0": float(np.mean(X0[:, 26:] < 0))}
print("PCA sub-box (fiducial_ZA): raw", sr.round(2), "| asinh", sa.round(2), flush=True)
json.dump(out, open(os.path.join(od, "nongauss.json"), "w"), indent=1)

S = out["fiducial_2LPT"]["summary"]; M = out["mahalanobis"]
Lmd = ["### 全データベクトルの非ガウス性(自動追記、scripts/fullvec_nongauss.py)", "",
       f"- 2LPT 基準点 15,000 本(誤差 歪度 {seF:.3f}・尖度 {seKF:.3f}): 歪度の絶対値の中央値 P0 {S['P0_median_abs_skew']:.3f}・P2 {S['P2_median_abs_skew']:.3f}・B0 {S['B0_median_abs_skew']:.3f}、最大 P0 {S['P0_max_abs_skew']:.2f}・P2 {S['P2_max_abs_skew']:.2f}・B0 {S['B0_max_abs_skew']:.2f}。誤差の 3 倍を超えるビンの割合 P0 {S['P0_frac_bins_abs_skew_gt_3se']:.2f}・P2 {S['P2_frac_bins_abs_skew_gt_3se']:.2f}・B0 {S['B0_frac_bins_abs_skew_gt_3se']:.2f}。図 figures/fullvec_nongauss_bins.png(P0 はガウス場の予想 2/√N と比較)。",
       f"- ZA 4 点(1,500 個): 歪度の絶対値の中央値 " + "、".join(f"{c} P0 {out[c]['median_abs_skew']['P0']:.3f}/P2 {out[c]['median_abs_skew']['P2']:.3f}/B0 {out[c]['median_abs_skew']['B0']:.3f}" for c in ZA) + "。",
       f"- 白色化後のマハラノビス距離(共分散を半分の 7,500 本で推定、残り半分で評価、2,056 次元): シミュレーション 平均 {M['sims']['mean']:.0f}・標準偏差 {M['sims']['std']:.0f}・歪度 {M['sims']['skew']:.2f}、同じ手順の正規分布 平均 {M['gauss_same_C_same_split']['mean']:.0f}・標準偏差 {M['gauss_same_C_same_split']['std']:.0f}・歪度 {M['gauss_same_C_same_split']['skew']:.2f}、KS p = {M['ks_p_sims_vs_gauss']:.3g}(半分を入れ替えて p = {M['swap_halves']['ks_p']:.3g})。",
       f"- 主成分(2LPT 基準点、上位 20): 歪度 最大 {max(map(abs, out['pca_fiducial_2LPT']['skew_fit_half'])):.2f}(当てはめた半分)/ {max(map(abs, out['pca_fiducial_2LPT']['skew_other_half'])):.2f}(残り半分)、誤差 {out['pca_fiducial_2LPT']['se_skew']:.3f}。",
       f"- 小箱の主成分の歪度の食い違い(fiducial_ZA、実現 0–99 で主成分を決め 400–499 で評価): 生データ 最大 {np.abs(sr).max():.2f}、asinh 変換後 最大 {np.abs(sa).max():.2f}。P2 の負の値の割合 {out['pca_subbox_fiducial_ZA']['frac_negative_values_P2']:.2f}、B0 の負の値の割合 {out['pca_subbox_fiducial_ZA']['frac_negative_values_B0']:.2f}。"]
open(os.path.join(od, "nongauss.md"), "w", encoding="utf-8").write("\n".join(Lmd) + "\n")
print("\n".join(Lmd))
