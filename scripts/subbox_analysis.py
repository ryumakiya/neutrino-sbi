"""Analysis of the sub-box feasibility measurements (scripts/subbox_measure.py -> runs/subbox/<set>.npz).
(1) correlation between the 8 sub-boxes of the same simulation: per data element, the correlation coefficient over
    realizations for each of the 28 sub-box pairs, averaged; effective number of independent sub-boxes per box
    N_eff = 8 / (1 + 7 rho) for P0, P2, B0 and for the compressed statistics below.
(2) shape vs volume: simple linear compressions with the same definition for the full box and a sub-box:
    t_Mnu = sum_i w_i (d_i - mean_fid,i), w_i = (dmean/dMnu)_i / var_fid,i  (dmean/dMnu from Mnu_p - fiducial_ZA),
    and the projections on the first 3 principal components of the fiducial correlation matrix.
    Skewness and excess kurtosis (bootstrap errors) of each, full box vs sub-box; for an average of n independent
    pieces skewness scales as 1/sqrt(n) and excess kurtosis as 1/n (n = 8 for a sub-box vs the full box).
(3) measurement time per realization and extrapolation to re-measuring all training data.
Writes runs/subbox/summary.json and runs/subbox/summary.md (appended to docs/worklog.md by the queue).
"""
import json
import os

import numpy as np
from scipy import stats as ss

root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "subbox")
D = {c: np.load(os.path.join(od, f"{c}.npz")) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}
nb = int(D["fiducial_ZA"]["nb"]); parts = {"P0": slice(0, nb), "P2": slice(nb, 2 * nb), "B0": slice(2 * nb, None)}
rng = np.random.default_rng(0)
res = {"n_real": int(len(D["fiducial_ZA"]["full"])), "dim": int(D["fiducial_ZA"]["full"].shape[1])}
# (1) correlations
S = D["fiducial_ZA"]["sub"]                                     # (n, 8, d)
pairs = [(a, b) for a in range(8) for b in range(a + 1, 8)]
rho = np.array([[np.corrcoef(S[:, a, j], S[:, b, j])[0, 1] for a, b in pairs] for j in range(S.shape[2])])   # (d, 28)
res["corr"] = {k: {"mean_rho": float(rho[s].mean()), "N_eff": float(8 / (1 + 7 * rho[s].mean()))} for k, s in parts.items()}
# (2) compressions
def comp_vectors(fidX, mnuX):
    mu, var = fidX.mean(0), fidX.var(0)
    w = (mnuX.mean(0) - mu) / 0.1 / var
    Z = (fidX - mu) / np.sqrt(var); ev, V = np.linalg.eigh(np.corrcoef(Z, rowvar=False)); V = V[:, ::-1][:, :3]
    return mu, var, w, V
full = {c: D[c]["full"] for c in D}; sub = {c: D[c]["sub"].reshape(-1, D[c]["sub"].shape[2]) for c in D}
out2 = {}
for scale, X in (("full_1Gpc", full), ("sub_500Mpc", sub)):
    mu, var, w, V = comp_vectors(X["fiducial_ZA"], X["Mnu_p"])
    for c in D:
        T = np.c_[(X[c] - mu) @ w, ((X[c] - mu) / np.sqrt(var)) @ V]
        grp = 8 if scale.startswith("sub") else 1
        nr = len(T) // grp; TT = T.reshape(nr, grp, -1)
        B = rng.integers(0, nr, size=(1000, nr))
        bs = np.array([np.r_[ss.skew(TT[b].reshape(-1, 4), axis=0), ss.kurtosis(TT[b].reshape(-1, 4), axis=0)] for b in B]).std(0)
        out2[f"{scale}|{c}"] = {"skew": ss.skew(T, axis=0).round(3).tolist(), "skew_se": bs[:4].round(3).tolist(),
                                "exkurt": ss.kurtosis(T, axis=0).round(3).tolist(), "exkurt_se": bs[4:].round(3).tolist()}
    # correlation of the compressed statistics between sub-boxes
    if scale.startswith("sub"):
        Ts = np.einsum("nbd,dk->nbk", D["fiducial_ZA"]["sub"] - mu, np.c_[w, V / np.sqrt(var)[:, None]])
        r = np.array([[np.corrcoef(Ts[:, a, k], Ts[:, b, k])[0, 1] for a, b in pairs] for k in range(4)]).mean(1)
        res["corr_compressed"] = {n: {"mean_rho": float(x), "N_eff": float(8 / (1 + 7 * x))} for n, x in zip(["t_Mnu", "PC1", "PC2", "PC3"], r)}
res["shape"] = out2
res["time"] = {c: {"sec_read": float(D[c]["sec_read"]), "sec_measure_full_plus_8sub": float(D[c]["sec_measure"])} for c in D}
tm = np.mean([v["sec_read"] + v["sec_measure_full_plus_8sub"] for v in res["time"].values()])
res["extrapolation"] = {"sec_per_realization_axis": float(tm),
                        "hours_all_ZA_sets_500x3": float(tm * 500 * 3 * 4 / 3600), "hours_nwLH_2000x3": float(tm * 2000 * 3 / 3600)}
json.dump(res, open(os.path.join(od, "summary.json"), "w"), indent=1)
L = ["### 箱分割の下調べ(自動追記、scripts/subbox_analysis.py)", "",
     f"- 4 セット × 実現 {res['n_real']} 本(z 方向)、全体箱(1 Gpc/h)と小箱(500 Mpc/h × 8)、P0・P2・B0、bin 13 個・三角形 {res['dim'] - 2 * nb} 個。小箱は周期境界とみなす簡易推定(端の効果あり)。",
     "- (1) 同じシミュレーションの小箱どうしの相関(要素ごとの相関係数の平均)と、1 本あたりの実効的な独立な小箱の数: "
     + "、".join(f"{k} ρ={v['mean_rho']:.3f}(N_eff {v['N_eff']:.1f})" for k, v in res["corr"].items())
     + "。圧縮した統計量: " + "、".join(f"{k} ρ={v['mean_rho']:.3f}(N_eff {v['N_eff']:.1f})" for k, v in res["corr_compressed"].items()) + "。",
     "- (2) 線形圧縮(t_Mnu = Mν 微分方向、PC1–3)の歪度 / 尖度(全体箱 → 小箱、独立なら歪度は約 2.8 倍・尖度は 8 倍に):"]
for c in D:
    a, b = out2[f"full_1Gpc|{c}"], out2[f"sub_500Mpc|{c}"]
    L.append(f"  - {c}: 歪度 " + ", ".join(f"{x:+.2f}→{y:+.2f}" for x, y in zip(a["skew"], b["skew"]))
             + f"(誤差 全体 ~{np.mean(a['skew_se']):.2f}、小箱 ~{np.mean(b['skew_se']):.2f})、尖度 " + ", ".join(f"{x:+.2f}→{y:+.2f}" for x, y in zip(a["exkurt"], b["exkurt"])))
L.append(f"- (3) 1 本・1 方向あたり 読み込み+測定(全体箱+小箱 8 個、GPU)約 {tm:.1f} 秒。ZA 4 セット 500 本 × 3 方向の測り直しは約 {res['extrapolation']['hours_all_ZA_sets_500x3']:.1f} 時間、nwLH 2,000 本 × 3 方向は約 {res['extrapolation']['hours_nwLH_2000x3']:.1f} 時間(ハローが手元にあるもの)。")
open(os.path.join(od, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
