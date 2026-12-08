"""Sub-box (500 Mpc/h) NLE pilot: can a flow learn the shape of p(t|theta) when each simulation gives 3 axes x 8
sub-boxes? (small test; production networks untouched)

Data: runs/subbox_all/<set>.npz (P0, P2, B0; 13 bins, 294 triangles; LOS rotated to z), x -> asinh(x / s)
(s = median |x| of the fiducial_ZA compressor realizations), standardized.
Splits by REALIZATION (all axes and sub-boxes of one simulation on the same side):
  ZA sets (fiducial_ZA, Mnu_p/pp/ppp): 0-99 compression, 100-399 NLE, 400-499 test (2,400 samples per point)
  nwLH: the production split (summaries_nwlh.npz: ctr -> compression, ntr -> NLE, te unused)
Compressions to 7 numbers (fitted on the compression split only):
  LIN  linear least squares of the normalized parameters on the data (ridge 1e-3), a global linear (MOPED-like)
       compression (sub-box +/- derivative sets do not exist, so a local MOPED is not available)
  PCA  first 7 principal components of the standardized fiducial_ZA compression data
  MLP  the production compressor recipe (MSE regression MLP)
Power check (before any NLE): at each ZA point, held-out test sims (2,400) vs Gaussian draws with the same mean /
covariance: skewness / kurtosis z (bootstrap over realizations), classifier two-sample test (5-fold, grouped by
realization), log-likelihood KS. Plus a synthetic check: Gaussian samples given a skewness of 0.1 in one component
(sinh-arcsinh) at the same sample size and the same realization grouping (24 correlated samples per realization is
approximated by 2,400 independent ones) -- fraction of 50 trials in which each test rejects at 5 %.
NLE: one zuko MAF (5 transforms, 64-64) per compression on the NLE split (nwLH ntr + ZA 100-399), context = 7 normalized
parameters; judged at the 4 ZA points on the test sims with criterion A (|z|>2 count of 14, Holm, classifier p,
log-likelihood KS p, mean / covariance), next to a Gaussian with the NLE-split moments of that point.
Output: runs/subbox_nle/result.json and summary.md.
"""
import json
import os

import numpy as np
import torch
import zuko
from scipy import stats as ss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from neutrino_sbi.compression import train_compressor
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW

torch.set_num_threads(2)
root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "subbox_nle"); os.makedirs(od, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = 0.0
rng = np.random.default_rng(0)
G = 24                                                                  # samples per realization (3 axes x 8 sub-boxes)


def flat(z):                                                           # (n, 3, 8, d) -> (n*24, d)
    return z.reshape(-1, z.shape[-1])


Z = {c: np.load(os.path.join(root, "runs", "subbox_all", f"{c}.npz")) for c in list(ZA) + ["latin_hypercube_nwLH"]}
for c in ZA:
    assert list(Z[c]["real"]) == list(range(500)), c
raw = {c: Z[c]["sub"] for c in ZA}
s_scale = np.median(np.abs(flat(raw["fiducial_ZA"][:100])), 0)
tf = lambda x: np.arcsinh(x / s_scale)
part = {"comp": slice(0, 100), "nle": slice(100, 400), "test": slice(400, 500)}
X = {c: {k: flat(tf(raw[c][s])) for k, s in part.items()} for c in ZA}
S = np.load(os.path.join(root, "runs", "nle", "pkbk_mlp_wfixed_local300_asinh_planck", "summaries_nwlh.npz"))
nw = Z["latin_hypercube_nwLH"]; idx = {int(r): j for j, r in enumerate(nw["real"])}
def nw_part(sims_sel):
    js = [idx[int(s)] for s in sims_sel if int(s) in idx]
    return flat(tf(nw["sub"][js])), np.repeat(nw["theta"][js], G, 0)
Xc_nw, Tc_nw = nw_part(S["sims"][S["ctr"]]); Xn_nw, Tn_nw = nw_part(S["sims"][S["ntr"]])
th_of = lambda m, n: np.tile(np.r_[FID[:5], m, -1.0], (n, 1))
Xc = np.concatenate([Xc_nw] + [X[c]["comp"] for c in ZA]); Tc = np.concatenate([Tc_nw] + [th_of(m, len(X[c]["comp"])) for c, m in ZA.items()])
Xn = np.concatenate([Xn_nw] + [X[c]["nle"] for c in ZA]); Tn = np.concatenate([Tn_nw] + [th_of(m, len(X[c]["nle"])) for c, m in ZA.items()])
fmu, fsd = Xc.mean(0), Xc.std(0)
std = lambda x: (x - fmu) / fsd
ynorm = lambda t: (t - lo) / (hi - lo) * 2 - 1
print(f"compression set {len(Xc)}, NLE set {len(Xn)}, test {len(X['fiducial_ZA']['test'])} per point, dim {Xc.shape[1]}", flush=True)

# ---------------- compressions ----------------
A = np.c_[np.ones(len(Xc)), std(Xc)]
W = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ ynorm(Tc))
comp = {"LIN": lambda x: np.c_[np.ones(len(x)), std(x)] @ W}
F = std(X["fiducial_ZA"]["comp"]); ev, V = np.linalg.eigh(np.cov(F, rowvar=False)); V = V[:, ::-1][:, :7]
comp["PCA"] = lambda x: std(x) @ V
pv = np.random.default_rng(1).permutation(len(Xc)); nv = len(Xc) // 8
mnet, _ = train_compressor(std(Xc[pv[nv:]]), ynorm(Tc[pv[nv:]]), std(Xc[pv[:nv]]), ynorm(Tc[pv[:nv]]), device=dev); mnet.eval()
def mlp(x):
    with torch.no_grad():
        return mnet(torch.as_tensor(std(x), dtype=torch.float32, device=dev)).cpu().numpy()
comp["MLP"] = mlp


# ---------------- tests ----------------
def gboot(t, nb=500):
    n = len(t) // G; tt = t.reshape(n, G, -1); B = rng.integers(0, n, size=(nb, n))
    k = t.shape[1]
    return np.array([np.r_[ss.skew(tt[b].reshape(-1, k), axis=0), ss.kurtosis(tt[b].reshape(-1, k), axis=0)] for b in B]).std(0)


def c2st(sims, model, nperm=20):
    n = len(sims); Xc_ = np.r_[sims, model[:n]]; yc = np.r_[np.zeros(n), np.ones(n)]
    grp = np.r_[np.arange(n) // G, rng.integers(0, n // G, n) + n // G + 1]
    clf = make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    cv = GroupKFold(5)
    acc = cross_val_score(clf, Xc_, yc, cv=cv, groups=grp).mean()
    accp = [cross_val_score(clf, Xc_, rng.permutation(yc), cv=cv, groups=grp).mean() for _ in range(nperm)]
    return float(acc), float((np.sum(np.array(accp) >= acc) + 1) / (nperm + 1))


def judge(t_test, xm, lp_sims, lp_model, se):
    k = t_test.shape[1]
    z = np.r_[(ss.skew(xm, axis=0) - ss.skew(t_test, axis=0)) / se[:k], (ss.kurtosis(xm, axis=0) - ss.kurtosis(t_test, axis=0)) / se[k:]]
    pz = np.sort(2 * ss.norm.sf(np.abs(z))); holm = 0
    for i, q in enumerate(pz):
        if q <= 0.05 / (len(pz) - i):
            holm += 1
        else:
            break
    acc, pc = c2st(t_test, xm[rng.permutation(len(xm))])
    pks = float(ss.ks_2samp(lp_sims, lp_model).pvalue)
    dmu = (xm.mean(0) - t_test.mean(0)) / t_test.std(0)
    return {"n_abs_z_gt2": int((np.abs(z) > 2).sum()), "holm": holm, "z": z.round(1).tolist(), "c2st_acc": round(acc, 3), "c2st_p": round(pc, 3),
            "loglik_ks_p": round(pks, 4), "max_abs_dmean": round(float(np.abs(dmu).max()), 3),
            "pass": bool((np.abs(z) > 2).sum() <= 2 and holm == 0 and pc > 0.05 and pks > 0.05 and np.abs(dmu).max() < 0.2)}


res = {"n_test_per_point": len(X["fiducial_ZA"]["test"]), "compressions": {}}
# synthetic power check: skewness 0.1 in one component
def sas(n, eps):
    y = rng.standard_normal((n, 7)); y[:, 0] = np.sinh((np.arcsinh(y[:, 0]) + eps)); return (y - y.mean(0)) / y.std(0)
eps01 = 0.06                                                            # gives skewness ~0.1 (printed below)
sk_syn = float(ss.skew(sas(200000, eps01)[:, 0]))
rej = {"skew_z": 0, "c2st": 0, "loglik_ks": 0}
for trial in range(20):
    a = sas(2400, eps01); b = rng.standard_normal((20000, 7))
    se = gboot(a) if False else np.r_[np.full(7, np.sqrt(6 / 2400)), np.full(7, np.sqrt(24 / 2400))]
    rej["skew_z"] += int(abs(ss.skew(a[:, 0]) / se[0]) > 2)
    acc, pc = c2st(a, b, nperm=10); rej["c2st"] += int(pc <= 0.05 * 2)          # p resolution 1/11
    rej["loglik_ks"] += int(ss.ks_2samp(ss.norm.logpdf(a).sum(1), ss.norm.logpdf(b[:5000]).sum(1)).pvalue < 0.05)
res["synthetic_power_skew0.1"] = {"skew": round(sk_syn, 3), "rejection_fraction_of_20": {k: v / 20 for k, v in rej.items()},
                                  "note": "independent samples; the real test sims are grouped by 24 per realization (sub-boxes nearly independent)"}
print("synthetic power (skew", round(sk_syn, 3), "):", res["synthetic_power_skew0.1"]["rejection_fraction_of_20"], flush=True)

for cname, cf in comp.items():
    T_n = cf(Xn); T_test = {c: cf(X[c]["test"]) for c in ZA}; T_nle_pt = {c: cf(X[c]["nle"]) for c in ZA}
    row = {"power_gauss": {}, "nle": {}, "gauss_nle_moments": {}}
    # flow on the NLE split
    ctx = torch.as_tensor(ynorm(Tn), dtype=torch.float32, device=dev); tmu, tsd = T_n.mean(0), T_n.std(0)
    Xt = torch.as_tensor((T_n - tmu) / tsd, dtype=torch.float32, device=dev)
    torch.manual_seed(0); flow = zuko.flows.MAF(7, 7, transforms=5, hidden_features=[64, 64]).to(dev)
    p = torch.randperm(len(Xt)); nvv = len(Xt) // 10; vi, ti = p[:nvv], p[nvv:]
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3); best, state, wait = np.inf, None, 0
    for ep in range(2000):
        flow.train()
        for b in ti[torch.randperm(len(ti))].split(512):
            loss = -flow(ctx[b]).log_prob(Xt[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        flow.eval()
        with torch.no_grad():
            vl = -flow(ctx[vi]).log_prob(Xt[vi]).mean().item()
        if vl < best - 1e-5:
            best, wait, state = vl, 0, {k: v.clone() for k, v in flow.state_dict().items()}
        else:
            wait += 1
            if wait > 40:
                break
    flow.load_state_dict(state); flow.eval(); row["flow_epochs"] = ep + 1; row["flow_val_loss"] = best
    for c, m in ZA.items():
        tt = T_test[c]; se = gboot(tt)
        cc = torch.as_tensor(ynorm(np.r_[FID[:5], m, -1.0])[None], dtype=torch.float32, device=dev)
        with torch.no_grad():
            xm = flow(cc).sample((20000,))[:, 0].cpu().numpy() * tsd + tmu
            lpf = lambda x: flow(cc.expand(len(x), 7)).log_prob(torch.as_tensor((x - tmu) / tsd, dtype=torch.float32, device=dev)).cpu().numpy()
            row["nle"][c] = judge(tt, xm, lpf(tt), lpf(xm[:5000]), se)
        # Gaussian with the test sims' own moments (power check) and with the NLE-split moments of the point
        for key, ref in (("power_gauss", tt), ("gauss_nle_moments", T_nle_pt[c])):
            g = ss.multivariate_normal(ref.mean(0), np.cov(ref, rowvar=False))
            xg = g.rvs(20000, random_state=1)
            row[key][c] = judge(tt, xg, g.logpdf(tt), g.logpdf(xg[:5000]), se)
        row.setdefault("sims_skew", {})[c] = ss.skew(tt, axis=0).round(3).tolist()
        print(cname, c, "| sims skew", np.round(ss.skew(tt, axis=0), 2), "| NLE", {k: row["nle"][c][k] for k in ("n_abs_z_gt2", "holm", "c2st_acc", "c2st_p", "loglik_ks_p", "max_abs_dmean", "pass")},
              "| Gauss(test moments)", {k: row["power_gauss"][c][k] for k in ("n_abs_z_gt2", "holm", "c2st_p", "loglik_ks_p", "pass")}, flush=True)
    res["compressions"][cname] = row
    json.dump(res, open(os.path.join(od, "result.json"), "w"), indent=1)

L = ["### 小箱での NLE の試験(自動追記、scripts/pilot_subbox_nle.py)", "",
     f"- 判定用データ: ZA 各点 {res['n_test_per_point']} 個(実現 400–499 × 3 方向 × 小箱 8 個)。圧縮・NLE・判定は実現単位で分離。",
     f"- 合成データでの検出力(歪度 {res['synthetic_power_skew0.1']['skew']} の 1 成分、2,400 個、20 回): 棄却率 " + ", ".join(f"{k} {v:.2f}" for k, v in res["synthetic_power_skew0.1"]["rejection_fraction_of_20"].items()),
     "", "| 圧縮 | 点 | シミュレーションの歪度(最大) | 正規分布(判定データの平均・共分散)の判定: |z|>2 / Holm / 分類器 p / KS p | NLE: |z|>2 / Holm / 分類器 正解率 (p) / KS p / 平均のずれ | NLE 合格 |", "|---|---|---|---|---|---|"]
for cname, row in res["compressions"].items():
    for c in ZA:
        g, n = row["power_gauss"][c], row["nle"][c]
        L.append(f"| {cname} | {c} | {max(map(abs, row['sims_skew'][c])):.2f} | {g['n_abs_z_gt2']}/{g['holm']}/{g['c2st_p']:.2f}/{g['loglik_ks_p']:.3f} | "
                 f"{n['n_abs_z_gt2']}/{n['holm']}/{n['c2st_acc']:.3f} ({n['c2st_p']:.2f})/{n['loglik_ks_p']:.3f}/{n['max_abs_dmean']:.2f} | {'合格' if n['pass'] else '不合格'} |")
open(os.path.join(od, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
