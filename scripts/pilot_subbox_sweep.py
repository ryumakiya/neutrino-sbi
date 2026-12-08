"""Sub-box NLE, flow-setting sweep for the PCA compression (does any setting reach the acceptance criterion A?),
plus a diagnosis of why the LIN-compression NLE fitted worse than a Gaussian with the same moments.
Data, splits, compressions and the judgement are those of scripts/pilot_subbox_nle.py (ZA points, 2,400 held-out
samples per point; classifier test with 20 permutations, so p >= 0.048).
Variants (zuko, all trained on the NLE split unless stated):
  base     MAF 5 x [64,64], context 7 params, patience 40 (as the pilot)
  big      MAF 8 x [128,128]
  long     MAF 5 x [64,64], lr 5e-4, patience 150
  nsf      NSF 8 bins, 5 x [64,64]
  ens5     5 x base with different seeds, equal mixture
  za_mnu   MAF 5 x [64,64] trained on the ZA points only, context = Mnu
  za_mnu_big  MAF 8 x [128,128], ZA points only, context = Mnu
LIN diagnosis (base flow on LIN): mean / covariance of the flow's draws vs the test sims and vs the NLE-split sims of
each point, and mean held-out log p under the flow, a Gaussian with the flow's moments, a Gaussian with the
NLE-split moments.
Output: runs/subbox_nle/sweep.json, sweep.md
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



def train(T_n, C_n, kind="maf", nt=5, hf=(64, 64), lr=1e-3, patience=40, seed=0, bins=8):
    ctx = torch.as_tensor(C_n, dtype=torch.float32, device=dev); tmu, tsd = T_n.mean(0), T_n.std(0)
    Xt = torch.as_tensor((T_n - tmu) / tsd, dtype=torch.float32, device=dev)
    torch.manual_seed(seed)
    if kind == "maf":
        flow = zuko.flows.MAF(7, C_n.shape[1], transforms=nt, hidden_features=list(hf))
    else:
        flow = zuko.flows.NSF(7, C_n.shape[1], bins=bins, transforms=nt, hidden_features=list(hf))
    flow = flow.to(dev)
    p = torch.randperm(len(Xt)); nvv = len(Xt) // 10; vi, ti = p[:nvv], p[nvv:]
    opt = torch.optim.Adam(flow.parameters(), lr=lr); best, state, wait = np.inf, None, 0
    for ep in range(3000):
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
            if wait > patience:
                break
    flow.load_state_dict(state); flow.eval()
    return flow, tmu, tsd, best, ep + 1


class Mix:
    def __init__(self, parts, ctxf):
        self.parts, self.ctxf = parts, ctxf

    @torch.no_grad()
    def sample(self, m, n):
        c = torch.as_tensor(self.ctxf(m), dtype=torch.float32, device=dev); k = len(self.parts)
        return np.concatenate([f(c).sample((n // k,))[:, 0].cpu().numpy() * sd + mu for f, mu, sd in self.parts])

    @torch.no_grad()
    def logp(self, x, m):
        c = torch.as_tensor(self.ctxf(m), dtype=torch.float32, device=dev).expand(len(x), -1)
        lp = torch.stack([f(c).log_prob(torch.as_tensor((x - mu) / sd, dtype=torch.float32, device=dev)) - float(np.log(sd).sum())
                          for f, mu, sd in self.parts])
        return (torch.logsumexp(lp, 0) - np.log(len(self.parts))).cpu().numpy()


ctx7 = lambda m: ynorm(np.r_[FID[:5], m, -1.0])[None]
ctxm = lambda m: np.array([[m / 0.4]])
TZA = lambda cf: (np.concatenate([cf(X[c]["nle"]) for c in ZA]), np.concatenate([np.full((len(X[c]["nle"]), 1), m / 0.4) for c, m in ZA.items()]))
res = {"sweep": {}, "lin_diag": {}}
cf = comp["PCA"]; T_n = cf(Xn); C_n = ynorm(Tn); T_test = {c: cf(X[c]["test"]) for c in ZA}; SE = {c: gboot(T_test[c]) for c in ZA}
Tz, Cz = TZA(cf)
V = {"base": lambda: [train(T_n, C_n)[:3]],
     "big": lambda: [train(T_n, C_n, nt=8, hf=(128, 128))[:3]],
     "long": lambda: [train(T_n, C_n, lr=5e-4, patience=150)[:3]],
     "nsf": lambda: [train(T_n, C_n, kind="nsf")[:3]],
     "ens5": lambda: [train(T_n, C_n, seed=s)[:3] for s in range(5)],
     "za_mnu": lambda: [train(Tz, Cz)[:3]],
     "za_mnu_big": lambda: [train(Tz, Cz, nt=8, hf=(128, 128))[:3]]}
for name, mk in V.items():
    try:
        parts = mk(); M = Mix(parts, ctxm if name.startswith("za") else ctx7)
        row = {}
        for c, m in ZA.items():
            xm = M.sample(m, 20000); row[c] = judge(T_test[c], xm, M.logp(T_test[c], m), M.logp(xm[:5000], m), SE[c])
        row["all_pass"] = all(row[c]["pass"] for c in ZA)
        res["sweep"][name] = row
        print(name, " | ".join(f"{c}: {row[c]['n_abs_z_gt2']}/{row[c]['holm']}/{row[c]['c2st_p']:.2f}/{row[c]['loglik_ks_p']:.3f}/{row[c]['max_abs_dmean']:.2f}" for c in ZA),
              "ALL PASS" if row["all_pass"] else "", flush=True)
    except Exception as e:
        res["sweep"][name] = {"error": repr(e)}; print(name, "failed", repr(e), flush=True)
    json.dump(res, open(os.path.join(od, "sweep.json"), "w"), indent=1)

# LIN diagnosis
cf = comp["LIN"]; T_nL = cf(Xn); fl, mu, sd, _, _ = train(T_nL, C_n); M = Mix([(fl, mu, sd)], ctx7)
for c, m in ZA.items():
    tt = cf(X[c]["test"]); tn = cf(X[c]["nle"]); xm = M.sample(m, 20000)
    Ct, Cm = np.cov(tt, rowvar=False), np.cov(xm, rowvar=False)
    ev = np.sort(np.linalg.eigvals(np.linalg.solve(Ct, Cm)).real)
    gm = ss.multivariate_normal(xm.mean(0), Cm); gn = ss.multivariate_normal(tn.mean(0), np.cov(tn, rowvar=False))
    res["lin_diag"][c] = {"dmean_flow_vs_test_over_sigma": ((xm.mean(0) - tt.mean(0)) / tt.std(0)).round(2).tolist(),
                          "dmean_nlesplit_vs_test_over_sigma": ((tn.mean(0) - tt.mean(0)) / tt.std(0)).round(2).tolist(),
                          "eig_Ctest^-1_Cflow": ev.round(3).tolist(),
                          "mean_logp_test": {"flow": float(M.logp(tt, m).mean()), "gauss_flow_moments": float(gm.logpdf(tt).mean()),
                                             "gauss_nlesplit_moments": float(gn.logpdf(tt).mean())}}
    print("LIN", c, json.dumps(res["lin_diag"][c]), flush=True)
json.dump(res, open(os.path.join(od, "sweep.json"), "w"), indent=1)
L = ["### 小箱 NLE: PCA 圧縮での流れモデルの設定の比較(自動追記、scripts/pilot_subbox_sweep.py)", "",
     "各点: 2σ 超の数 / Holm 補正後も有意な数 / 分類器 p / 対数尤度 KS p / 平均のずれ(σ)。合格は 2σ 超 ≤2、Holm 0、分類器 p>0.05、KS p>0.05、平均 <0.2σ。", "",
     "| 設定 | " + " | ".join(ZA) + " | 全点合格 |", "|---" * (len(ZA) + 2) + "|"]
for name, row in res["sweep"].items():
    if "error" in row:
        L.append(f"| {name} | 失敗 {row['error'][:60]} |"); continue
    L.append(f"| {name} | " + " | ".join(f"{row[c]['n_abs_z_gt2']}/{row[c]['holm']}/{row[c]['c2st_p']:.2f}/{row[c]['loglik_ks_p']:.2f}/{row[c]['max_abs_dmean']:.2f}" for c in ZA)
             + f" | {'合格' if row['all_pass'] else '不合格'} |")
L.append(""); L.append("- LIN の診断(判定データでの 1 個あたりの平均対数尤度: 流れ / 流れと同じ平均・共分散の正規分布 / NLE 学習分の平均・共分散の正規分布、と流れの共分散の固有値の比):")
for c, d in res["lin_diag"].items():
    q = d["mean_logp_test"]
    L.append(f"  - {c}: {q['flow']:.3f} / {q['gauss_flow_moments']:.3f} / {q['gauss_nlesplit_moments']:.3f}、固有値比 {d['eig_Ctest^-1_Cflow'][0]:.2f}–{d['eig_Ctest^-1_Cflow'][-1]:.2f}、平均のずれ最大 {max(map(abs, d['dmean_flow_vs_test_over_sigma'])):.2f}σ")
open(os.path.join(od, "sweep.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
