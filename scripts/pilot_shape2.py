"""Shape learning, round 2 (small test; production networks untouched). Goal: a likelihood whose SHAPE of p(t|theta)
matches the simulations, judged on held-out simulations with enough power.

Shape = distribution of the whitened residual r of the compressed summaries t (production compressor).
Training data (ZA world only; no 2LPT in training):
  ZA4    : fiducial_ZA, Mnu_p/pp/ppp, realizations 150-399 x 3 axes (0-149 trained the compressor), each whitened
           with its own empirical mean / Cholesky factor
  ZA4+nw : the above + the nwLH NLE-training sims whitened with a stage-1 Gaussian core (mean MLP + Cholesky MLP of theta)
Shape models (zuko, trained on GPU, 10 % validation, early stopping):
  M1     MAF (5 transforms, 64-64), Gaussian base, context = Mnu
  M1t    as M1 with a Student-t base (learnable degrees of freedom per dimension)
  N1     neural spline flow (8 bins), context = Mnu, inputs scaled by 1/2 (tails out to |r| = 10 inside the spline)
  S1     per-component sinh-arcsinh, skew and tail parameters linear in Mnu, L2-regularized towards the Gaussian
  M1nw   M1 trained on ZA4+nw (nwLH context = its Mnu)
  M7nw   MAF, context = all 7 parameters, trained on ZA4+nw
References: G (Gaussian shape) and PROD (production NLE draws, whitened with their own moments).
Judgement (shape only; held-out sims whitened with their own moments vs model draws whitened with theirs):
  primary   fiducial 2LPT sims 12,000-14,999 (3,000, z axis; never used) at Mnu = 0
            pass: |z|>2 among the 14 skewness/kurtosis z <= 1, no Holm-significant difference, classifier test p > 0.05,
                  log-likelihood KS p > 0.05
  secondary the 4 ZA points, realizations 400-499 x 3 axes (300)
            pass: at every point |z|>2 <= 2 of 14, no Holm-significant difference, classifier p > 0.05, KS p > 0.05
  power     G and PROD must FAIL the primary test (otherwise the test is not informative)
Outputs: runs/shape2/<stat>/result.json and summary.md (appended to docs/worklog.md by the queue).
Usage: python pilot_shape2.py <stat>
"""
import json
import os
import sys

import numpy as np
import torch
import zuko
from scipy import stats as ss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW

torch.set_num_threads(2)
SMOKE = bool(os.environ.get("SMOKE"))   # quick functional test
st = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
od = os.path.join(root, "runs", "shape2_smoke" if SMOKE else "shape2", st); os.makedirs(od, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
Cp = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
cnet = MLPCompressor(Cp["feat_mu"].shape[0], 7); cnet.load_state_dict(Cp["net"]); cnet.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = 0.0
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
rng = np.random.default_rng(0)


def t_of(c, idx, axes=(0, 1, 2)):
    X = np.arcsinh(load_official(c, idx, axes, stats) / scale)
    with torch.no_grad():
        return cnet(torch.as_tensor((X - Cp["feat_mu"]) / Cp["feat_sd"], dtype=torch.float32)).numpy()


def whiten_own(t):
    L = np.linalg.cholesky(np.cov(t, rowvar=False))
    return np.linalg.solve(L, (t - t.mean(0)).T).T


TR = {c: whiten_own(t_of(c, range(150, 400))) for c in ZA}
TE = {c: whiten_own(t_of(c, range(400, 500))) for c in ZA}
TE["fiducial_2LPT"] = whiten_own(np.load(os.path.join(run, "gauss_cache.npz"))["t_cov"][12000:])
NAX = {c: 3 for c in ZA}; NAX["fiducial_2LPT"] = 1
MNU = dict(ZA); MNU["fiducial_2LPT"] = 0.0
th_pts = np.concatenate([np.tile(np.r_[FID[:5], m, -1.0], (len(TR[c]), 1)) for c, m in ZA.items()])
r_pts = np.concatenate([TR[c] for c in ZA])

# stage-1 Gaussian core for the nwLH residuals (same recipe as pilot_shared_shape.py)
S = np.load(os.path.join(run, "summaries_nwlh.npz"))
th1 = np.concatenate([S["theta"][S["ntr"]]] + [np.tile(np.r_[FID[:5], m, -1.0], (750, 1)) for m in ZA.values()])
t1 = np.concatenate([S["t"][S["ntr"]]] + [t_of(c, range(150, 400)) for c in ZA])
u = lambda th: torch.as_tensor((np.atleast_2d(th) - lo) / (hi - lo) * 2 - 1, dtype=torch.float32)
tm, tsd = t1.mean(0), t1.std(0)
U, Y = u(th1), torch.as_tensor((t1 - tm) / tsd, dtype=torch.float32)
g = torch.Generator().manual_seed(0); pp = torch.randperm(len(U), generator=g); nv = len(U) // 8; va, trn = pp[:nv], pp[nv:]


def fit(model, lossf, lr=3e-3, patience=200):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5); best, state, wait = np.inf, None, 0
    for ep in range(3 if SMOKE else 5000):
        model.train()
        for b in trn[torch.randperm(len(trn), generator=g)].split(256):
            loss = lossf(b); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(va).item()
        if vl < best - 1e-6:
            best, wait, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait > patience:
                break
    model.load_state_dict(state); model.eval()


torch.manual_seed(0)
em = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 7))
fit(em, lambda b: ((em(U[b]) - Y[b]) ** 2).mean())
with torch.no_grad():
    R = Y - em(U)
TRI = torch.tril_indices(7, 7, -1)


class CholNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 28))
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        o = self.f(x); L = torch.zeros(len(x), 7, 7)
        L[:, range(7), range(7)] = torch.exp(o[:, :7] + float(np.log(0.6))); L[:, TRI[0], TRI[1]] = o[:, 7:]
        return L


cn = CholNet()
fit(cn, lambda b: (0.5 * (torch.linalg.solve_triangular(cn(U[b]), R[b][..., None], upper=False)[..., 0] ** 2).sum(1)
                   + torch.log(torch.diagonal(cn(U[b]), dim1=1, dim2=2)).sum(1)).mean(), lr=1e-3)
with torch.no_grad():
    xn = u(S["theta"][S["ntr"]]); Ln = cn(xn).numpy() * tsd[None, :, None]; mn = em(xn).numpy() * tsd + tm
r_nw = np.linalg.solve(Ln, (S["t"][S["ntr"]] - mn)[..., None])[..., 0]
th_nw = S["theta"][S["ntr"]]


# ---------------- shape models ----------------
class StudentTBase(zuko.flows.LazyDistribution):
    def __init__(self, d=7):
        super().__init__(); self.raw = nn.Parameter(torch.full((d,), 1.5))

    def forward(self, c=None):
        df = 2.5 + nn.functional.softplus(self.raw) * 10
        sc = torch.sqrt((df - 2) / df)                                     # unit variance
        return torch.distributions.Independent(torch.distributions.StudentT(df, torch.zeros_like(df), sc), 1)


def ctx_of(th, kind):
    th = np.atleast_2d(th)
    return (th[:, 5:6] / 0.4) if kind == "mnu" else ((th - lo) / (hi - lo) * 2 - 1)


def train_flow(flow, r, c, inscale=1.0):
    flow = flow.to(dev)
    X = torch.as_tensor(r / inscale, dtype=torch.float32, device=dev); C = torch.as_tensor(c, dtype=torch.float32, device=dev)
    p = torch.randperm(len(X)); nvv = len(X) // 10; vi, ti = p[:nvv], p[nvv:]
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3); best, state, wait = np.inf, None, 0
    for ep in range(2 if SMOKE else 3000):
        flow.train()
        for b in ti[torch.randperm(len(ti))].split(256):
            loss = -flow(C[b]).log_prob(X[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        flow.eval()
        with torch.no_grad():
            vl = -flow(C[vi]).log_prob(X[vi]).mean().item()
        if vl < best - 1e-5:
            best, wait, state = vl, 0, {k: v.clone() for k, v in flow.state_dict().items()}
        else:
            wait += 1
            if wait > 50:
                break
    flow.load_state_dict(state); flow.eval()
    ls = 7 * np.log(inscale)

    def sample(th, n, kind_th):
        with torch.no_grad():
            cc = torch.as_tensor(ctx_of(th, kind_th), dtype=torch.float32, device=dev)
            return flow(cc).sample((n,))[:, 0].cpu().numpy() * inscale

    def logp(r, th, kind_th):
        with torch.no_grad():
            cc = torch.as_tensor(np.repeat(ctx_of(th, kind_th), len(r), 0), dtype=torch.float32, device=dev)
            return flow(cc).log_prob(torch.as_tensor(r / inscale, dtype=torch.float32, device=dev)).cpu().numpy() - ls
    return sample, logp, best, ep + 1


models = {}
c_pts1 = ctx_of(th_pts, "mnu")
torch.manual_seed(1)
models["M1"] = train_flow(zuko.flows.MAF(7, 1, transforms=5, hidden_features=[64, 64]), r_pts, c_pts1) + ("mnu",)
torch.manual_seed(1)
maf = zuko.flows.MAF(7, 1, transforms=5, hidden_features=[64, 64])
models["M1t"] = train_flow(zuko.flows.Flow(maf.transform, StudentTBase()), r_pts, c_pts1) + ("mnu",)
torch.manual_seed(1)
models["N1"] = train_flow(zuko.flows.NSF(7, 1, bins=8, transforms=5, hidden_features=[64, 64]), r_pts, c_pts1, inscale=2.0) + ("mnu",)
torch.manual_seed(1)
models["M1nw"] = train_flow(zuko.flows.MAF(7, 1, transforms=5, hidden_features=[64, 64]), np.r_[r_pts, r_nw],
                            np.r_[c_pts1, ctx_of(th_nw, "mnu")]) + ("mnu",)
torch.manual_seed(1)
models["M7nw"] = train_flow(zuko.flows.MAF(7, 7, transforms=5, hidden_features=[64, 64]), np.r_[r_pts, r_nw],
                            np.r_[ctx_of(th_pts, "all"), ctx_of(th_nw, "all")]) + ("all",)
# S1: sinh-arcsinh, parameters linear in Mnu, L2 towards Gaussian
W = nn.Linear(1, 28); nn.init.zeros_(W.weight); nn.init.zeros_(W.bias)


def sas_lp(r, x):
    o = W(x).view(-1, 4, 7); xi, eta, eps, de = o[:, 0], torch.exp(o[:, 1]), o[:, 2], torch.exp(o[:, 3])
    z = (r - xi) / eta; a = de * torch.asinh(z) - eps; y = torch.sinh(a)
    return (-0.5 * y ** 2 - 0.5 * np.log(2 * np.pi) + torch.log(de) + torch.log(torch.cosh(a)) - 0.5 * torch.log1p(z ** 2) - torch.log(eta)).sum(1)


Xr, Xc = torch.as_tensor(r_pts, dtype=torch.float32), torch.as_tensor(c_pts1, dtype=torch.float32)
opt = torch.optim.Adam(W.parameters(), lr=1e-2)
for it in range(10 if SMOKE else 3000):
    loss = -sas_lp(Xr, Xc).mean() + 1e-3 * (W.weight ** 2).sum(); opt.zero_grad(); loss.backward(); opt.step()


def sas_sample(th, n, kind):
    with torch.no_grad():
        o = W(torch.as_tensor(ctx_of(th, "mnu"), dtype=torch.float32)).view(-1, 4, 7)
        y = torch.randn(n, 7)
        return (o[:, 0] + torch.exp(o[:, 1]) * torch.sinh((torch.asinh(y) + o[:, 2]) / torch.exp(o[:, 3]))).numpy()


models["S1"] = (sas_sample, lambda r, th, kind: sas_lp(torch.as_tensor(r, dtype=torch.float32),
                torch.as_tensor(np.repeat(ctx_of(th, "mnu"), len(r), 0), dtype=torch.float32)).detach().numpy(), float(loss), 3000, "mnu")
models["G"] = (lambda th, n, k: rng.standard_normal((n, 7)), lambda r, th, k: ss.norm.logpdf(r).sum(1), 0.0, 0, "mnu")
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False); ests = [e.eval() for e in E["estimators"]]


def prod_sample(th, n, k):
    with torch.no_grad():
        x = np.concatenate([e.sample((n // 5,), condition=torch.as_tensor(np.atleast_2d(th), dtype=torch.float32))[:, 0].numpy() for e in ests])
    return whiten_own(x)


models["PROD"] = (prod_sample, None, 0.0, 0, "all")


# ---------------- judgement ----------------
def boot(t, na, nb=1000):
    nr = len(t) // na; tt = t[: nr * na].reshape(nr, na, -1); B = rng.integers(0, nr, size=(nb, nr))
    return np.array([np.r_[ss.skew(tt[b].reshape(-1, 7), axis=0), ss.kurtosis(tt[b].reshape(-1, 7), axis=0)] for b in B]).std(0)


def c2st(a, b, nperm=2 if SMOKE else 30):
    n = min(len(a), len(b)); Xc = np.r_[a[:n], b[:n]]; yc = np.r_[np.zeros(n), np.ones(n)]
    clf = make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    acc = cross_val_score(clf, Xc, yc, cv=5).mean()
    accp = [cross_val_score(clf, Xc, rng.permutation(yc), cv=5).mean() for _ in range(nperm)]
    return float(acc), float((np.sum(np.array(accp) >= acc) + 1) / (nperm + 1))


SE = {c: boot(TE[c], NAX[c]) for c in TE}
res = {"stat": st, "models": {}}
for name, (smp, lpf, vl, ep, kind) in models.items():
    row = {"val_loss": vl, "epochs": ep}
    for c in TE:
        th = np.r_[FID[:5], MNU[c], -1.0]
        xm = whiten_own(smp(th, 20000, kind)); rt = TE[c]
        z = np.r_[(ss.skew(xm, axis=0) - ss.skew(rt, axis=0)) / SE[c][:7], (ss.kurtosis(xm, axis=0) - ss.kurtosis(rt, axis=0)) / SE[c][7:]]
        pz = np.sort(2 * ss.norm.sf(np.abs(z))); holm = 0
        for i, q in enumerate(pz):
            if q <= 0.05 / (14 - i):
                holm += 1
            else:
                break
        acc, pc = c2st(rt, xm[rng.permutation(len(xm))])
        pks = float(ss.ks_2samp(lpf(rt, th, kind), lpf(xm[:5000], th, kind)).pvalue) if lpf is not None else float("nan")
        row[c] = {"n_abs_z_gt2": int((np.abs(z) > 2).sum()), "holm": holm, "z": z.round(1).tolist(), "c2st_acc": round(acc, 3),
                  "c2st_p": round(pc, 3), "loglik_ks_p": round(pks, 4)}
    p2 = row["fiducial_2LPT"]
    row["pass_primary"] = bool(p2["n_abs_z_gt2"] <= 1 and p2["holm"] == 0 and p2["c2st_p"] > 0.05 and not (p2["loglik_ks_p"] <= 0.05))
    row["pass_secondary"] = bool(all(row[c]["n_abs_z_gt2"] <= 2 and row[c]["holm"] == 0 and row[c]["c2st_p"] > 0.05
                                     and not (row[c]["loglik_ks_p"] <= 0.05) for c in ZA))
    res["models"][name] = row
    print(name, "primary", p2, "| pass", row["pass_primary"], row["pass_secondary"], flush=True)
    json.dump(res, open(os.path.join(od, "result.json"), "w"), indent=1)
L = [f"### 形の学習 第 2 弾(自動追記、scripts/pilot_shape2.py、{st})", "",
     "| 構成 | 主判定 2LPT 3,000 個: |z|>2 / Holm / 分類器 正解率 (p) / 対数尤度 KS p | 主判定 | 副判定 ZA 4 点: |z|>2 / Holm / 分類器 p / KS p | 副判定 |", "|---|---|---|---|---|"]
for name, row in res["models"].items():
    p2 = row["fiducial_2LPT"]
    sec = "; ".join(f"{row[c]['n_abs_z_gt2']}/{row[c]['holm']}/{row[c]['c2st_p']:.2f}/{row[c]['loglik_ks_p']:.2f}" for c in ZA)
    L.append(f"| {name} | {p2['n_abs_z_gt2']}/{p2['holm']}/{p2['c2st_acc']:.3f} ({p2['c2st_p']:.2f})/{p2['loglik_ks_p']:.3f} | "
             f"{'合格' if row['pass_primary'] else '不合格'} | {sec} | {'合格' if row['pass_secondary'] else '不合格'} |")
power = not res["models"]["G"]["pass_primary"] and not res["models"]["PROD"]["pass_primary"]
L.append(""); L.append(f"- 検出力の確認(正規分布 G と現行 NLE が主判定で不合格): {'満たす' if power else '満たさない(判定に検出力が足りない)'}")
ok = [n for n, r in res["models"].items() if r["pass_primary"] and r["pass_secondary"] and n not in ("G", "PROD")]
L.append(f"- 主・副の両方に合格した構成: {', '.join(ok) if ok else 'なし'}")
L.append("- 注: 主判定は 2LPT(学習は ZA のみ)なので、初期条件の違いで不合格になる可能性もある。")
res["power_ok"] = power; res["passing"] = ok
json.dump(res, open(os.path.join(od, "result.json"), "w"), indent=1)
open(os.path.join(od, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
