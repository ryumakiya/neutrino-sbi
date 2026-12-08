"""Pilot: NLE with a non-Gaussian shape SHARED across parameters (small test; production networks untouched).

Idea: the shape of p(t|theta) cannot be learned point by point with ~10^3 sims per point, so learn it once from all
simulations pooled, after the parameter dependence of the mean and covariance has been taken out.
  stage 1 (Gaussian core): mu(theta) (MLP, MSE) and L(theta) (Cholesky factor as an MLP of theta, maximum Gaussian
          likelihood of the residuals), fitted to the production NLE training data of the ZA world: nwLH NLE-train
          sims + ZA sets realizations 150-399 x 3 axes (realizations 0-149 trained the compressor and are never used).
  stage 2 (shape): r = whitened residual. Shape-training sample = the 15 fixed points' training realizations, each
          whitened with its own empirical mean and Cholesky factor: 4 ZA sets (150-399 x 3), 10 LCDM +/- sets
          (2LPT, 0-399 x 3), fiducial 2LPT (sims 0-11,999, z axis).
          shape models: (a) one unconditional MAF for r; (b) a MAF for r conditioned on theta (also fed the emulator-
          whitened nwLH residuals); (c) per-component sinh-arcsinh (location, scale, skew, tail; each linear in theta).
  full likelihood: p(t|theta) = p_shape(L(theta)^-1 (t - mu(theta)) | theta) / |L(theta)|.
Tests on held-out realizations (ZA 400-499 x 3, +/- 400-499 x 3, 2LPT fiducial 12,000-14,999):
  S (shape only, all 15 points): held-out sims whitened with their own mean / Cholesky vs model draws of r:
     per-component skewness / excess kurtosis z (bootstrap over realizations), classifier two-sample test.
  A (full likelihood, 4 ZA points): docs/retrain_plan.md criterion A (as pilot_nle_shape.py).
Reference models: Gaussian shape (r ~ N(0, I)) and the production NLE.
Usage: python pilot_shared_shape.py <stat>   -> runs/pilot_shared/<stat>/result.json
"""
import json
import os
import sys

import numpy as np
import torch
from scipy import stats as ss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, train_nle
from sbi.utils import BoxUniform

torch.set_num_threads(2)
st = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
out_dir = os.path.join(root, "runs", "pilot_shared", st); os.makedirs(out_dir, exist_ok=True)
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
Cp = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
cnet = MLPCompressor(Cp["feat_mu"].shape[0], 7); cnet.load_state_dict(Cp["net"]); cnet.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = 0.0
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
rng = np.random.default_rng(0)


def t_of(c, idx, axes=(0, 1, 2)):
    X = np.arcsinh(load_official(c, idx, axes, stats) / scale)
    with torch.no_grad():
        return cnet(torch.as_tensor((X - Cp["feat_mu"]) / Cp["feat_sd"], dtype=torch.float32)).numpy()


# ---------------- points ----------------
P = {}
for c, m in (("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)):
    th = FID.copy(); th[5] = m
    P[c] = {"theta": th, "train": t_of(c, range(150, 400)), "test": t_of(c, range(400, 500)), "naxes": 3, "za": True}
STEP = {"Om": (0, 0.01), "Ob2": (1, 0.002), "h": (2, 0.02), "ns": (3, 0.02), "s8": (4, 0.015)}
for p, (k, d) in STEP.items():
    for s, sg in (("_p", 1), ("_m", -1)):
        th = FID.copy(); th[k] += sg * d
        P[p + s] = {"theta": th, "train": t_of(p + s, range(0, 400)), "test": t_of(p + s, range(400, 500)), "naxes": 3, "za": False}
t2 = np.load(os.path.join(run, "gauss_cache.npz"))["t_cov"]
P["fiducial_2LPT"] = {"theta": FID.copy(), "train": t2[:12000], "test": t2[12000:], "naxes": 1, "za": False}
print({c: (len(v["train"]), len(v["test"])) for c, v in P.items()}, flush=True)


def whiten_own(t):
    L = np.linalg.cholesky(np.cov(t, rowvar=False))
    return np.linalg.solve(L, (t - t.mean(0)).T).T


# ---------------- stage 1: Gaussian core on the ZA world ----------------
S = np.load(os.path.join(run, "summaries_nwlh.npz"))
th1 = np.concatenate([S["theta"][S["ntr"]]] + [np.tile(P[c]["theta"], (len(P[c]["train"]), 1)) for c in P if P[c]["za"]])
t1 = np.concatenate([S["t"][S["ntr"]]] + [P[c]["train"] for c in P if P[c]["za"]])
u = lambda th: torch.as_tensor((np.atleast_2d(th) - lo) / (hi - lo) * 2 - 1, dtype=torch.float32)
tm, tsd = t1.mean(0), t1.std(0)
U, Y = u(th1), torch.as_tensor((t1 - tm) / tsd, dtype=torch.float32)
g = torch.Generator().manual_seed(0); pp = torch.randperm(len(U), generator=g); nv = len(U) // 8; va, tr = pp[:nv], pp[nv:]


def fit(model, lossf, lr=3e-3, patience=200):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5); best, state, wait = np.inf, None, 0
    for ep in range(5000):
        model.train()
        for b in tr[torch.randperm(len(tr), generator=g)].split(256):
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
    model.load_state_dict(state); model.eval(); return best


torch.manual_seed(0)
em = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 7))
fit(em, lambda b: ((em(U[b]) - Y[b]) ** 2).mean())
with torch.no_grad():
    R = Y - em(U)                                                   # standardized residuals
TRI = torch.tril_indices(7, 7, -1)


class CholNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 28))
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        o = self.f(x); L = torch.zeros(len(x), 7, 7)
        L[:, range(7), range(7)] = torch.exp(o[:, :7] + float(np.log(0.6)))
        L[:, TRI[0], TRI[1]] = o[:, 7:]
        return L


cn = CholNet()


def gnll(b):
    L = cn(U[b]); r = R[b]
    z = torch.linalg.solve_triangular(L, r[..., None], upper=False)[..., 0]
    return (0.5 * (z ** 2).sum(1) + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)).mean()


best_g = fit(cn, gnll, lr=1e-3)
print(f"stage 1: Gaussian core fitted (validation NLL {best_g:.3f})", flush=True)


def mu_L(th):
    """mean (n,7) and Cholesky factor (n,7,7) of t at theta, in t units"""
    with torch.no_grad():
        x = u(th); m = em(x).numpy() * tsd + tm; L = cn(x).numpy() * tsd[None, :, None]
    return m, L


def resid(t, th):
    m, L = mu_L(th)
    return np.linalg.solve(L, (t - m)[..., None])[..., 0], np.log(np.abs(np.diagonal(L, axis1=1, axis2=2))).sum(1)


# ---------------- stage 2: shared shape ----------------
Rpts = np.concatenate([whiten_own(P[c]["train"]) for c in P])
THpts = np.concatenate([np.tile(P[c]["theta"], (len(P[c]["train"]), 1)) for c in P])
rn, _ = resid(S["t"][S["ntr"]], S["theta"][S["ntr"]])
models = {}
torch.manual_seed(0)
_, fa = train_nle(torch.rand(len(Rpts), 1), torch.as_tensor(Rpts, dtype=torch.float32), prior=BoxUniform(torch.tensor([0.0]), torch.tensor([1.0])),
                  model="maf", device="cpu", training_batch_size=256, show_train_summary=False)
fa.eval()
models["a_shared"] = {"sample": lambda th, n: fa.sample((n,), condition=torch.tensor([[0.5]])).detach().numpy()[:, 0],
                      "logp": lambda r, th: fa.log_prob(torch.as_tensor(r[:, None], dtype=torch.float32), condition=torch.tensor([[0.5]])).detach().numpy()[:, 0]}
torch.manual_seed(0)
thb = np.concatenate([THpts, S["theta"][S["ntr"]]]); rb = np.concatenate([Rpts, rn])
_, fb = train_nle(torch.as_tensor(thb, dtype=torch.float32), torch.as_tensor(rb, dtype=torch.float32),
                  prior=BoxUniform(torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)),
                  model="maf", device="cpu", training_batch_size=256, show_train_summary=False)
fb.eval()
models["b_conditional"] = {"sample": lambda th, n: fb.sample((n,), condition=torch.as_tensor(th[None], dtype=torch.float32)).detach().numpy()[:, 0],
                           "logp": lambda r, th: fb.log_prob(torch.as_tensor(r[:, None], dtype=torch.float32), condition=torch.as_tensor(th[None], dtype=torch.float32)).detach().numpy()[:, 0]}
# (c) sinh-arcsinh per component, parameters linear in theta (normalized offsets from the fiducial)
TS = np.array([0.01, 0.002, 0.02, 0.02, 0.015, 0.1, 1.0])
xin = lambda th: torch.as_tensor(((np.atleast_2d(th) - FID) / TS)[:, :6], dtype=torch.float32)
W = nn.Linear(6, 28)
nn.init.zeros_(W.weight); nn.init.zeros_(W.bias)


def sas_par(x):
    o = W(x).view(-1, 4, 7)
    return o[:, 0], torch.exp(o[:, 1]), o[:, 2], torch.exp(o[:, 3])         # xi, eta, eps, delta


def sas_logp(r, x):
    xi, eta, eps, de = sas_par(x); z = (r - xi) / eta
    a = de * torch.asinh(z) - eps; y = torch.sinh(a)
    return (-0.5 * y ** 2 - 0.5 * np.log(2 * np.pi) + torch.log(de) + torch.log(torch.cosh(a)) - 0.5 * torch.log1p(z ** 2) - torch.log(eta)).sum(1)


Xp, Rp = xin(THpts), torch.as_tensor(Rpts, dtype=torch.float32)
opt = torch.optim.Adam(W.parameters(), lr=1e-2)
for it in range(3000):
    loss = -sas_logp(Rp, Xp).mean(); opt.zero_grad(); loss.backward(); opt.step()


def sas_sample(th, n):
    with torch.no_grad():
        xi, eta, eps, de = sas_par(xin(th)); y = torch.randn(n, 7)
        return (xi + eta * torch.sinh((torch.asinh(y) + eps) / de)).numpy()


models["c_sinh_arcsinh"] = {"sample": sas_sample,
                            "logp": lambda r, th: sas_logp(torch.as_tensor(r, dtype=torch.float32), xin(th).expand(len(r), 6)).detach().numpy()}
models["gauss_shape"] = {"sample": lambda th, n: rng.standard_normal((n, 7)), "logp": lambda r, th: ss.norm.logpdf(r).sum(1)}


# ---------------- tests ----------------
def boot(t, f, na, nb=1000):
    nr = len(t) // na; tt = t[: nr * na].reshape(nr, na, -1); B = rng.integers(0, nr, size=(nb, nr))
    return np.array([f(tt[b].reshape(-1, tt.shape[2])) for b in B])


def c2st(a, b):
    n = min(len(a), len(b)); Xc = np.r_[a[:n], b[:n]]; yc = np.r_[np.zeros(n), np.ones(n)]
    clf = make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    acc = cross_val_score(clf, Xc, yc, cv=5).mean()
    accp = [cross_val_score(clf, Xc, rng.permutation(yc), cv=5).mean() for _ in range(30)]
    return round(float(acc), 3), round(float((np.sum(np.array(accp) >= acc) + 1) / 31), 3)


res = {"stat": st, "shape_test": {}, "full_test": {}}
# production NLE as a reference model for the shape test (its own draws, whitened with their own moments)
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False); ests = [e.eval() for e in E["estimators"]]
def prod_sample_r(th, n):
    with torch.no_grad():
        x = np.concatenate([e.sample((n // 5,), condition=torch.as_tensor(th[None], dtype=torch.float32))[:, 0].numpy() for e in ests])
    return whiten_own(x)
allm = dict(models); allm["prod_NLE"] = {"sample": prod_sample_r}
for name, M in allm.items():
    row, nz, tot = {}, 0, 0
    for c, v in P.items():
        rt = whiten_own(v["test"]); xm = M["sample"](v["theta"], 20000)
        sk_t, ku_t = ss.skew(rt, axis=0), ss.kurtosis(rt, axis=0)
        bs = boot(rt, lambda a: np.r_[ss.skew(a, axis=0), ss.kurtosis(a, axis=0)], v["naxes"]); se = bs.std(0)
        z = np.r_[(ss.skew(xm, axis=0) - sk_t) / se[:7], (ss.kurtosis(xm, axis=0) - ku_t) / se[7:]]
        acc, pc = c2st(rt, xm[rng.permutation(len(xm))])
        row[c] = {"n_abs_z_gt2_of_14": int((np.abs(z) > 2).sum()), "z": z.round(1).tolist(), "c2st_acc": acc, "c2st_p": pc}
        nz += int((np.abs(z) > 2).sum()); tot += 14
    row["total_abs_z_gt2"] = f"{nz}/{tot}"
    row["n_points_c2st_p_lt_0.05"] = int(sum(row[c]["c2st_p"] < 0.05 for c in P))
    res["shape_test"][name] = row
    print(f"SHAPE {name:14s} |z|>2: {nz}/{tot}  points with C2ST p<0.05: {row['n_points_c2st_p_lt_0.05']}/15  "
          + " ".join(f"{c}:{row[c]['n_abs_z_gt2_of_14']}" for c in P), flush=True)
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
# full likelihood at the 4 ZA points (test realizations 400-499 x 3) for the shared-shape models and the Gaussian core
for name, M in models.items():
    row = {}
    for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"):
        th = P[c]["theta"]; s = P[c]["test"]
        m, L = mu_L(th[None]); r = M["sample"](th, 20000); xm = m[0] + r @ L[0].T
        sk, ku = ss.skew(s, axis=0), ss.kurtosis(s, axis=0)
        bs = boot(s, lambda a: np.r_[ss.skew(a, axis=0), ss.kurtosis(a, axis=0)], 3); se = bs.std(0)
        z = np.r_[(ss.skew(xm, axis=0) - sk) / se[:7], (ss.kurtosis(xm, axis=0) - ku) / se[7:]]
        acc, pc = c2st(s, xm[rng.permutation(len(xm))])
        rs, ld = resid(s, np.tile(th, (len(s), 1))); rm, ldm = resid(xm[:3000], np.tile(th, (3000, 1)))
        pll = float(ss.ks_2samp(M["logp"](rs, th) - ld, M["logp"](rm, th) - ldm).pvalue)
        dmu = (xm.mean(0) - s.mean(0)) / s.std(0)
        row[c] = {"n_abs_z_gt2_of_14": int((np.abs(z) > 2).sum()), "max_abs_dmean": float(np.abs(dmu).max()), "c2st_acc": acc, "c2st_p": pc,
                  "loglik_ks_p": round(pll, 4)}
    res["full_test"][name] = row
    print(f"FULL  {name:14s} " + " | ".join(f"{c}: z>2 {row[c]['n_abs_z_gt2_of_14']}/14 dmu {row[c]['max_abs_dmean']:.2f} C2ST {row[c]['c2st_acc']:.3f} p {row[c]['c2st_p']:.2f} llKS {row[c]['loglik_ks_p']:.3f}" for c in row), flush=True)
json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
