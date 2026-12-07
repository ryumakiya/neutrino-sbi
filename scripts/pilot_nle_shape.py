"""Pilot for retraining the NLE so that it reproduces the shape of p(t|theta) (docs/retrain_plan.md). Small test:
one flow per variant, production networks untouched.

Data split (plan C): nwLH split as production (seed 0: compressor / NLE / test); near-fiducial ZA sets
(fiducial_ZA, Mnu_p/pp/ppp): realizations 0-99 x 3 axes -> compressor, 100-399 x 3 axes -> NLE (900 per point),
400-499 x 3 axes -> acceptance tests (300 per point, never used in training).
Compressor: MLP (MSE) retrained on that split (same recipe as run_nle.py --compressor mlp --transform asinh).
Variants:
  base      flow on t (sbi MAF defaults, as production)
  resid     flow on r = L^-1 (t - mu(theta)): mu = MLP mean emulator fitted to the NLE training set (gauss_like_resample
            recipe), L = Cholesky factor of the covariance of t at fiducial_ZA in the NLE training realizations.
            p(t|theta) = p(r|theta) / |L|.
  resid_nsf as resid with a neural spline flow (sbi model="nsf")
  prod      the production 5-flow ensemble with its own compressor (reference; should fail)
Acceptance tests at the four ZA points on realizations 400-499 x 3 axes (docs/retrain_plan.md section 4 A):
  A1 skewness / excess kurtosis per component: z = (model - sims) / bootstrap se (realizations resampled with their
     3 axes); count |z| > 2 among 28 per quantity, Holm over the 56 p-values; are the components significantly
     non-Gaussian in the sims reproduced (|z| < 2)?
  A2 mean difference / sigma; eigenvalues of C_sims^-1 C_model vs the bootstrap band of the same quantity for
     sims vs bootstrap-resampled sims
  A3 classifier two-sample test: logistic regression on cubic polynomial features, 300 sims vs 300 model draws,
     5-fold CV accuracy, permutation p-value (200 permutations)
  A4 log-likelihood distribution: model log p(t_sim|theta) for the 300 sims vs for 3000 model draws, KS p-value
Usage: python pilot_nle_shape.py <stat> [variants]   -> runs/pilot/<stat>/pilot.json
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

from neutrino_sbi.compression import MLPCompressor, train_compressor
from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, nwlh_prior, train_nle

torch.set_num_threads(2)
st = sys.argv[1]
VARS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["prod", "base", "resid", "resid_nsf"]
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
root = os.path.join(os.path.dirname(__file__), "..")
out_dir = os.path.join(root, "runs", "pilot", st); os.makedirs(out_dir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = 0.0
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
tf = lambda x: np.arcsinh(x / scale)
rng = np.random.default_rng(0)


def th_of(c, n):
    th = FID.copy(); th[5] = ZA[c]
    return np.tile(th, (n, 1))


# ---------------- data ----------------
theta, X, sims = load_nwlh(stats); X = tf(X)
perm = np.random.default_rng(0).permutation(len(sims)); n_te = min(200, len(sims) // 10)
te, rest = perm[:n_te], perm[n_te:]; n_c = int(0.4 * len(rest)); ctr, ntr = rest[:n_c], rest[n_c:]
LOC = {c: {"comp": tf(load_official(c, range(0, 100), (0, 1, 2), stats)),
           "nle": tf(load_official(c, range(100, 400), (0, 1, 2), stats)),
           "test": tf(load_official(c, range(400, 500), (0, 1, 2), stats))} for c in ZA}
print("local sizes", {c: {k: len(v) for k, v in d.items()} for c, d in LOC.items()}, flush=True)

# ---------------- compressor (retrained on plan-C split) ----------------
th_c = np.concatenate([theta[ctr]] + [th_of(c, len(LOC[c]["comp"])) for c in ZA])
X_c = np.concatenate([X[ctr]] + [LOC[c]["comp"] for c in ZA])
fmu, fsd = X_c.mean(0), X_c.std(0)
z = lambda x: (np.atleast_2d(x) - fmu) / fsd
y = lambda t: (t - lo) / (hi - lo) * 2 - 1
pv = np.random.default_rng(1).permutation(len(X_c)); nv = len(X_c) // 8
cnet, _ = train_compressor(z(X_c[pv[nv:]]), y(th_c[pv[nv:]]), z(X_c[pv[:nv]]), y(th_c[pv[:nv]]), device=dev)
cnet.eval()


def comp(x):
    with torch.no_grad():
        return cnet(torch.as_tensor(z(x), dtype=torch.float32, device=dev)).cpu().numpy()


torch.save({"net": cnet.state_dict(), "feat_mu": fmu, "feat_sd": fsd}, os.path.join(out_dir, "compressor.pt"))
th_n = np.concatenate([theta[ntr]] + [th_of(c, len(LOC[c]["nle"])) for c in ZA])
t_n = np.concatenate([comp(X[ntr])] + [comp(LOC[c]["nle"]) for c in ZA])
T_test = {c: comp(LOC[c]["test"]) for c in ZA}
print(f"NLE training set {len(t_n)} (nwLH {len(ntr)} + local {len(t_n) - len(ntr)})", flush=True)

# ---------------- mean emulator + whitening for the residual variants ----------------
torch.manual_seed(0)
u = lambda th: torch.as_tensor((np.atleast_2d(th) - lo) / (hi - lo) * 2 - 1, dtype=torch.float32)
tm, tsd = t_n.mean(0), t_n.std(0)
U, Y = u(th_n), torch.as_tensor((t_n - tm) / tsd, dtype=torch.float32)
pp = torch.randperm(len(U)); nvv = len(U) // 8; va, tr = pp[:nvv], pp[nvv:]
em = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 7))
opt = torch.optim.AdamW(em.parameters(), lr=3e-3, weight_decay=1e-5); best, state, wait = np.inf, None, 0
for ep in range(5000):
    em.train()
    for b in tr[torch.randperm(len(tr))].split(256):
        loss = ((em(U[b]) - Y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    em.eval()
    with torch.no_grad():
        vl = ((em(U[va]) - Y[va]) ** 2).mean().item()
    if vl < best - 1e-6:
        best, wait, state = vl, 0, {k: v.clone() for k, v in em.state_dict().items()}
    else:
        wait += 1
        if wait > 200:
            break
em.load_state_dict(state); em.eval()
mu = lambda th: em(u(th)).detach().numpy() * tsd + tm
Lw = np.linalg.cholesky(np.cov(comp(LOC["fiducial_ZA"]["nle"]), rowvar=False)); Lwi = np.linalg.inv(Lw)
logdetL = float(np.log(np.diag(Lw)).sum())


class Model:
    """sample(theta, n) -> (n,7) t ; logp(t (n,7), theta) -> (n,)"""
    def __init__(self, ests, resid):
        self.ests, self.resid = ests, resid

    @torch.no_grad()
    def sample(self, th, n):
        c = torch.as_tensor(th[None], dtype=torch.float32)
        k = len(self.ests)
        x = np.concatenate([e.sample((n // k,), condition=c.to(next(e.parameters()).device))[:, 0].cpu().numpy() for e in self.ests])
        return (mu(th)[0] + x @ Lw.T) if self.resid else x

    @torch.no_grad()
    def logp(self, t, th):
        x = ((t - mu(th)[0]) @ Lwi.T) if self.resid else t
        c = torch.as_tensor(th[None], dtype=torch.float32)
        lp = torch.stack([e.log_prob(torch.as_tensor(x[:, None], dtype=torch.float32, device=next(e.parameters()).device),
                                     condition=c.to(next(e.parameters()).device))[:, 0].cpu() for e in self.ests])
        lp = (torch.logsumexp(lp, 0) - np.log(len(self.ests))).numpy()
        return lp - logdetL if self.resid else lp


def boot_se(t, f, nb=2000):
    nr = len(t) // 3; tt = t.reshape(nr, 3, -1)
    B = rng.integers(0, nr, size=(nb, nr))
    return np.array([f(tt[b].reshape(-1, tt.shape[2])) for b in B])


def acceptance(model, Ttest, label):
    res, pvals = {}, []
    for c in ZA:
        th = FID.copy(); th[5] = ZA[c]
        s = Ttest[c]; xm = model.sample(th, 20000)
        sk_s, ku_s = ss.skew(s, axis=0), ss.kurtosis(s, axis=0)
        sk_m, ku_m = ss.skew(xm, axis=0), ss.kurtosis(xm, axis=0)
        bs = boot_se(s, lambda a: np.r_[ss.skew(a, axis=0), ss.kurtosis(a, axis=0)])
        se = bs.std(0); se_s, se_k = se[:7], se[7:]
        z_s, z_k = (sk_m - sk_s) / se_s, (ku_m - ku_s) / se_k
        p_sim_nongauss = 2 * ss.norm.sf(np.abs(sk_s / se_s))
        pvals += list(2 * ss.norm.sf(np.abs(z_s))) + list(2 * ss.norm.sf(np.abs(z_k)))
        # A2
        Cs, Cm = np.cov(s, rowvar=False), np.cov(xm, rowvar=False)
        ev = np.linalg.eigvals(np.linalg.solve(Cs, Cm)).real
        evb = boot_se(s, lambda a: np.sort(np.linalg.eigvals(np.linalg.solve(Cs, np.cov(a, rowvar=False))).real), nb=500)
        band = [float(np.quantile(evb[:, 0], 0.025)), float(np.quantile(evb[:, -1], 0.975))]
        dmu = (xm.mean(0) - s.mean(0)) / s.std(0)
        # A3 classifier two-sample test
        xs = xm[rng.choice(len(xm), len(s), replace=False)]
        Xc = np.r_[s, xs]; yc = np.r_[np.zeros(len(s)), np.ones(len(xs))]
        clf = make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        acc = cross_val_score(clf, Xc, yc, cv=5).mean()
        accp = [cross_val_score(clf, Xc, rng.permutation(yc), cv=5).mean() for _ in range(100)]
        p_c2st = float((np.sum(np.array(accp) >= acc) + 1) / (len(accp) + 1))
        # A4 log-likelihood distribution
        lp_s = model.logp(s, th); lp_m = model.logp(xm[:3000], th)
        p_ll = float(ss.ks_2samp(lp_s, lp_m).pvalue)
        res[c] = {"skew_sims": sk_s.round(2).tolist(), "skew_model": sk_m.round(2).tolist(), "skew_se": se_s.round(2).tolist(),
                  "z_skew": z_s.round(1).tolist(), "exkurt_sims": ku_s.round(2).tolist(), "exkurt_model": ku_m.round(2).tolist(),
                  "z_exkurt": z_k.round(1).tolist(), "sims_skew_significant": (p_sim_nongauss < 0.01).tolist(),
                  "dmean_over_sigma": dmu.round(2).tolist(), "eig_Cs^-1Cm": np.sort(ev).round(2).tolist(), "eig_band95": np.round(band, 2).tolist(),
                  "c2st_acc": round(float(acc), 3), "c2st_p": round(p_c2st, 3), "loglik_ks_p": round(p_ll, 4)}
        print(label, c, f"|z_skew|>2: {int((np.abs(z_s) > 2).sum())}/7  |z_kurt|>2: {int((np.abs(z_k) > 2).sum())}/7  "
              f"max|dmu| {np.abs(dmu).max():.2f}  eig {np.sort(ev).round(2)[[0, -1]]} band {np.round(band, 2)}  "
              f"C2ST acc {acc:.3f} p {p_c2st:.2f}  loglik KS p {p_ll:.3f}", flush=True)
    m = len(pvals); ps = sorted(pvals); holm = 0
    for i, p in enumerate(ps):
        if p <= 0.05 / (m - i):
            holm += 1
        else:
            break
    zs = np.concatenate([np.r_[res[c]["z_skew"], res[c]["z_exkurt"]] for c in ZA])
    res["summary"] = {"n_abs_z_gt2_of_56": int((np.abs(zs) > 2).sum()), "holm_significant_diffs": holm,
                      "c2st_p_min": min(res[c]["c2st_p"] for c in ZA), "loglik_ks_p_min": min(res[c]["loglik_ks_p"] for c in ZA),
                      "max_abs_dmean": max(max(map(abs, res[c]["dmean_over_sigma"])) for c in ZA)}
    print(label, "SUMMARY", res["summary"], flush=True)
    return res


out = {"stat": st, "split": "plan C (compressor 0-99, NLE 100-399, test 400-499)"}
prior = nwlh_prior(mnu_min=0.0)
for v in VARS:
    if v == "prod":
        run = os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
        E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)
        Cp = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
        pnet = MLPCompressor(Cp["feat_mu"].shape[0], 7); pnet.load_state_dict(Cp["net"]); pnet.eval()
        pc = lambda x: pnet(torch.as_tensor((x - Cp["feat_mu"]) / Cp["feat_sd"], dtype=torch.float32)).detach().numpy()
        out["prod"] = acceptance(Model([e.eval() for e in E["estimators"]], resid=False), {c: pc(LOC[c]["test"]) for c in ZA}, "prod")
        continue
    resid = v.startswith("resid")
    x_tr = ((t_n - mu(th_n)) @ Lwi.T) if resid else t_n
    torch.manual_seed(100)
    _, est = train_nle(torch.as_tensor(th_n, dtype=torch.float32), torch.as_tensor(x_tr, dtype=torch.float32), prior=prior,
                       model="nsf" if v.endswith("nsf") else "maf", device="cpu", training_batch_size=128, show_train_summary=False)
    est.eval()
    torch.save(est, os.path.join(out_dir, f"flow_{v}.pt"))
    out[v] = acceptance(Model([est], resid=resid), T_test, v)
    json.dump(out, open(os.path.join(out_dir, "pilot.json"), "w"), indent=1)
json.dump(out, open(os.path.join(out_dir, "pilot.json"), "w"), indent=1)
