"""Can a flow learn the shape of p(t | theta_fid) at ONE point when many simulations are available? (side test; the
production networks are untouched)

Data: the fiducial 2LPT sims (15,000, z axis) compressed with the production compressor of the run
(gauss_cache.npz t_cov; the fiducial set is not used to train the compressor). Fixed random split: 3,000 test sims;
training subsets of 1,000 / 3,000 / 12,000 from the rest. The flow models the whitened residual
r = L^-1 (t - mean_train) (L = Cholesky of the training covariance) with a dummy uniform condition (sbi MAF defaults,
and a neural spline flow). Reference models: a Gaussian fitted to the same training subset.
Acceptance at this point (docs/retrain_plan.md A, adapted to independent sims): per-component skewness / excess
kurtosis of model draws vs the 3,000 test sims (z with bootstrap se, |z| > 2 count of 14, Holm), mean / covariance,
classifier two-sample test (3,000 vs 3,000, logistic regression on cubic features, 5-fold, 100 permutations),
log-likelihood distribution (KS). Also: is the test set itself significantly non-Gaussian (skewness z)?
Usage: python flow2lpt_test.py <stat>  -> runs/diag_none/flow2lpt_<stat>.json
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

from neutrino_sbi.nle import train_nle
from sbi.utils import BoxUniform

torch.set_num_threads(2)
st = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
T = np.load(os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck", "gauss_cache.npz"))["t_cov"]
rng = np.random.default_rng(0)
perm = rng.permutation(len(T)); test, pool = T[perm[:3000]], T[perm[3000:]]
out = {"stat": st, "n_total": len(T)}
sk_t, ku_t = ss.skew(test, axis=0), ss.kurtosis(test, axis=0)
B = rng.integers(0, len(test), size=(2000, len(test)))
bs = np.array([np.r_[ss.skew(test[b], axis=0), ss.kurtosis(test[b], axis=0)] for b in B]); se = bs.std(0)
out["test_sims"] = {"skew": sk_t.round(3).tolist(), "skew_z": (sk_t / se[:7]).round(1).tolist(),
                    "exkurt": ku_t.round(3).tolist(), "exkurt_z": (ku_t / se[7:]).round(1).tolist()}
print("test sims skew", sk_t.round(2), "z", (sk_t / se[:7]).round(1), "| exkurt", ku_t.round(2), "z", (ku_t / se[7:]).round(1), flush=True)


def check(sample, logp, label):
    xm = sample(20000)
    sk, ku = ss.skew(xm, axis=0), ss.kurtosis(xm, axis=0)
    z = np.r_[(sk - sk_t) / se[:7], (ku - ku_t) / se[7:]]
    p = 2 * ss.norm.sf(np.abs(z)); ps = np.sort(p); holm = 0
    for i, q in enumerate(ps):
        if q <= 0.05 / (len(ps) - i):
            holm += 1
        else:
            break
    dmu = (xm.mean(0) - test.mean(0)) / test.std(0)
    ev = np.sort(np.linalg.eigvals(np.linalg.solve(np.cov(test, rowvar=False), np.cov(xm, rowvar=False))).real)
    xs = xm[:len(test)]
    Xc = np.r_[test, xs]; yc = np.r_[np.zeros(len(test)), np.ones(len(xs))]
    clf = make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    acc = cross_val_score(clf, Xc, yc, cv=5).mean()
    accp = [cross_val_score(clf, Xc, rng.permutation(yc), cv=5).mean() for _ in range(100)]
    pc = float((np.sum(np.array(accp) >= acc) + 1) / 101)
    pll = float(ss.ks_2samp(logp(test), logp(xm[:5000])).pvalue)
    r = {"skew": sk.round(3).tolist(), "exkurt": ku.round(3).tolist(), "z": z.round(1).tolist(), "n_abs_z_gt2_of_14": int((np.abs(z) > 2).sum()),
         "holm": holm, "max_abs_dmean": float(np.abs(dmu).max()), "eig": ev.round(3).tolist(), "c2st_acc": round(float(acc), 3), "c2st_p": round(pc, 3),
         "loglik_ks_p": round(pll, 4)}
    print(label, f"|z|>2 {r['n_abs_z_gt2_of_14']}/14 holm {holm}  max|dmu| {r['max_abs_dmean']:.3f}  eig {ev[[0, -1]].round(3)}  "
          f"C2ST {acc:.3f} p {pc:.2f}  loglik KS p {pll:.3f}  skew {sk.round(2)}", flush=True)
    return r


for n in (1000, 3000, 12000):
    tr = pool[:n]; m, C = tr.mean(0), np.cov(tr, rowvar=False); L = np.linalg.cholesky(C); Li = np.linalg.inv(L)
    ld = float(np.log(np.diag(L)).sum())
    g = ss.multivariate_normal(m, C)
    out[f"gauss_{n}"] = check(lambda k: g.rvs(k, random_state=1), g.logpdf, f"n={n} gauss")
    for model in ("maf", "nsf"):
        torch.manual_seed(0)
        d = torch.rand(n, 1)
        _, est = train_nle(d, torch.as_tensor((tr - m) @ Li.T, dtype=torch.float32), prior=BoxUniform(torch.tensor([0.0]), torch.tensor([1.0])),
                           model=model, device="cpu", training_batch_size=128, show_train_summary=False)
        est.eval()
        c = torch.tensor([[0.5]])
        def sample(k):
            with torch.no_grad():
                return m + est.sample((k,), condition=c).numpy()[:, 0] @ L.T
        def logp(t):
            with torch.no_grad():
                return est.log_prob(torch.as_tensor(((t - m) @ Li.T)[:, None], dtype=torch.float32), condition=c)[:, 0].numpy() - ld
        out[f"{model}_{n}"] = check(sample, logp, f"n={n} {model}")
        out[f"{model}_{n}"]["heldout_mean_logp_minus_gauss"] = float(logp(test).mean() - g.logpdf(test).mean())
        print(f"   held-out mean log p, flow - gauss: {out[f'{model}_{n}']['heldout_mean_logp_minus_gauss']:+.4f} nat", flush=True)
    json.dump(out, open(os.path.join(root, "runs", "diag_none", f"flow2lpt_{st}.json"), "w"), indent=1)
