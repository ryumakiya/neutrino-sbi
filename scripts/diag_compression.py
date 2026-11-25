"""Diagnose why MOPED summaries of B0 are poor on the wide nwLH prior: compare data transforms
and compressions by how well the summaries predict theta on held-out sims (linear and quadratic fits).
"""
import json
import numpy as np
from neutrino_sbi.compression import QuadraticEmulator, ScoreCompressor, hartlap_precision, _quad_features
from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES

lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
TH0 = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.1, -1.0])
theta, X, sims = load_nwlh(("bk",))
F = load_official("fiducial", range(10500), (2,), ("bk",))
print("negative B0 fraction: nwLH %.4f fiducial %.4f" % ((X < 0).mean(), (F < 0).mean()), flush=True)
rng = np.random.default_rng(0); p = rng.permutation(len(sims)); te, ctr, ntr = p[:200], p[200:920], p[920:]
s = np.median(np.abs(F), 0)
T = {"raw": lambda x: x, "asinh": lambda x: np.arcsinh(x / s)}


def r2(t):
    out = {}
    for name, feats in [("lin", lambda a: np.c_[np.ones(len(a)), a]), ("quad", lambda a: _quad_features(a))]:
        A_tr, A_te = feats(t[ntr]), feats(t[te])
        res = {}
        for k, n in enumerate(PARAM_NAMES):
            c, *_ = np.linalg.lstsq(A_tr, theta[ntr, k], rcond=None)
            e = A_te @ c - theta[te, k]
            res[n] = round(float(1 - (e ** 2).sum() / ((theta[te, k] - theta[te, k].mean()) ** 2).sum()), 3)
        out[name] = res
    return out


res = {}
for tn, f in T.items():
    Xt, Ft = f(X), f(F)
    emu = QuadraticEmulator(theta[ctr], Xt[ctr], lo, hi)
    comp = ScoreCompressor(emu.mean(TH0)[0], emu.jacobian(TH0), hartlap_precision(Ft))
    res[f"moped_{tn}"] = r2(comp(Xt))
    # PCA (20 comps, on nwLH compressor split) as an information-preserving reference
    mu, sd = Xt[ctr].mean(0), Xt[ctr].std(0)
    U, S, Vt = np.linalg.svd((Xt[ctr] - mu) / sd, full_matrices=False)
    res[f"pca20_{tn}"] = r2(((Xt - mu) / sd) @ Vt[:20].T)
    print(tn, json.dumps({k: v for k, v in res.items() if k.endswith(tn)}), flush=True)
json.dump(res, open("runs/diag_compression_bk.json", "w"), indent=1)
