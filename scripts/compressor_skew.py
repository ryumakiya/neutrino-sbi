"""Does the skewness of the compressed summaries t come from the nonlinear compressor? (no training)
Production estimator and bins (official Quijote P0+P2 k<=0.5, B0 1898 triangles), fiducial 2LPT, 15,000 sims (z axis),
from the cached official statistics. Compared statistics (each 7 or so numbers per sim):
  (i)   production MLP compressor t (asinh transform + MLP), as used by the NLE
  (ii)  MOPED (linear) at the fiducial point on the raw data vector: t_a = dmu_a^T C^-1 (d - mean), a = Om, Ob, h, ns, s8
        (2LPT +/- sets, central difference) and Mnu (ZA sets, Hahn+2020 4-point stencil); C from the 15,000 sims
  (iia) the same MOPED on the asinh-transformed data vector (the compressor's input), to separate the asinh step
  (iii) projections of the standardized raw data vector on its first 7 principal components
  (iiia) the same on the asinh-transformed data
Skewness / excess kurtosis per component, errors by bootstrap over the 15,000 sims.
Output: runs/diag_none/compressor_skew_<stat>.json and a printed table.
Usage: python compressor_skew.py <stat>
"""
import json
import os
import sys

import numpy as np
import torch
from scipy import stats as ss

from neutrino_sbi.compression import MLPCompressor, hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.datasets import load_official
from neutrino_sbi.fisher import STEPS

st = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
parts = {"pk": ["pk"], "bk": ["bk"], "pkbk": ["pk", "bk"]}[st]
get = lambda k: np.concatenate([A[f"{p}_{k}"] for p in parts], axis=-1)
D = get("cov").astype(np.float64)                                   # (15000, d)
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
Cp = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(Cp["feat_mu"].shape[0], 7); net.load_state_dict(Cp["net"]); net.eval()
with torch.no_grad():
    t_prod = net(torch.as_tensor((np.arcsinh(D / scale) - Cp["feat_mu"]) / Cp["feat_sd"], dtype=torch.float32)).numpy()
tc = np.load(os.path.join(run, "gauss_cache.npz"))["t_cov"]
print("check: production t from the cache vs gauss_cache t_cov, max |diff| =", float(np.abs(t_prod - tc).max()), flush=True)
rng = np.random.default_rng(0)


def moped(Dm, tf):
    X = tf(Dm); mu = X.mean(0); P = hartlap_precision(X)
    der = [(tf(get(p + "_p").reshape(-1, Dm.shape[1])).mean(0) - tf(get(p + "_m").reshape(-1, Dm.shape[1])).mean(0)) / STEPS[p] for p in STEPS]
    der.append(mnu_derivative_hahn(*(tf(get(c).reshape(-1, Dm.shape[1])) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"))))
    return (X - mu) @ P @ np.array(der).T


def pcs(Dm, tf, k=7):
    X = tf(Dm); Z = (X - X.mean(0)) / X.std(0)
    ev, V = np.linalg.eigh(np.cov(Z, rowvar=False)); return Z @ V[:, ::-1][:, :k]


ident, asinh = (lambda x: x), (lambda x: np.arcsinh(x / scale))
cases = {"i_prod_mlp": t_prod, "ii_moped_raw": moped(D, ident), "iia_moped_asinh": moped(D, asinh),
         "iii_pca_raw": pcs(D, ident), "iiia_pca_asinh": pcs(D, asinh)}
out = {"stat": st, "n": len(D)}
for name, T in cases.items():
    sk, ku = ss.skew(T, axis=0), ss.kurtosis(T, axis=0)
    B = rng.integers(0, len(T), size=(500, len(T)))
    bs = np.array([np.r_[ss.skew(T[b], axis=0), ss.kurtosis(T[b], axis=0)] for b in B]).std(0)
    k = T.shape[1]
    out[name] = {"skew": sk.round(3).tolist(), "skew_se": bs[:k].round(3).tolist(), "exkurt": ku.round(3).tolist(), "exkurt_se": bs[k:].round(3).tolist(),
                 "max_abs_skew": float(np.abs(sk).max()), "rms_skew": float(np.sqrt((sk ** 2).mean())), "rms_exkurt": float(np.sqrt((ku ** 2).mean()))}
    print(f"{name:16s} skew {np.round(sk, 2)}  exkurt {np.round(ku, 2)}  (se ~{bs[:k].mean():.2f} / {bs[k:].mean():.2f})", flush=True)
json.dump(out, open(os.path.join(root, "runs", "diag_none", f"compressor_skew_{st}.json"), "w"), indent=1)
