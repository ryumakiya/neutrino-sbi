"""Gaussian Planck 2018 prior on (Om, Ob, h, ns, s8) [+ Mnu] from the official base_mnu chains.

Chain: base_mnu/<data>/base_mnu_<data>_{1..4}.txt (burn-in already removed; '_post_*' importance-
sampled files are excluded on purpose, so no extra data such as Riess18 enters).
Columns: weight, -lnL, then parameters in .paramnames order (derived params marked with '*').
Ob = omegabh2 / h^2, h = H0/100. sigma8 is Planck's (total matter, linear, z=0).
Marginalizing over Mnu = simply dropping it from the covariance of the samples.
Usage: python build_planck_prior.py <data_tag>  (e.g. plikHM_TTTEEE_lowl_lowE_lensing)
"""
import glob
import json
import os
import sys

import numpy as np

tag = sys.argv[1]
d = f"/mnt/d_drive/planck2018/extracted/base_mnu/{tag}"
names = [l.split()[0].rstrip("*") for l in open(f"{d}/base_mnu_{tag}.paramnames")]
files = sorted(f for f in glob.glob(f"{d}/base_mnu_{tag}_[0-9].txt"))
assert files and not any("_post_" in f for f in files), files
ch = np.concatenate([np.loadtxt(f) for f in files])
w = ch[:, 0]; P = ch[:, 2:]
col = lambda n: P[:, names.index(n)]
h = col("H0") / 100.0
X = np.stack([col("omegam"), col("omegabh2") / h ** 2, h, col("ns"), col("sigma8"), col("mnu")], axis=1)
mean = np.average(X, axis=0, weights=w)
cov = np.cov(X, rowvar=False, aweights=w)
labels = ["Om", "Ob", "h", "ns", "s8", "Mnu"]
sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd)
out = os.path.join(os.path.dirname(__file__), "..", "data", f"planck2018_base_mnu_{tag}.npz")
np.savez(out, cov=cov[:5, :5], cov6=cov, mean=mean, labels=labels, chains=[os.path.basename(f) for f in files])
info = {"chain": f"base_mnu/{tag}", "files": [os.path.basename(f) for f in files], "n_samples": int(len(w)),
        "mean": dict(zip(labels, mean.round(5).tolist())), "sigma": dict(zip(labels, sd.round(5).tolist())),
        "corr_5x5": np.round(corr[:5, :5], 3).tolist(), "Mnu_95_upper": float(np.quantile(X[:, 5], 0.95))}
print(json.dumps(info, indent=1))
json.dump(info, open(out.replace(".npz", ".json"), "w"), indent=1)
