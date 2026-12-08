"""Shape of LINEAR compressions at sub-box (500 Mpc/h) vs full-box (1 Gpc/h) volume, ZA sets, all 3 axes
(runs/subbox_all). Mnu-MOPED t = dmu/dMnu^T C^-1 (d - mean) (C from fiducial_ZA at that scale, Hartlap; derivative
from Mnu_p - fiducial_ZA), and projections on the first 7 principal components of the standardized fiducial data.
Errors: bootstrap over realizations (axes and sub-boxes of one realization resampled together).
-> runs/subbox_all/linear_shape.json"""
import json, os
import numpy as np
from scipy import stats as ss
root = os.path.join(os.path.dirname(__file__), "..")
D = {c: np.load(os.path.join(root, "runs/subbox_all", f"{c}.npz")) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}
rng = np.random.default_rng(0); out = {}
for scale in ("full", "sub"):
    X = {c: (D[c]["full"] if scale == "full" else D[c]["sub"].reshape(len(D[c]["sub"]), -1, D[c]["sub"].shape[-1])) for c in D}  # (n, g, d)
    F = X["fiducial_ZA"].reshape(-1, X["fiducial_ZA"].shape[-1]); n, d = F.shape
    mu = F.mean(0); C = np.cov(F, rowvar=False); P = np.linalg.inv(C) * (n - d - 2) / (n - 1)
    dmu = (X["Mnu_p"].reshape(-1, d).mean(0) - mu) / 0.1
    sd = F.std(0); ev, V = np.linalg.eigh(np.corrcoef(F, rowvar=False)); V = V[:, ::-1][:, :7]
    for c in D:
        Y = X[c]; g = Y.shape[1]
        T = np.concatenate([((Y - mu) @ P @ dmu)[..., None], ((Y - mu) / sd) @ V], -1)        # (n, g, 8)
        flat = T.reshape(-1, 8)
        B = rng.integers(0, len(T), size=(500, len(T)))
        bs = np.array([np.r_[ss.skew(T[b].reshape(-1, 8), axis=0), ss.kurtosis(T[b].reshape(-1, 8), axis=0)] for b in B]).std(0)
        out[f"{scale}|{c}"] = {"n": len(flat), "skew": ss.skew(flat, axis=0).round(3).tolist(), "skew_se": bs[:8].round(3).tolist(),
                               "exkurt": ss.kurtosis(flat, axis=0).round(3).tolist(), "exkurt_se": bs[8:].round(3).tolist()}
        print(f"{scale:4s} {c:11s} n={len(flat):6d} skew {np.round(ss.skew(flat, axis=0), 2)} (se~{bs[:8].mean():.2f}) exkurt {np.round(ss.kurtosis(flat, axis=0), 2)} (se~{bs[8:].mean():.2f})", flush=True)
json.dump(out, open(os.path.join(root, "runs/subbox_all/linear_shape.json"), "w"), indent=1)
