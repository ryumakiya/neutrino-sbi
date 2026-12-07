"""Parameter dependence of the covariance of the compressed summaries t, for all parameters (no training).

Uses the saved MLP compressor of a run and the Quijote derivative sets:
  - LCDM +/- sets (Om, Ob2, h, ns, s8; 2LPT; realizations 0-499 x 3 axes; same seeds as fiducial 0-499)
  - fiducial 2LPT realizations 0-499 x 3 axes (matched-seed reference for the +/- sets)
  - ZA sets fiducial_ZA, Mnu_p/pp/ppp, realizations 400-499 x 3 axes (as gauss_like_resample.py --cov interp)
Diagnostics (printed and saved to runs/nle/<tag>/cov_theta.json):
  for every set, relative to the matched reference covariance C_ref (2LPT sets: fiducial 2LPT 0-499 x 3 axes;
  ZA sets: fiducial_ZA 400-499 x 3 axes):
    - variance ratio g_k^T C g_k / g_k^T C_ref g_k along the information direction of each parameter k,
      g_k = C_ref^-1 dt/dtheta_k (normalised); derivatives dt/dtheta from the +/- sets (central difference) and,
      for Mnu, (Mnu_p - fiducial_ZA) / 0.1
    - mean Mahalanobis distance of the set's t about its own mean, measured with C_ref (= 7 if C = C_ref)
Model (saved to runs/nle/<tag>/cov_theta.npz, used by gauss_like_resample.py --cov full):
    log C(theta) = log C_ZA(Mnu) + sum_k (theta_k - theta_fid,k) * dlogC/dtheta_k        (matrix logarithm)
  log C_ZA(Mnu): piecewise-linear interpolation of the log of the four ZA covariances in Mnu (clamped to [0, 0.4]);
  dlogC/dtheta_k = (log C_k+ - log C_k-) / step_k for the five LCDM parameters. Positive definite by construction;
  ln|C| = trace(log C). Split-half check: the derivatives from realizations 0-249 and 250-499 separately.
Usage: python cov_theta.py <tag>
"""
import json
import os
import sys

import numpy as np
import torch

from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official

torch.set_num_threads(2)
tag = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", tag)
rargs = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)["args"]
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
# parameter order of theta: Om, Ob, h, ns, s8, Mnu ; set names and full steps (theta_+ - theta_-)
LCDM = [("Om", 0, 0.02), ("Ob2", 1, 0.004), ("h", 2, 0.04), ("ns", 3, 0.04), ("s8", 4, 0.03)]
PN = ["Om", "Ob", "h", "ns", "s8", "Mnu"]
MK = [("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]


def t_of(cosmo, idx, axes=(0, 1, 2)):
    X = np.arcsinh(load_official(cosmo, idx, axes, stats) / scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


def logm(S):
    w, V = np.linalg.eigh(S)
    return (V * np.log(w)) @ V.T


def cov(T):
    n, p = T.shape
    return np.cov(T, rowvar=False) * (n - 1) / (n - p - 2)     # inverse = Hartlap-debiased precision


T = {"fiducial": t_of("fiducial", range(500))}
for p, _, _ in LCDM:
    for s in ("_p", "_m"):
        T[p + s] = t_of(p + s, range(500))
for c, _ in MK:
    T[c] = t_of(c, range(400, 500))
print({k: v.shape for k, v in T.items()}, flush=True)

# derivatives of the mean (for the information directions)
dmu = np.array([(T[p + "_p"].mean(0) - T[p + "_m"].mean(0)) / st for p, _, st in LCDM]
               + [(T["Mnu_p"].mean(0) - T["fiducial_ZA"].mean(0)) / 0.1])          # (6, 7)
out = {"tag": tag, "n_per_set": {k: len(v) for k, v in T.items()}, "diag": {}}
for name in T:
    ref = "fiducial_ZA" if name in dict(MK) else "fiducial"
    Cr, Cs = cov(T[ref]), cov(T[name])
    Pr = np.linalg.inv(Cr)
    vr = {}
    for k, pn in enumerate(PN):
        g = Pr @ dmu[k]; g /= np.linalg.norm(g)
        vr[pn] = round(float(g @ Cs @ g / (g @ Cr @ g)), 3)
    r = T[name] - T[name].mean(0)
    out["diag"][name] = {"ref": ref, "var_ratio_info_dir": vr,
                         "mahal_mean_refC": round(float(np.einsum("ni,ij,nj->n", r, Pr, r).mean()), 2)}
    print(f"{name:12s} vs {ref:11s}  var ratio along info dir of " + " ".join(f"{k}:{v:.2f}" for k, v in vr.items())
          + f"   mean Mahalanobis (ref C) {out['diag'][name]['mahal_mean_refC']:.2f}", flush=True)


def model(sel):
    L = {p: (logm(cov(T[p + "_p"][sel])) - logm(cov(T[p + "_m"][sel]))) / st for p, _, st in LCDM}
    return np.array([L[p] for p, _, _ in LCDM])                                        # (5, 7, 7)


n = len(T["Om_p"]); half = n // 2
D = model(slice(None)); D1, D2 = model(slice(0, half)), model(slice(half, n))
logCz = np.array([logm(cov(T[c])) for c, _ in MK])
# how large is the modelled change over typical offsets? relative change of the variance along each info direction
Cf = cov(T["fiducial"]); Pf = np.linalg.inv(Cf)
probe = {"Om": 0.05, "Ob": 0.005, "h": 0.1, "ns": 0.1, "s8": 0.1}
out["model_var_ratio_at_offset"] = {}
for k, (p, i, st) in enumerate(LCDM):
    row = {}
    for lab, Dk in (("all", D[k]), ("half1", D1[k]), ("half2", D2[k])):
        w, V = np.linalg.eigh(logm(Cf) + probe[PN[i]] * Dk)
        Cm = (V * np.exp(w)) @ V.T
        g = Pf @ dmu[i]; g /= np.linalg.norm(g)
        row[lab] = round(float(g @ Cm @ g / (g @ Cf @ g)), 3)
    out["model_var_ratio_at_offset"][f"{PN[i]}+{probe[PN[i]]}"] = row
    print(f"model: {PN[i]} offset +{probe[PN[i]]}: variance ratio along its info direction {row}", flush=True)
rel = [float(np.linalg.norm(D1[k] - D2[k]) / np.linalg.norm(D[k])) for k in range(5)]
out["split_half_rel_diff_dlogC"] = dict(zip(PN[:5], [round(x, 2) for x in rel]))
print("split-half |dlogC_1 - dlogC_2| / |dlogC|:", out["split_half_rel_diff_dlogC"], flush=True)
np.savez(os.path.join(run, "cov_theta.npz"), dlogC=D, dlogC_half1=D1, dlogC_half2=D2, logCz=logCz,
         mk=np.array([m for _, m in MK]), fid=np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834]))
json.dump(out, open(os.path.join(run, "cov_theta.json"), "w"), indent=1)
