"""Fisher information carried by the compressed summaries t (draft 3.9 (a)), compared with the uncompressed Fisher.

For a trained run (MLP compressor), compress the Quijote derivative sets and compute
  F_t = (dt/dtheta)^T C_t^-1 (dt/dtheta)   on (Om, Ob, h, ns, s8, Mnu)
  - dt/dtheta: LCDM parameters from the 2LPT +/- sets (realizations 0-499, 3 axes; central difference with the
    Quijote steps, scripts/fisher STEPS); Mnu from fiducial_ZA, Mnu_p/pp/ppp (realizations 300-499, 3 axes, never used
    in training) with the Hahn+2020 4-point forward stencil
  - C_t: (a) fiducial 2LPT 15000 sims (z axis), (b) fiducial_ZA realizations 300-499 x 3 axes; Hartlap-corrected
Prints marginalised sigma(Mnu) with no prior, setup-A prior (Planck 5x5 on Om..s8) and setup-B prior (Planck 6x6),
plus a split-half version of the derivatives (two halves of the realizations) to show derivative noise.
Usage: python fisher_compressed_t.py [tag]  -> runs/nle/<tag>/fisher_t.json
"""
import json
import os
import sys

import numpy as np
import torch

from neutrino_sbi.compression import MLPCompressor, hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.datasets import load_official
from neutrino_sbi.fisher import STEPS

tag = sys.argv[1] if len(sys.argv) > 1 else "pkbk_mlp_wfixed_local300_asinh_planck"
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", tag)
rargs = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)["args"]
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
nout = [v for k, v in C["net"].items() if k.endswith("weight")][-1].shape[0]
net = MLPCompressor(C["feat_mu"].shape[0], nout, dropout=0.0); net.load_state_dict(C["net"]); net.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)


def t_of(cosmo, idx, axes=(0, 1, 2)):
    X = np.arcsinh(load_official(cosmo, idx, axes, stats) / scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


T = {}
for p in STEPS:
    for s in ("_p", "_m"):
        T[p + s] = t_of(p + s, range(500))
for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"):
    T[c] = t_of(c, range(300, 500))
cov = {"fidZA": T["fiducial_ZA"]}
if os.path.exists(os.path.join(run, "gauss_cache.npz")):
    cov["fid2LPT"] = np.load(os.path.join(run, "gauss_cache.npz"))["t_cov"]
pl = np.load(os.path.join(root, "data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz"))


def derivs(sel):
    D = [(T[p + "_p"][sel(len(T[p + "_p"]))].mean(0) - T[p + "_m"][sel(len(T[p + "_m"]))].mean(0)) / STEPS[p] for p in STEPS]
    n = len(T["fiducial_ZA"])
    D.append(mnu_derivative_hahn(*(T[c][sel(n)] for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"))))
    return np.array(D)          # (6, n_summaries)


def sig(F):
    out = {}
    for name, P in [("no_prior", np.zeros((6, 6))), ("setupA", np.pad(np.linalg.inv(pl["cov"]), ((0, 1), (0, 1)))),
                    ("setupB", np.linalg.inv(pl["cov6"]))]:
        out[name] = round(float(np.sqrt(np.linalg.inv(F + P)[5, 5])), 4)
    return out


res = {"tag": tag}
for cn, cs in cov.items():
    prec = hartlap_precision(cs)
    for half, sel in [("all", lambda n: slice(0, n)), ("half_a", lambda n: slice(0, n // 2)), ("half_b", lambda n: slice(n // 2, n))]:
        D = derivs(sel)
        res[f"{cn}|{half}"] = sig(D @ prec @ D.T)
        print(cn, half, res[f"{cn}|{half}"], flush=True)
json.dump(res, open(os.path.join(run, "fisher_t.json"), "w"), indent=1)
