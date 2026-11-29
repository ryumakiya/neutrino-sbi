"""Fisher sigma(Mnu) evaluated at different Mnu base points (0, 0.1, 0.2, 0.4 eV), for the raw statistics and for
the compressed summaries t of trained runs, to compare with the NLE posterior width per true Mnu.

The response to Mnu is non-linear, so the Mnu derivative is taken around each base point from neighbouring sets:
  base 0   : Hahn+2020 4-point forward stencil (fiducial_ZA, Mnu_p, Mnu_pp, Mnu_ppp)
  base 0.1 : (Mnu_pp - fiducial_ZA) / 0.2        base 0.2 : (Mnu_ppp - Mnu_p) / 0.3        base 0.4 : (Mnu_ppp - Mnu_pp) / 0.2
LCDM derivatives always come from the 2LPT +/- sets around the Mnu = 0 fiducial (no other sets exist) -- caveat.
Raw statistics (P0+P2+B0, P0+P2, B0; cached public Quijote statistics, runs/../official_cache_fisher.npz):
  covariance from the 15000 fiducial sims; standard estimator (500 realizations x 3 axes) and the Coulton & Wandelt
  combined estimator (median of 20 random half splits), as scripts/fisher_cw.py.
Compressed t (each tag given): the same cached data passed through the run's compressor (same asinh transform and
  standardisation); Mnu sets restricted to realizations 300-499 (never used in training); covariance of t from the
  set at the base Mnu (realizations 300-499 x 3 axes; Hartlap). Standard estimator only (7 summaries).
Priors: none, setup A (Planck 5x5), setup B (Planck 6x6); 6 parameters (w fixed, halo nuisance fixed).
Usage: python fisher_mnu_base.py [tag ...]  -> runs/fisher_mnu_base.json
"""
import json
import os
import sys

import numpy as np
import torch

from neutrino_sbi.compression import MLPCompressor, hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS, compressed_fisher, geometric_mean

root = os.path.join(os.path.dirname(__file__), "..")
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
pl = np.load(os.path.join(root, "data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz"))
PRI = {"none": np.zeros((6, 6)), "A": np.pad(np.linalg.inv(pl["cov"]), ((0, 1), (0, 1))), "B": np.linalg.inv(pl["cov6"])}
MS = ["fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"]
BASES = [0.0, 0.1, 0.2, 0.4]
BASE_SET = {0.0: "fiducial_ZA", 0.1: "Mnu_p", 0.2: "Mnu_pp", 0.4: "Mnu_ppp"}


def dmnu(g, base):
    m = {c: g(c).mean(0) for c in MS}
    if base == 0.0:
        return mnu_derivative_hahn(*(g(c) for c in MS))
    return {0.1: (m["Mnu_pp"] - m["fiducial_ZA"]) / 0.2, 0.2: (m["Mnu_ppp"] - m["Mnu_p"]) / 0.3,
            0.4: (m["Mnu_ppp"] - m["Mnu_pp"]) / 0.2}[base]


def derivs(get, idx_lcdm, idx_mnu, base):
    D = [(get(p + "_p", idx_lcdm).mean(0) - get(p + "_m", idx_lcdm).mean(0)) / STEPS[p] for p in STEPS]
    D.append(dmnu(lambda c: get(c, idx_mnu), base))
    return np.array(D)


def sig(F, pr):
    Fk = F + PRI[pr]
    if np.linalg.eigvalsh(Fk).min() <= 0:
        return np.nan
    return float(np.sqrt(np.linalg.inv(Fk)[5, 5]))


res = {"raw": {}, "t": {}}
rng = np.random.default_rng(1)
splits = [np.sort(p) for p in (rng.permutation(500) for _ in range(20))]
for label, stats in [("P0+P2+B0", ["pk", "bk"]), ("P0+P2", ["pk"]), ("B0", ["bk"])]:
    cov = np.concatenate([A[f"{s}_cov"] for s in stats], 1); Ci = hartlap_precision(cov)
    get = lambda c, idx: np.concatenate([A[f"{s}_{c}"][idx].reshape(-1, A[f"{s}_{c}"].shape[-1]) for s in stats], 1)
    for b in BASES:
        Dall = derivs(get, np.arange(500), np.arange(500), b)
        F500 = Dall @ Ci @ Dall.T
        comb = []
        for p in splits:
            a_, b_ = p[:250], p[250:]
            Da, Db = derivs(get, a_, a_, b), derivs(get, b_, b_, b)
            Fs = Db @ Ci @ Db.T; comb.append(geometric_mean(Fs, compressed_fisher(Da, Db, Ci, cov)))
        res["raw"][f"{label}|{b}"] = {pr: {"std500": round(sig(F500, pr), 4),
                                           "comb": round(float(np.nanmedian([sig(F, pr) for F in comb])), 4)} for pr in PRI}
        print("raw", label, b, res["raw"][f"{label}|{b}"], flush=True)

for tag in sys.argv[1:]:
    run = os.path.join(root, "runs", "nle", tag)
    rargs = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)["args"]
    stats = {"pk": ["pk"], "bk": ["bk"], "pkbk": ["pk", "bk"]}[rargs["stats"]]
    C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
    nout = [v for k, v in C["net"].items() if k.endswith("weight")][-1].shape[0]
    net = MLPCompressor(C["feat_mu"].shape[0], nout, dropout=0.0); net.load_state_dict(C["net"]); net.eval()
    scale = np.median(np.abs(np.concatenate([A[f"{s}_cov"][:1000] for s in stats], 1)), 0)   # fiducial 0-999, z axis
    cache = {}

    def get(c, idx):
        key = (c, tuple(idx))
        if key not in cache:
            X = np.concatenate([A[f"{s}_{c}"][idx].reshape(-1, A[f"{s}_{c}"].shape[-1]) for s in stats], 1)
            with torch.no_grad():
                cache[key] = net(torch.as_tensor((np.arcsinh(X / scale) - C["feat_mu"]) / C["feat_sd"],
                                                 dtype=torch.float32)).numpy()
        return cache[key]
    test = np.arange(300, 500)
    for b in BASES:
        D = derivs(get, np.arange(500), test, b)
        prec = hartlap_precision(get(BASE_SET[b], test))
        res["t"][f"{tag}|{b}"] = {pr: round(sig(D @ prec @ D.T, pr), 4) for pr in PRI}
        print("t", tag, b, res["t"][f"{tag}|{b}"], flush=True)
json.dump(res, open(os.path.join(root, "runs", "fisher_mnu_base.json"), "w"), indent=1)
