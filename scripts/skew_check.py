"""Is the skewness / excess kurtosis of the compressed summaries t at the fixed points real, and does the NLE miss it?
(no training)

For P+B and B (saved MLP compressors) and the four ZA sets (fiducial_ZA, Mnu_p/pp/ppp):
  - test realizations 400-499 x 3 axes (not used in any training) and NLE-training realizations 150-299 x 3 axes
  - skewness and excess kurtosis per component of t; errors by a bootstrap over realizations (the 3 axes of a
    realization are resampled together, 4000 resamples), z = value / bootstrap sd, two-sided p-value
  - multiple comparisons over 7 components x 4 sets x 2 statistics = 56 tests per quantity: Holm-Bonferroni
  - the NLE values at the same points (runs/nle/<tag>/diag_none_swap.json, ~4000 NLE samples per point)
Output: runs/diag_none/skew_check.json
"""
import json
import os

import numpy as np
import torch
from scipy import stats as ss

from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official

torch.set_num_threads(1)
root = os.path.join(os.path.dirname(__file__), "..")
SETS = ["fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"]
rng = np.random.default_rng(0)
out, pv = {}, {"skew": [], "kurt": []}
for st in ("pkbk", "bk"):
    tag = f"{st}_mlp_wfixed_local300_asinh_planck"; run = os.path.join(root, "runs", "nle", tag)
    stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
    C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
    net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
    scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
    nle = json.load(open(os.path.join(run, "diag_none_swap.json")))["fixed_points"]
    for c in SETS:
        for lab, idx in (("test400-499", range(400, 500)), ("train150-299", range(150, 300))):
            X = np.arcsinh(load_official(c, idx, (0, 1, 2), stats) / scale)
            with torch.no_grad():
                t = net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()
            nr = len(t) // 3; tt = t.reshape(nr, 3, 7)                        # realization-major (axes 0,1,2)
            sk, ku = ss.skew(t, axis=0), ss.kurtosis(t, axis=0)
            B = rng.integers(0, nr, size=(4000, nr))
            bs = np.array([ss.skew(tt[b].reshape(-1, 7), axis=0) for b in B]); bk = np.array([ss.kurtosis(tt[b].reshape(-1, 7), axis=0) for b in B])
            se_s, se_k = bs.std(0), bk.std(0)
            p_s = 2 * ss.norm.sf(np.abs(sk / se_s)); p_k = 2 * ss.norm.sf(np.abs(ku / se_k))
            out[f"{st}|{c}|{lab}"] = {"skew": sk.round(2).tolist(), "skew_se": se_s.round(2).tolist(),
                                      "exkurt": ku.round(2).tolist(), "exkurt_se": se_k.round(2).tolist(),
                                      "p_skew": p_s.tolist(), "p_exkurt": p_k.tolist(),
                                      "nle_skew": nle[c]["skew_NLE"], "nle_exkurt": [round(x, 2) for x in nle[c]["exkurt_NLE"]],
                                      "n": len(t)}
            if lab == "test400-499":
                pv["skew"] += [(f"{st}|{c}|t{k}", p) for k, p in enumerate(p_s)]
                pv["kurt"] += [(f"{st}|{c}|t{k}", p) for k, p in enumerate(p_k)]
            # does the NLE value lie within the sims' bootstrap range? z of (NLE - sims)
            out[f"{st}|{c}|{lab}"]["z_nle_minus_sims_skew"] = ((np.array(nle[c]["skew_NLE"]) - sk) / se_s).round(1).tolist()
            print(st, c, lab, "skew", sk.round(2), "+-", se_s.round(2), "| NLE", nle[c]["skew_NLE"], flush=True)


def holm(pl, alpha=0.05):
    pl = sorted(pl, key=lambda x: x[1]); m = len(pl); sig = []
    for i, (k, p) in enumerate(pl):
        if p <= alpha / (m - i):
            sig.append((k, float(p)))
        else:
            break
    return sig


out["holm_significant_skew_test_sets"] = holm(pv["skew"])
out["holm_significant_exkurt_test_sets"] = holm(pv["kurt"])
out["n_tests_each"] = len(pv["skew"])
print("Holm-significant skewness (test realizations, 56 tests):", out["holm_significant_skew_test_sets"])
print("Holm-significant excess kurtosis:", out["holm_significant_exkurt_test_sets"])
os.makedirs(os.path.join(root, "runs", "diag_none"), exist_ok=True)
json.dump(out, open(os.path.join(root, "runs", "diag_none", "skew_check.json"), "w"), indent=1)
