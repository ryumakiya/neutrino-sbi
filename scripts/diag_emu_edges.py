"""Auxiliary diagnostics for the no-Planck width difference (NLE vs Gaussian likelihood); no training.

(i) accuracy of the mean models across the parameter box, on the 200 held-out nwLH test sims (z axis):
    residual r = t - mu(theta_true) for mu = MLP emulator (gauss_like_resample.py recipe) and mu = NLE mean
    (2,000 NLE samples per test theta); chi2 = r^T C_fid^-1 r (expected ~7 + model error); reported in bins of each
    parameter's position in the box (inner half vs outer quarters), plus the mean over all.
(iii) prior-edge effect: the no-Planck posteriors (runs/corner/<tag>/*none*_flat.npz) truncated to the inner part of
    the box in Ob, h, ns (|x - centre| < 0.4 x box width, i.e. the inner 80%); width ratio Gaussian / NLE before and
    after the truncation (truncating samples = posterior under the narrower box prior, exact).
Usage: python diag_emu_edges.py <tag>  -> runs/nle/<tag>/diag_emu_edges.json
"""
import json
import os
import sys

import numpy as np
import torch
from torch import nn

from neutrino_sbi.compression import hartlap_precision
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW

torch.set_num_threads(1)
tag = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", tag)
crn = os.path.join(root, "runs", "corner", tag)
dev = "cuda" if torch.cuda.is_available() else "cpu"
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)
ests = [e.to(dev).eval() for e in E["estimators"]]
rargs = E["args"]
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = rargs.get("mnu_min") if rargs.get("mnu_min") is not None else lo[5]
Z = np.load(os.path.join(run, "gauss_cache.npz")); th_tr, t_tr, t_cov = Z["th_tr"], Z["t_tr"], Z["t_cov"]
torch.manual_seed(0)
u = lambda th: torch.as_tensor((np.atleast_2d(th) - lo) / (hi - lo) * 2 - 1, dtype=torch.float32)
tm, ts = t_tr.mean(0), t_tr.std(0)
U, Y = u(th_tr), torch.as_tensor((t_tr - tm) / ts, dtype=torch.float32)
pv = torch.randperm(len(U)); nv = len(U) // 8; va, tr = pv[:nv], pv[nv:]
em = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 7))
opt = torch.optim.AdamW(em.parameters(), lr=3e-3, weight_decay=1e-5)
best, state, wait = np.inf, None, 0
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
mu_mlp = lambda th: em(u(th)).detach().numpy() * ts + tm
P = hartlap_precision(t_cov)
PN = ["Om", "Ob", "h", "ns", "s8", "Mnu", "w"]

S = np.load(os.path.join(run, "summaries_nwlh.npz")); te = S["te"][:200]
T, TH = S["t"][te], S["theta"][te]
with torch.no_grad():
    cond = torch.as_tensor(TH, dtype=torch.float32, device=dev)
    mN = torch.cat([e.sample((400,), condition=cond) for e in ests], 0).mean(0).cpu().numpy()
out = {"tag": tag}
for name, m in (("MLP", mu_mlp(TH)), ("NLE_mean", mN)):
    r = T - m; chi2 = np.einsum("ni,ij,nj->n", r, P, r)
    pos = np.abs((TH - (np.array(NWLH_LOW) + np.array(NWLH_HIGH)) / 2) / (np.array(NWLH_HIGH) - np.array(NWLH_LOW)))
    out[name] = {"chi2_mean_all": round(float(chi2.mean()), 2),
                 "chi2_mean_inner_half_vs_outer": {PN[k]: [round(float(chi2[pos[:, k] < 0.25].mean()), 2),
                                                          round(float(chi2[pos[:, k] >= 0.25].mean()), 2)] for k in range(7)}}
    print(name, json.dumps(out[name]), flush=True)
# (iii) prior-edge truncation of the no-Planck posteriors
c0 = (np.array(NWLH_LOW) + np.array(NWLH_HIGH)) / 2; wd = np.array(NWLH_HIGH) - np.array(NWLH_LOW)
trunc = {}
for c in ("Mnu_p", "Mnu_ppp"):
    N = np.load(os.path.join(crn, f"flat_none_{c}.npz"))
    for lab, f in (("fid", "gauss_mlp_none"), ("interp", "gauss_mlp_covinterp_none")):
        G = np.load(os.path.join(crn, f"{f}_{c}_flat.npz"))
        for j in range(3):
            x0, x1 = N[f"s{j}"], G[f"s{j}"]
            keep = lambda x: np.all(np.abs(x[:, 1:4] - c0[1:4]) < 0.4 * wd[1:4], axis=1)
            a, b = x0[keep(x0)], x1[keep(x1)]
            trunc[f"{c}_r{300 + j}_{lab}"] = {"full_box": (x1.std(0) / x0.std(0)).round(3).tolist(),
                                              "inner80_ObhNs": (b.std(0) / a.std(0)).round(3).tolist(),
                                              "kept_frac_nle_gauss": [round(float(keep(x0).mean()), 2), round(float(keep(x1).mean()), 2)]}
avg = {}
for lab in ("fid", "interp"):
    for key in ("full_box", "inner80_ObhNs"):
        avg[f"{lab}_{key}"] = np.mean([v[key] for k, v in trunc.items() if k.endswith(lab)], 0).round(3).tolist()
out["truncation"] = trunc; out["truncation_avg"] = avg
print("truncation averages (Om, Ob, h, ns, s8, Mnu):", json.dumps(avg), flush=True)
json.dump(out, open(os.path.join(run, "diag_emu_edges.json"), "w"), indent=1)
