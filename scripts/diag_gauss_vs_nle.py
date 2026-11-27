"""Why does the Gaussian likelihood lose coverage for B but not for P / P+B? Diagnostics on the near-fiducial ZA sets
(fiducial_ZA, Mnu_p/pp/ppp: fixed true theta), using realizations never used in training (300-499, z axis).

 (1) mean-emulator bias: (mean t over realizations - mu_MLP(theta_true)) / sigma(t), per component
 (2) shape: Mahalanobis distance d^2 = (t - tbar)^T C^-1 (t - tbar) vs chi^2_7 (KS p, mean, 95% quantile);
     per-component skewness and excess kurtosis
 (3) covariance vs theta: per-set covariance of t relative to the fiducial (2LPT) covariance used by the Gaussian
     likelihood: diag ratio, and the variance of t along the Mnu-information direction
 (4) quick coverage without MCMC: linearised Gaussian likelihood around the truth + Planck setup-B prior gives a
     Gaussian posterior for Mnu; coverage on realizations 300-399 with
       (a) mu = MLP emulator,                 C = fiducial          (as the Gaussian-likelihood MCMC)
       (b) mu = empirical mean of 400-499,     C = fiducial
       (c) mu = empirical mean of 400-499,     C = per-set covariance of 400-499
Usage: python diag_gauss_vs_nle.py <tag>    -> runs/nle/<tag>/diag_gauss_vs_nle.json
"""
import json
import os
import sys

import numpy as np
import torch
from scipy import stats as ss
from torch import nn

from neutrino_sbi.compression import MLPCompressor, hartlap_precision
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES

torch.set_num_threads(1)
tag = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", tag)
rargs = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)["args"]
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = rargs.get("mnu_min") or lo[5]
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
TRUE = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
free = [0, 1, 2, 3, 4, 5]
pl = np.load(os.path.join(root, "data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz"))

C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
_scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)


def compress(cosmo, idx):
    X = np.arcsinh(load_official(cosmo, idx, (2,), stats) / _scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


Z = np.load(os.path.join(run, "gauss_cache.npz"))        # written by gauss_like_resample.py
th_tr, t_tr, t_cov = Z["th_tr"], Z["t_tr"], Z["t_cov"]
prec_f = hartlap_precision(t_cov); Cf = np.linalg.inv(prec_f); sd_f = np.sqrt(np.diag(Cf))

# MLP mean emulator: identical recipe and seed to gauss_like_resample.py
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
mu = lambda th: em(u(th)).detach().numpy() * ts + tm


def jac(th0):
    J = []
    for k in free:
        h = 1e-3 * (hi[k] - lo[k]); a, b = th0.copy(), th0.copy(); a[k] += h; b[k] -= h
        J.append((mu(a)[0] - mu(b)[0]) / (2 * h))
    return np.array(J).T          # (7 summaries, 6 params)


Pi = np.linalg.inv(pl["cov6"])    # setup B prior precision on (Om, Ob, h, ns, s8, Mnu), centred on the truth
out = {"tag": tag, "emulator_val_mse": best}
Tall = {c: compress(c, range(300, 500)) for c in TRUE}
for c, m in TRUE.items():
    th0 = FID.copy(); th0[5] = m
    T = Tall[c]; Ttest, Tref = T[:100], T[100:]
    Cs = np.cov(T, rowvar=False)
    d = {}
    # (1)
    d["bias_emu_over_sigma"] = ((T.mean(0) - mu(th0)[0]) / sd_f).round(3).tolist()
    d["bias_noise"] = round(1 / np.sqrt(len(T)), 3)
    # (2)
    r = T - T.mean(0)
    d2f = np.einsum("ni,ij,nj->n", r, prec_f, r)
    d2s = np.einsum("ni,ij,nj->n", r, np.linalg.inv(Cs), r)
    d["mahal_fidC"] = {"mean": round(float(d2f.mean()), 2), "q95": round(float(np.quantile(d2f, 0.95)), 2),
                       "ks_p_chi2_7": float(ss.kstest(d2f, "chi2", args=(7,)).pvalue)}
    d["mahal_ownC"] = {"mean": round(float(d2s.mean()), 2), "q95": round(float(np.quantile(d2s, 0.95)), 2),
                       "ks_p_chi2_7": float(ss.kstest(d2s, "chi2", args=(7,)).pvalue), "chi2_7_q95": 14.07}
    d["skew"] = ss.skew(T, axis=0).round(2).tolist()
    d["excess_kurt"] = ss.kurtosis(T, axis=0).round(2).tolist()
    # (3)
    J = jac(th0)
    g = prec_f @ J[:, 5]; g /= np.linalg.norm(g)       # direction in t carrying the Mnu information (C^-1 dmu/dMnu)
    d["var_ratio_diag_own_over_fid"] = (np.diag(Cs) / np.diag(Cf)).round(3).tolist()
    d["var_ratio_mnu_direction"] = round(float(g @ Cs @ g / (g @ Cf @ g)), 3)
    # (4) linearised Gaussian posterior for Mnu (Planck setup-B prior centred on the truth)
    cov_res = {}
    for name, mu0, P in [("a_emu_fidC", mu(th0)[0], prec_f), ("b_emp_fidC", Tref.mean(0), prec_f),
                         ("c_emp_ownC", Tref.mean(0), hartlap_precision(Tref))]:
        F = J.T @ P @ J + Pi; S = np.linalg.inv(F)
        dth = (S @ J.T @ P @ (Ttest - mu0).T).T          # posterior mean shift from the truth (6 params)
        z = dth[:, 5] / np.sqrt(S[5, 5])
        cov_res[name] = {"sigma_mnu": round(float(np.sqrt(S[5, 5])), 4), "mean_shift_over_sigma": round(float(z.mean()), 3),
                         "cov68": float(np.mean(np.abs(z) < 1)), "cov95": float(np.mean(np.abs(z) < 1.96))}
    d["linear_gauss_coverage"] = cov_res
    out[c] = d
    print(c, json.dumps(d), flush=True)
json.dump(out, open(os.path.join(run, "diag_gauss_vs_nle.json"), "w"), indent=1)
