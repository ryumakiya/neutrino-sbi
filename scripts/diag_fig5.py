"""(fig. 5 re-examination; header copied from diag_gauss_vs_nle.py) Why does the Gaussian likelihood lose coverage for B but not for P / P+B? Diagnostics on the near-fiducial ZA sets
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


def compress3(cosmo):
    X = np.arcsinh(load_official(cosmo, range(400, 500), (0, 1, 2), stats) / _scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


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



# ---- fig. 5 re-examination (12/7): split the variance increase along the Mnu information direction into
# initial-condition (ZA vs 2LPT) and Mnu dependence. Sets: realizations 300-499 (z axis) as in fig. 5, and
# 400-499 x 3 axes (the covariances used by --cov za / interp).
def hcov(T):
    n, p = T.shape
    return np.cov(T, rowvar=False) * (n - 1) / (n - p - 2)
S300 = {c: compress(c, range(300, 500)) for c in TRUE}
S400 = {c: compress3(c) for c in TRUE}
Cza = hcov(S400["fiducial_ZA"])
refs = {"2LPT": Cf, "ZA": Cza}
out = {"tag": tag}
dza = (S400["Mnu_p"].mean(0) - S400["fiducial_ZA"].mean(0)) / 0.1
for c, m in TRUE.items():
    th0 = FID.copy(); th0[5] = m
    J5 = jac(th0)[:, 5]
    row = {}
    for sname, S in (("r300-499z", S300[c]), ("r400-499x3", S400[c])):
        Cs = np.cov(S, rowvar=False)
        for rname, Cr in refs.items():
            Pr = np.linalg.inv(Cr)
            for dname, v in (("emu_dir_fidC", prec_f @ J5), ("emu_dir_refC", Pr @ J5), ("ZAdiff_dir_refC", Pr @ dza)):
                g = v / np.linalg.norm(v)
                row[f"{sname} | ref {rname} | {dname}"] = round(float(g @ Cs @ g / (g @ Cr @ g)), 3)
    out[c] = row
    print(c, json.dumps(row, indent=0), flush=True)
# covariances actually used by the Gaussian MCMC (400-499 x 3, Hartlap-scaled), along the fig. 5 direction at 0.4 eV
th0 = FID.copy(); th0[5] = 0.4; g = prec_f @ jac(th0)[:, 5]; g /= np.linalg.norm(g)
out["used_cov_var_along_fig5_dir_at_0.4eV_over_2LPT"] = {c: round(float(g @ hcov(S400[c]) @ g / (g @ Cf @ g)), 3) for c in TRUE}
print("used covariances along the fig.5 direction at 0.4 eV, / 2LPT:", out["used_cov_var_along_fig5_dir_at_0.4eV_over_2LPT"])
json.dump(out, open(os.path.join(run, "diag_fig5.json"), "w"), indent=1)
