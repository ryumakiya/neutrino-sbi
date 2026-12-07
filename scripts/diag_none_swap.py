"""Why are the Gaussian-likelihood posteriors narrower than the NLE without a Planck prior? Swap the parts of the
likelihood (no training; diagnostic only, not for paper numbers -- importance reweighting is used here).

For a statistic (tag), true-Mnu sets and test realizations 300-302 (z axis), prior = box only (as runs/corner none):
  1. take the saved NLE posterior samples (runs/corner/<tag>/flat_none_<set>.npz, w = -1), subsample M points
  2. at each point theta draw n samples of t from the NLE ensemble (n/5 per member) -> mu_NLE(theta), C_NLE(theta)
  3. log-likelihoods at each point: NLE itself; (a) N(mu_NLE, C_NLE) = "Gaussianised NLE"; (b) N(mu_MLP, C_NLE);
     (c) N(mu_NLE, C_fid); (d) N(mu_MLP, C_fid) = current constant-C Gaussian; (e) N(mu_MLP, C_interp(Mnu))
  4. importance weights w = L_x / L_NLE on the NLE samples (target x, proposal = NLE posterior); weighted mean / std per
     parameter, effective sample size; ratios to the NLE. (d) and (e) are checked against their own MCMC
     (runs/corner/<tag>/gauss_mlp[_covinterp]_none_<set>_flat.npz).
Also reports, at the four fixed fiducial ZA points, mu_NLE and C_NLE against the empirical mean / covariance of
realizations 400-499 x 3 axes (does the NLE reproduce the simulations' t distribution where it can be checked?),
and skewness / excess kurtosis of t from the simulations and from the NLE samples.
Usage: python diag_none_swap.py <tag> [--M 1500 --n 1000]
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy import stats as ss
from torch import nn

from neutrino_sbi.compression import MLPCompressor, hartlap_precision
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--M", type=int, default=1500); ap.add_argument("--n", type=int, default=1000)
args = ap.parse_args()
torch.set_num_threads(1)
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", args.tag)
crn = os.path.join(root, "runs", "corner", args.tag)
dev = "cuda" if torch.cuda.is_available() else "cpu"
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)
ests = [e.to(dev).eval() for e in E["estimators"]]
rargs = E["args"]
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = rargs.get("mnu_min") if rargs.get("mnu_min") is not None else lo[5]
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
TRUE = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
PN = ["Om", "Ob", "h", "ns", "s8", "Mnu"]

Cc = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
cnet = MLPCompressor(Cc["feat_mu"].shape[0], 7); cnet.load_state_dict(Cc["net"]); cnet.eval()
_scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)


def compress(cosmo, idx, axes=(2,)):
    X = np.arcsinh(load_official(cosmo, idx, axes, stats) / _scale)
    with torch.no_grad():
        return cnet(torch.as_tensor((X - Cc["feat_mu"]) / Cc["feat_sd"], dtype=torch.float32)).numpy()


# MLP mean emulator: identical recipe and seed to gauss_like_resample.py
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
C_fid = np.linalg.inv(hartlap_precision(t_cov))
MK = np.array(list(TRUE.values()))
S400 = {c: compress(c, range(400, 500), (0, 1, 2)) for c in TRUE}
Cz = np.array([np.cov(S400[c], rowvar=False) * (len(S400[c]) - 1) / (len(S400[c]) - 9) for c in TRUE])


def C_interp(m):
    m = np.clip(m, MK[0], MK[-1]); k = np.clip(np.searchsorted(MK, m, side="right") - 1, 0, 2)
    w = (m - MK[k]) / (MK[k + 1] - MK[k])
    return (1 - w)[:, None, None] * Cz[k] + w[:, None, None] * Cz[k + 1]


@torch.no_grad()
def nle_moments(th, n):
    """mean, covariance, skewness, excess kurtosis of t under the NLE ensemble at each theta (equal mixture)"""
    out_m, out_c, out_s, out_k = [], [], [], []
    for b in np.array_split(np.arange(len(th)), max(1, len(th) // 100)):
        cond = torch.as_tensor(th[b], dtype=torch.float32, device=dev)
        x = torch.cat([e.sample((n // len(ests),), condition=cond) for e in ests], 0).cpu().numpy()   # (n, B, 7)
        x = np.transpose(x, (1, 0, 2))
        m = x.mean(1); r = x - m[:, None]
        out_m.append(m); out_c.append(np.einsum("bni,bnj->bij", r, r) / (x.shape[1] - 1))
        out_s.append(ss.skew(x, axis=1)); out_k.append(ss.kurtosis(x, axis=1))
    return np.concatenate(out_m), np.concatenate(out_c), np.concatenate(out_s), np.concatenate(out_k)


@torch.no_grad()
def nle_loglike(x_obs, th):
    xo = torch.as_tensor(x_obs, dtype=torch.float32, device=dev)
    lls = []
    for b in np.array_split(np.arange(len(th)), max(1, len(th) // 2000)):
        cond = torch.as_tensor(th[b], dtype=torch.float32, device=dev)
        inp = xo[None, None].expand(1, len(b), 7)
        lls.append(torch.stack([e.log_prob(inp, condition=cond)[0] for e in ests]))
    ll = torch.cat(lls, 1)
    return (torch.logsumexp(ll, 0) - np.log(len(ests))).cpu().numpy()


def gll(x, mu, C):
    r = x - mu
    if C.ndim == 2:
        return -0.5 * np.einsum("ni,ij,nj->n", r, np.linalg.inv(C), r) - 0.5 * np.linalg.slogdet(C)[1]
    return -0.5 * np.einsum("ni,nij,nj->n", r, np.linalg.inv(C), r) - 0.5 * np.linalg.slogdet(C)[1]


res = {"tag": args.tag, "M": args.M, "n": args.n}
# (A) NLE vs simulations at the fixed fiducial points
fixed = {}
for c, m in TRUE.items():
    th = FID.copy(); th[5] = m
    mN, CN, sN, kN = nle_moments(np.tile(th, (5, 1)), args.n * 4)        # 5 x 4n samples pooled below
    mN, CN, sN, kN = mN.mean(0), CN.mean(0), sN.mean(0), kN.mean(0)
    T = S400[c]; Ce = np.cov(T, rowvar=False); sd = np.sqrt(np.diag(Ce))
    P = np.linalg.inv(Ce)
    ev = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Ce), np.linalg.solve(np.linalg.cholesky(Ce), CN).T))
    fixed[c] = {"mean_diff_over_sigma_NLE_minus_sims": ((mN - T.mean(0)) / sd).round(2).tolist(),
                "mean_diff_over_sigma_MLP_minus_sims": ((mu_mlp(th)[0] - T.mean(0)) / sd).round(2).tolist(),
                "eig_CNLE_over_Csims": np.sort(ev).round(2).tolist(),
                "skew_sims": ss.skew(T, axis=0).round(2).tolist(), "skew_NLE": sN.round(2).tolist(),
                "exkurt_sims": ss.kurtosis(T, axis=0).round(2).tolist(), "exkurt_NLE": kN.round(2).tolist()}
    print(c, json.dumps(fixed[c]), flush=True)
res["fixed_points"] = fixed

# (B) swap test on the no-Planck posteriors
rng = np.random.default_rng(0)
swap = {}
for c in ("Mnu_p", "Mnu_ppp"):
    Tobs = compress(c, range(rargs["add_local"], rargs["add_local"] + 3))
    F = np.load(os.path.join(crn, f"flat_none_{c}.npz"))
    for j in range(3):
        S = F[f"s{j}"].astype(float)
        S = S[rng.choice(len(S), min(args.M, len(S)), replace=False)]
        th = np.column_stack([S, np.full(len(S), -1.0)])                 # (Om, Ob, h, ns, s8, Mnu, w)
        x = Tobs[j]
        mN, CN, _, _ = nle_moments(th, args.n)
        mM = mu_mlp(th)
        L = {"NLE": nle_loglike(x, th),
             "a_muNLE_CNLE": gll(x, mN, CN), "b_muMLP_CNLE": gll(x, mM, CN), "c_muNLE_Cfid": gll(x, mN, C_fid),
             "d_muMLP_Cfid": gll(x, mM, C_fid), "e_muMLP_Cinterp": gll(x, mM, C_interp(th[:, 5]))}
        row = {}
        m0, s0 = S.mean(0), S.std(0)
        for k, l in L.items():
            if k == "NLE":
                continue
            lw = l - L["NLE"]; w = np.exp(lw - lw.max()); w /= w.sum()
            m = w @ S; sd = np.sqrt(w @ (S - m) ** 2)
            row[k] = {"ess": round(float(1 / (w ** 2).sum()), 1), "width_ratio": (sd / s0).round(3).tolist(),
                      "dmean_over_nle_sd": ((m - m0) / s0).round(2).tolist()}
        for k, f in (("d_muMLP_Cfid", "gauss_mlp_none"), ("e_muMLP_Cinterp", "gauss_mlp_covinterp_none")):
            G = np.load(os.path.join(crn, f"{f}_{c}_flat.npz"))[f"s{j}"]
            row[k]["MCMC_width_ratio"] = (G.std(0) / s0).round(3).tolist()
        swap[f"{c}_r{300 + j}"] = row
        print(c, 300 + j, json.dumps({k: (v["ess"], v["width_ratio"]) for k, v in row.items()}), flush=True)
res["swap"] = swap
res["param_order"] = PN
json.dump(res, open(os.path.join(run, "diag_none_swap.json"), "w"), indent=1)
