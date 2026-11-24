"""Redesigned NLE test (after the literature re-check, docs/literature_review.md).

- One data definition for training and testing (src/neutrino_sbi/datasets.py).
- nwLH split by simulation into: compressor-train / NLE-train / held-out test (disjoint).
- Compressors: 'moped' (quadratic-emulator derivatives at theta0 inside the prior + public fiducial
  covariance) and 'mlp' (regression); both feed a 5-member NLE ensemble (sbi MAF).
- Posterior: emcee on sum-of-likelihoods ensemble + uniform nwLH prior; optional w fixed to -1
  (same parameter set as Hahn+2020's cosmological parameters).
- Tests: held-out nwLH (coverage per parameter and in Mnu bins), and Zel'dovich-IC Quijote sets
  fiducial_ZA (Mnu=0, outside the prior: 95% upper limits), Mnu_p/pp/ppp (0.1/0.2/0.4 eV).
Usage: python run_nle.py --stats bk --compressor moped [--fix-w] [--ntest-za 100] [--tag name]
"""
import argparse
import json
import os
import time

import emcee
import numpy as np
import torch

from neutrino_sbi.compression import moped_from_emulator, train_compressor
from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES, nwlh_prior, train_nle
from sbi.inference import likelihood_estimator_based_potential

ap = argparse.ArgumentParser()
ap.add_argument("--stats", default="bk", choices=["pk", "bk", "pkbk"])
ap.add_argument("--compressor", default="moped", choices=["moped", "mlp"])
ap.add_argument("--fix-w", action="store_true")
ap.add_argument("--n-ens", type=int, default=5)
ap.add_argument("--ntest", type=int, default=200)
ap.add_argument("--ntest-za", type=int, default=100)
ap.add_argument("--ncov", type=int, default=15000)
ap.add_argument("--nwalk", type=int, default=32)
ap.add_argument("--nstep", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=None)
args = ap.parse_args()
torch.set_num_threads(2)
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[args.stats]
tag = args.tag or f"{args.stats}_{args.compressor}" + ("_wfixed" if args.fix_w else "")
out = os.path.join(os.path.dirname(__file__), "..", "runs", "nle", tag); os.makedirs(out, exist_ok=True)
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
THETA0 = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.1, -1.0])   # Mnu_p cosmology, inside prior
TRUE_ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}

# ---------------- data and splits ----------------
theta, X, sims = load_nwlh(stats)
print(f"nwLH sims available: {len(sims)}  data dim {X.shape[1]}", flush=True)
rng = np.random.default_rng(args.seed)
perm = rng.permutation(len(sims))
n_te = min(args.ntest, len(sims) // 10)
te, rest = perm[:n_te], perm[n_te:]
n_c = int(0.4 * len(rest))
ctr, ntr = rest[:n_c], rest[n_c:]
print(f"split: compressor {len(ctr)}, NLE {len(ntr)}, test {len(te)}", flush=True)

# ---------------- compressor ----------------
t0 = time.time()
if args.compressor == "moped":
    cov_sims = load_official("fiducial", range(args.ncov), (2,), stats)
    comp, emu = moped_from_emulator(theta[ctr], X[ctr], lo, hi, THETA0, cov_sims)
    compress = lambda x: comp(np.atleast_2d(x))
    print(f"MOPED: Ncov={len(cov_sims)} ({time.time()-t0:.0f} s)", flush=True)
else:
    feat_mu, feat_sd = X[ctr].mean(0), X[ctr].std(0)
    z = lambda x: (np.atleast_2d(x) - feat_mu) / feat_sd
    y = lambda t: (t - lo) / (hi - lo) * 2 - 1
    nv = max(len(ctr) // 8, 20)
    net, _ = train_compressor(z(X[ctr[nv:]]), y(theta[ctr[nv:]]), z(X[ctr[:nv]]), y(theta[ctr[:nv]]),
                              device="cuda" if torch.cuda.is_available() else "cpu")
    dev = next(net.parameters()).device
    def compress(x):
        with torch.no_grad():
            return net(torch.as_tensor(z(x), dtype=torch.float32, device=dev)).cpu().numpy()
t_c = compress(X)
# fraction of variance in each true parameter explained linearly by the summaries (held-out)
A = np.c_[np.ones(len(te)), t_c[te]]
r2 = {}
for k, n in enumerate(PARAM_NAMES):
    coef, *_ = np.linalg.lstsq(np.c_[np.ones(len(ntr)), t_c[ntr]], theta[ntr, k], rcond=None)
    pred = A @ coef
    r2[n] = float(1 - ((pred - theta[te, k]) ** 2).sum() / ((theta[te, k] - theta[te, k].mean()) ** 2).sum())
print("linear R^2 of summaries (test):", {k: round(v, 3) for k, v in r2.items()}, flush=True)

# ---------------- NLE ensemble ----------------
prior = nwlh_prior()
T = torch.as_tensor(t_c[ntr], dtype=torch.float32)
TH = torch.as_tensor(theta[ntr], dtype=torch.float32)
ests = []
for s in range(args.n_ens):
    torch.manual_seed(100 + s)
    inf, est = train_nle(TH, T, prior=prior, model="maf", device="cpu", training_batch_size=128,
                         show_train_summary=False)
    ests.append(est)
    print(f"flow {s} trained, epochs {len(inf.summary['epochs_trained']) and inf.summary['epochs_trained'][-1]}", flush=True)

free = [k for k in range(7) if not (args.fix_w and PARAM_NAMES[k] == "w")]


def make_logpost(x_obs):
    pots = [likelihood_estimator_based_potential(e, prior, torch.as_tensor(x_obs, dtype=torch.float32)[None], enable_transform=False)[0]
            for e in ests]
    def logpost(p):  # p (nwalk, nfree)
        full = np.tile(THETA0, (len(p), 1)); full[:, free] = p
        inside = np.all((full >= lo) & (full <= hi), axis=1)
        lp = np.full(len(p), -np.inf)
        if inside.any():
            th = torch.as_tensor(full[inside], dtype=torch.float32)
            with torch.no_grad():
                ll = torch.stack([pot(th) for pot in pots])         # (n_ens, n) log-lik + log-prior
            lp[inside] = (torch.logsumexp(ll, 0) - np.log(len(pots))).numpy()
        return lp
    return logpost


def sample(x_obs, seed):
    r = np.random.default_rng(seed)
    p0 = lo[free] + (hi[free] - lo[free]) * r.uniform(size=(args.nwalk, len(free)))
    s = emcee.EnsembleSampler(args.nwalk, len(free), make_logpost(x_obs), vectorize=True)
    s.run_mcmc(p0, args.nstep, progress=False)
    return s.get_chain(discard=args.nstep // 3, flat=True, thin=5)


def summarize(samples, truth=None):
    k = free.index(5)
    m = samples[:, k]
    d = {"mnu_mean": float(m.mean()), "mnu_std": float(m.std()), "mnu_ul95": float(np.quantile(m, 0.95))}
    if truth is not None:
        q = float((m < truth).mean())
        d.update(rank=q, in68=bool(0.16 <= q <= 0.84), in95=bool(0.025 <= q <= 0.975), below_ul95=bool(truth <= d["mnu_ul95"]))
    return d


res = {"tag": tag, "split": [len(ctr), len(ntr), len(te)], "summary_R2": r2, "fix_w": args.fix_w}
# ---------------- held-out nwLH ----------------
t0 = time.time()
rows = []
for j, i in enumerate(te):
    smp = sample(t_c[i], j)
    d = summarize(smp, theta[i, 5])
    d["ranks_all"] = [float((smp[:, free.index(k)] < theta[i, k]).mean()) for k in free]
    d["theta"] = theta[i].tolist(); rows.append(d)
print(f"held-out nwLH: {len(te)} sims in {time.time()-t0:.0f} s", flush=True)
mt = np.array([r["theta"][5] for r in rows])
cov = {}
for b0, b1 in [(0.0, 0.2), (0.2, 0.5), (0.5, 1.01), (0.0, 1.01)]:
    sel = (mt >= b0) & (mt < b1)
    if sel.any():
        cov[f"Mnu[{b0},{b1})"] = {"n": int(sel.sum()), "cov68": float(np.mean([rows[j]["in68"] for j in np.where(sel)[0]])),
                                  "cov95": float(np.mean([rows[j]["in95"] for j in np.where(sel)[0]])),
                                  "median_sigma": float(np.median([rows[j]["mnu_std"] for j in np.where(sel)[0]]))}
R = np.array([r["ranks_all"] for r in rows])
cov["all_params_cov68"] = {PARAM_NAMES[k]: float(np.mean((R[:, j] >= 0.16) & (R[:, j] <= 0.84))) for j, k in enumerate(free)}
cov["all_params_cov95"] = {PARAM_NAMES[k]: float(np.mean((R[:, j] >= 0.025) & (R[:, j] <= 0.975))) for j, k in enumerate(free)}
res["nwLH_test"] = cov
print(json.dumps(cov, indent=1), flush=True)

# ---------------- Zel'dovich-IC Quijote sets ----------------
res["ZA_sets"] = {}
for cosmo, mtrue in TRUE_ZA.items():
    Xs = load_official(cosmo, range(args.ntest_za), (2,), stats)
    if len(Xs) == 0:
        print(cosmo, "not available yet", flush=True); continue
    tc = compress(Xs)
    rr = [summarize(sample(tc[j], 1000 + j), mtrue if mtrue > 0 else None) for j in range(len(tc))]
    d = {"n": len(rr), "mean_of_mnu_mean": float(np.mean([r["mnu_mean"] for r in rr])),
         "median_sigma": float(np.median([r["mnu_std"] for r in rr])),
         "median_ul95": float(np.median([r["mnu_ul95"] for r in rr]))}
    if mtrue > 0:
        d.update(cov68=float(np.mean([r["in68"] for r in rr])), cov95=float(np.mean([r["in95"] for r in rr])))
    res["ZA_sets"][cosmo] = d
    print(cosmo, json.dumps(d), flush=True)

json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
json.dump(rows, open(os.path.join(out, "nwlh_test_rows.json"), "w"))
print("saved", out)
