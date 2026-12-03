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

from neutrino_sbi.compression import moped_from_emulator, train_compressor, train_imnn, train_vmim
from neutrino_sbi.fisher import STEPS
from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES, nwlh_prior, train_nle
from sbi.inference import likelihood_estimator_based_potential

ap = argparse.ArgumentParser()
ap.add_argument("--stats", default="bk", choices=["pk", "bk", "pkbk"])
ap.add_argument("--compressor", default="moped", choices=["moped", "mlp", "vmim", "imnn"])
ap.add_argument("--fix-w", action="store_true")
ap.add_argument("--n-ens", type=int, default=5)
ap.add_argument("--ntest", type=int, default=200)
ap.add_argument("--ntest-za", type=int, default=100)
ap.add_argument("--ncov", type=int, default=15000)
ap.add_argument("--nwalk", type=int, default=32)
ap.add_argument("--nstep", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val-by-real", action="store_true",
                help="choose the compressor's 1/8 validation split by realization (the 3 line-of-sight axes of a local-set "
                     "realization stay together) instead of by data row")
ap.add_argument("--za-t-only", action="store_true",
                help="for the ZA test sets only save the compressed summaries t (samples_<set>.npz) without sampling; "
                     "sampling is then done with resample_nle.py")
ap.add_argument("--n-nwlh", type=int, default=None,
                help="learning-curve test: use only the first N of the shuffled nwLH sims (the 200 test sims stay the "
                     "same; compressor/NLE get 40/60%% of the remaining N-200). Local sets are unchanged.")
ap.add_argument("--tag", default=None)
ap.add_argument("--add-local", type=int, default=0,
                help="add the near-fiducial ZA sets (fiducial_ZA, Mnu_p/pp/ppp), realizations 0..N-1 x 3 axes, to "
                     "training (first half -> compressor, second half -> NLE); tests then use realizations N..499")
ap.add_argument("--mnu-min", type=float, default=None, help="lower Mnu prior edge (use 0 with --add-local)")
ap.add_argument("--transform", default="none", choices=["none", "asinh"])
ap.add_argument("--planck-prior", default=None,
                help=".npz with 'cov' (5x5 on Om,Ob,h,ns,s8 [or 6x6 incl. Mnu]); Gaussian prior centred on the "
                     "Quijote fiducial values, multiplied into the box prior during sampling (use with --fix-w)")
args = ap.parse_args()
torch.set_num_threads(2)
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[args.stats]
tag = args.tag or (f"{args.stats}_{args.compressor}" + ("_wfixed" if args.fix_w else "")
                   + (f"_local{args.add_local}" if args.add_local else "") + ("_asinh" if args.transform == "asinh" else "")
                   + ("_planck" if args.planck_prior else "") + (f"_nw{args.n_nwlh}" if args.n_nwlh else "") + ("_valreal" if args.val_by_real else ""))
out = os.path.join(os.path.dirname(__file__), "..", "runs", "nle", tag); os.makedirs(out, exist_ok=True)
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
if args.mnu_min is not None:
    lo[5] = args.mnu_min
THETA0 = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.1, -1.0])   # Mnu_p cosmology, inside prior
TRUE_ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])

# ---------------- data and splits ----------------
theta, X, sims = load_nwlh(stats)
print(f"nwLH sims available: {len(sims)}  data dim {X.shape[1]}", flush=True)
_scale = None
def tf(x):
    global _scale
    if args.transform == "none":
        return x
    if _scale is None:
        _scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
    return np.arcsinh(x / _scale)
X = tf(X)
local = {}
if args.add_local:
    for c, m in TRUE_ZA.items():
        th = FID.copy(); th[5] = m
        Xa = tf(load_official(c, range(args.add_local), (0, 1, 2), stats))   # (N*3, d), realization-major
        local[c] = (np.tile(th, (len(Xa), 1)), Xa)
    print("local sets added:", {c: len(v[1]) for c, v in local.items()}, flush=True)
rng = np.random.default_rng(args.seed)
perm = rng.permutation(len(sims))
n_te = min(args.ntest, len(sims) // 10)
te, rest = perm[:n_te], perm[n_te:]
if args.n_nwlh:
    rest = rest[: args.n_nwlh - n_te]
n_c = int(0.4 * len(rest))
ctr, ntr = rest[:n_c], rest[n_c:]
print(f"split: compressor {len(ctr)}, NLE {len(ntr)}, test {len(te)}", flush=True)

# ---------------- compressor ----------------
t0 = time.time()
half = (args.add_local // 2) * 3
th_c = np.concatenate([theta[ctr]] + [v[0][:half] for v in local.values()]) if local else theta[ctr]
X_c = np.concatenate([X[ctr]] + [v[1][:half] for v in local.values()]) if local else X[ctr]
th_n = np.concatenate([theta[ntr]] + [v[0][half:] for v in local.values()]) if local else theta[ntr]
X_n = np.concatenate([X[ntr]] + [v[1][half:] for v in local.values()]) if local else X[ntr]
if args.compressor == "moped":
    cov_sims = tf(load_official("fiducial", range(args.ncov), (2,), stats))
    comp, emu = moped_from_emulator(th_c, X_c, lo, hi, THETA0, cov_sims)
    compress = lambda x: comp(np.atleast_2d(x))
    print(f"MOPED: Ncov={len(cov_sims)} ({time.time()-t0:.0f} s)", flush=True)
else:
    feat_mu, feat_sd = X_c.mean(0), X_c.std(0)
    z = lambda x: (np.atleast_2d(x) - feat_mu) / feat_sd
    y = lambda t: (t - lo) / (hi - lo) * 2 - 1
    pv = np.random.default_rng(1).permutation(len(X_c)); nv = max(len(X_c) // 8, 20)
    if args.val_by_real:
        grp = [np.arange(len(ctr))]
        for k, v in enumerate(local.values()):
            grp.append(1_000_000 * (k + 1) + np.arange(half) // 3)
        grp = np.concatenate(grp) if local else np.arange(len(ctr))
        ug = np.random.default_rng(1).permutation(np.unique(grp)); vg = set(ug[: max(len(ug) // 8, 20)].tolist())
        isv = np.array([g in vg for g in grp])
        pv = np.r_[np.where(isv)[0], np.where(~isv)[0]]; nv = int(isv.sum())
    cdev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.compressor == "mlp":
        net, _ = train_compressor(z(X_c[pv[nv:]]), y(th_c[pv[nv:]]), z(X_c[pv[:nv]]), y(th_c[pv[:nv]]), device=cdev)
    elif args.compressor == "vmim":
        net, vl = train_vmim(z(X_c[pv[nv:]]), y(th_c[pv[nv:]]), z(X_c[pv[:nv]]), y(th_c[pv[:nv]]), device=cdev)
        print(f"VMIM: validation -log q = {vl:.3f}", flush=True)
    else:   # IMNN at the fiducial point: Quijote fiducial (covariance) + derivative sets (LCDM central, Mnu 4-point)
        zt = lambda a: z(tf(a))
        fid = zt(load_official("fiducial", range(args.ncov), (2,), stats)); nf = int(0.8 * len(fid))
        def dsets(rr, axes=(0, 1, 2)):
            D = [((zt(load_official(p + "_p", rr, axes, stats)), zt(load_official(p + "_m", rr, axes, stats))),
                  (1 / STEPS[p], -1 / STEPS[p])) for p in STEPS]
            return D
        half_l = args.add_local // 2 if args.add_local else 150
        mn = lambda rr: ((tuple(zt(load_official(c, rr, (0, 1, 2), stats)) for c in TRUE_ZA)),
                         (-21 / 1.2, 32 / 1.2, -12 / 1.2, 1 / 1.2))
        der_tr = dsets(range(0, 400)) + [mn(range(0, int(0.8 * half_l)))]
        der_va = dsets(range(400, 500)) + [mn(range(int(0.8 * half_l), half_l))]
        net, Fv = train_imnn(fid[:nf], der_tr, fid[nf:], der_va, n_out=6, device=cdev)
        print("IMNN: validation Fisher sigmas (Om,Ob,h,ns,s8,Mnu):", np.sqrt(np.diag(np.linalg.inv(Fv))).round(4), flush=True)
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
prior = nwlh_prior(mnu_min=args.mnu_min)
T = torch.as_tensor(compress(X_n), dtype=torch.float32)
TH = torch.as_tensor(th_n, dtype=torch.float32)
print(f"NLE training set: {len(TH)} (nwLH {len(ntr)} + local {len(TH)-len(ntr)})", flush=True)
ests = []
for s in range(args.n_ens):
    torch.manual_seed(100 + s)
    inf, est = train_nle(TH, T, prior=prior, model="maf", device="cpu", training_batch_size=128,
                         show_train_summary=False)
    ests.append(est)
    print(f"flow {s} trained, epochs {len(inf.summary['epochs_trained']) and inf.summary['epochs_trained'][-1]}", flush=True)

torch.save({"estimators": ests, "args": vars(args)}, os.path.join(out, "nle_ensemble.pt"))
if args.compressor != "moped":
    torch.save({"net": net.state_dict(), "feat_mu": feat_mu, "feat_sd": feat_sd, "kind": args.compressor}, os.path.join(out, "compressor.pt"))
np.savez(os.path.join(out, "summaries_nwlh.npz"), t=t_c, theta=theta, sims=sims, te=te, ctr=ctr, ntr=ntr)
free = [k for k in range(7) if not (args.fix_w and PARAM_NAMES[k] == "w")]
if args.planck_prior:
    _pp = np.load(args.planck_prior); _pidx = list(range(_pp["cov"].shape[0]))       # 0..4 (or 0..5)
    _pprec = np.linalg.inv(_pp["cov"]); _pmu = FID[_pidx].copy()
    if len(_pidx) == 6:
        _pmu[5] = 0.0
    print("Planck prior on", [PARAM_NAMES[i] for i in _pidx], "sigma:", np.sqrt(np.diag(_pp["cov"])).round(4), flush=True)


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
            if args.planck_prior:
                dlt = full[inside][:, _pidx] - _pmu
                lp[inside] += -0.5 * np.einsum("ni,ij,nj->n", dlt, _pprec, dlt)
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


res = {"tag": tag, "split": [len(ctr), len(ntr), len(te)], "summary_R2": r2, "fix_w": args.fix_w,
       "add_local": args.add_local, "mnu_min": args.mnu_min, "transform": args.transform,
       "planck_prior": args.planck_prior}
# ---------------- held-out nwLH ----------------
t0 = time.time()
rows = []
# with a Planck prior centred on the fiducial cosmology, nwLH test sims (random theta) are not valid tests
for j, i in enumerate([] if args.planck_prior else te):
    smp = sample(t_c[i], j)
    d = summarize(smp, theta[i, 5])
    d["ranks_all"] = [float((smp[:, free.index(k)] < theta[i, k]).mean()) for k in free]
    d["theta"] = theta[i].tolist(); rows.append(d)
print(f"held-out nwLH: {len(te)} sims in {time.time()-t0:.0f} s", flush=True)
mt = np.array([r["theta"][5] for r in rows])
cov = {}
if not rows:
    mt = np.zeros(0)
for b0, b1 in [(0.0, 0.2), (0.2, 0.5), (0.5, 1.01), (0.0, 1.01)]:
    sel = (mt >= b0) & (mt < b1)
    if sel.any():
        cov[f"Mnu[{b0},{b1})"] = {"n": int(sel.sum()), "cov68": float(np.mean([rows[j]["in68"] for j in np.where(sel)[0]])),
                                  "cov95": float(np.mean([rows[j]["in95"] for j in np.where(sel)[0]])),
                                  "median_sigma": float(np.median([rows[j]["mnu_std"] for j in np.where(sel)[0]]))}
R = np.array([r["ranks_all"] for r in rows]) if rows else np.zeros((0, len(free)))
if len(rows):
  cov["all_params_cov68"] = {PARAM_NAMES[k]: float(np.mean((R[:, j] >= 0.16) & (R[:, j] <= 0.84))) for j, k in enumerate(free)}
  cov["all_params_cov95"] = {PARAM_NAMES[k]: float(np.mean((R[:, j] >= 0.025) & (R[:, j] <= 0.975))) for j, k in enumerate(free)}
res["nwLH_test"] = cov
print(json.dumps(cov, indent=1), flush=True)

# ---------------- Zel'dovich-IC Quijote sets ----------------
res["ZA_sets"] = {}
for cosmo, mtrue in TRUE_ZA.items():
    Xs = tf(load_official(cosmo, range(args.add_local, args.add_local + args.ntest_za), (2,), stats))
    if len(Xs) == 0:
        print(cosmo, "not available yet", flush=True); continue
    tc = compress(Xs)
    if args.za_t_only:
        np.savez(os.path.join(out, f"samples_{cosmo}.npz"), t=tc, free=np.array(free))
        print(cosmo, "saved t only", tc.shape, flush=True); continue
    smps = [sample(tc[j], 1000 + j) for j in range(len(tc))]
    np.savez(os.path.join(out, f"samples_{cosmo}.npz"), samples=np.array(smps), t=tc, free=np.array(free))
    rr = [summarize(sm, mtrue if mtrue > 0 else None) for sm in smps]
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
