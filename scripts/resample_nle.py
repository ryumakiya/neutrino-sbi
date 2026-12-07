"""Re-run only the posterior sampling for a trained NLE run (no retraining), optionally with a
different prior, with the likelihood ensemble evaluated on the GPU inside emcee (vectorized), and
with emcee's autocorrelation-time convergence check.

Inputs: runs/nle/<tag>/nle_ensemble.pt and samples_<cosmo>.npz (compressed summaries 't').
Prior variants:
  --prior A : box prior x Planck 5x5 Gaussian on (Om,Ob,h,ns,s8), centred on the fiducial (as trained run)
  --prior B : as A but the Planck 6x6 Gaussian incl. Planck's Mnu information, centred on the true Mnu
  --prior none : box prior only (no Planck information)
  --prior B4 : Planck 6x6 Gaussian marginalised to (Om,Ob,h,ns) (rows/columns of cov6), centred on the truth; s8 and Mnu
               only the box prior (amplitude information not taken from the CMB)
Usage: python resample_nle.py <tag> --prior A [--nwalk 32 --nstep 3000 --ntest 100]
"""
import argparse
import json
import os
import time

import emcee
import numpy as np
import torch

from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES, nwlh_prior
from sbi.inference import likelihood_estimator_based_potential

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--prior", default="A", choices=["A", "B", "none", "B4", "P5"])
ap.add_argument("--fix-mnu", action="store_true", help="LCDM mode: fix Mnu to the fiducial value 0 in the inference (free: Om, Ob, h, ns, s8); per-parameter mean/std/rank saved in rows")
ap.add_argument("--nwalk", type=int, default=32); ap.add_argument("--nstep", type=int, default=3000)
ap.add_argument("--ntest", type=int, default=100)
ap.add_argument("--moves", default="stretch", choices=["stretch", "de", "gauss", "mix"],
                help="emcee moves; 'de' = DEMove 0.8 + DESnookerMove 0.2; 'gauss' = GaussianMove (plain Metropolis) with "
                     "covariance from a DE pilot run x scale (tuned to 20-30%% acceptance); 'mix' = DEMove 0.4 + "
                     "DESnookerMove 0.1 + StretchMove 0.5")
ap.add_argument("--min-n-over-tau", type=float, default=0.0,
                help="extend a chain (stretch/de/mix) until N/tau reaches this, up to --max-nstep (0 = fixed length)")
ap.add_argument("--max-nstep", type=int, default=48000)
ap.add_argument("--n-ens", type=int, default=0, help="use only the first k ensemble members (0 = all)")
ap.add_argument("--shift-prior", action="store_true",
                help="realistic prior centre: for each test, shift the Planck Gaussian prior mean away from the truth by a "
                     "random draw from the same Planck covariance (seed 9000 + test index), as a real Planck measurement "
                     "would be; the truth used for coverage is unchanged")
ap.add_argument("--save-flat", action="store_true",
                help="also save each test's thinned, post-burn-in flat chain of all free parameters to "
                     "flat_<prior><suffix>_<set>.npz (keys s0, s1, ...; columns = free parameters)")
ap.add_argument("--save-chain", type=int, default=0,
                help="if > 0, also save the post-burn-in Mnu chain of every walker, thinned by this factor, to "
                     "chains_<prior><suffix>_<set>.npz (array [test, step, walker], float32)")
ap.add_argument("--device", default=None)
ap.add_argument("--sets", nargs="+", default=None)
ap.add_argument("--suffix", default="")
ap.add_argument("--out-dir", default=None, help="write outputs here instead of runs/nle/<tag> (created if missing)")
ap.add_argument("--planck", default="data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz")
args = ap.parse_args()
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", args.tag)
out = args.out_dir or run
os.makedirs(out, exist_ok=True)
dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)
rargs = E["args"]
ests = [e.to(dev).eval() for e in E["estimators"]]
if args.n_ens:
    ests = ests[: args.n_ens]
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
if rargs.get("mnu_min") is not None:
    lo[5] = rargs["mnu_min"]
prior = nwlh_prior(device=dev, mnu_min=rargs.get("mnu_min"))
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
free = [k for k in range(7) if not (rargs.get("fix_w") and PARAM_NAMES[k] == "w")]
if args.fix_mnu:
    free = [k for k in free if k != 5]
pl = np.load(os.path.join(root, args.planck))
TRUE = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}


def summaries(cosmo):
    """Compressed summaries t of the ZA test realizations (add_local..add_local+ntest, z axis), using the saved
    MLP compressor and the same data transform as the trained run."""
    from neutrino_sbi.compression import MLPCompressor
    from neutrino_sbi.datasets import load_official
    stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
    X = load_official(cosmo, range(rargs["add_local"], rargs["add_local"] + args.ntest), (2,), stats)
    if rargs.get("transform") == "asinh":
        X = np.arcsinh(X / np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0))
    C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
    net = MLPCompressor(X.shape[1], 7); net.load_state_dict(C["net"]); net.eval()
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


def make_logpost(x_obs, mnu_true, j=0):
    pots = [likelihood_estimator_based_potential(e, prior, torch.as_tensor(x_obs, dtype=torch.float32, device=dev)[None],
                                                 enable_transform=False)[0] for e in ests]
    if args.prior == "none":
        idx, prec, mu = [], np.zeros((0, 0)), np.zeros(0)
    elif args.prior == "A":
        idx, prec, mu = list(range(5)), np.linalg.inv(pl["cov"]), FID[:5]
    elif args.prior == "P5":         # Planck 6x6 conditioned on Mnu = 0 (precision sub-block), centred on the truth
        idx, prec, mu = list(range(5)), np.linalg.inv(pl["cov6"])[:5, :5], FID[:5].copy()
    elif args.prior == "B4":
        idx, prec, mu = list(range(4)), np.linalg.inv(pl["cov6"][:4, :4]), FID[:4].copy()
    else:
        idx, prec = list(range(6)), np.linalg.inv(pl["cov6"]); mu = FID[:6].copy(); mu[5] = mnu_true
    if args.shift_prior and idx:
        mu = mu + np.random.default_rng(9000 + j).multivariate_normal(np.zeros(len(idx)), np.linalg.inv(prec))
    def logpost(p):
        full = np.tile(FID, (len(p), 1)); full[:, free] = p
        inside = np.all((full >= lo) & (full <= hi), axis=1)
        lp = np.full(len(p), -np.inf)
        if inside.any():
            th = torch.as_tensor(full[inside], dtype=torch.float32, device=dev)
            with torch.no_grad():
                ll = torch.stack([pot(th) for pot in pots])
            lp[inside] = (torch.logsumexp(ll, 0) - np.log(len(pots))).cpu().numpy()
            if idx:
                dl = full[inside][:, idx] - mu
                lp[inside] += -0.5 * np.einsum("ni,ij,nj->n", dl, prec, dl)
        return lp
    logpost.prior_mu = np.asarray(mu).tolist()
    return logpost


res = {"tag": args.tag, "prior": args.prior, "nwalk": args.nwalk, "nstep": args.nstep}
for cosmo, mtrue in TRUE.items():
    if args.sets and cosmo not in args.sets:
        continue
    f = os.path.join(run, f"samples_{cosmo}.npz")
    T = np.load(f)["t"][: args.ntest] if os.path.exists(f) else summaries(cosmo)
    t0 = time.time(); rows, all_s, chains = [], [], []
    for j, x in enumerate(T):
        r = np.random.default_rng(5000 + j)
        p0 = np.array([FID[free]]) + 1e-3 * (hi[free] - lo[free]) * r.standard_normal((args.nwalk, len(free)))
        if 5 in free:
            p0[:, free.index(5)] = np.abs(p0[:, free.index(5)]) + 0.05
        lpf = make_logpost(x, mtrue, j)
        if args.moves == "gauss":
            pil = emcee.EnsembleSampler(64, len(free), lpf, vectorize=True,
                                        moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
            pil.run_mcmc(np.vstack([p0, p0 + 1e-6 * r.standard_normal(p0.shape)])[:64], 2000, progress=False)
            pc = pil.get_chain(discard=700, flat=True); C0 = np.cov(pc, rowvar=False)
            start = pc[r.choice(len(pc), args.nwalk, replace=False)]
            scale = 2.38 ** 2 / len(free)
            for _ in range(6):                                   # tune to 20-30% acceptance on short trials
                tr = emcee.EnsembleSampler(args.nwalk, len(free), lpf, vectorize=True, moves=emcee.moves.GaussianMove(C0 * scale))
                tr.run_mcmc(start, 500, progress=False); acc = np.mean(tr.acceptance_fraction)
                if 0.2 <= acc <= 0.3:
                    break
                scale *= np.exp(2.0 * (acc - 0.25))
            print(f"  gauss: scale={scale:.3f} (x C_post), trial acceptance {acc:.3f}", flush=True)
            s = emcee.EnsembleSampler(args.nwalk, len(free), lpf, vectorize=True, moves=emcee.moves.GaussianMove(C0 * scale))
            s.run_mcmc(start, args.nstep, progress=False)
        else:
            mv = {"de": [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)],
                  "mix": [(emcee.moves.DEMove(), 0.4), (emcee.moves.DESnookerMove(), 0.1), (emcee.moves.StretchMove(), 0.5)]
                  }.get(args.moves)
            s = emcee.EnsembleSampler(args.nwalk, len(free), lpf, vectorize=True, moves=mv)
            s.run_mcmc(p0, args.nstep, progress=False)
        n = args.nstep
        tau = s.get_autocorr_time(tol=0, discard=n // 3)
        while args.min_n_over_tau and (n - n // 3) / np.max(tau) < args.min_n_over_tau and n < args.max_nstep:
            add = min(args.max_nstep - n, max(args.nstep // 2, int(1.6 * args.min_n_over_tau * np.max(tau)) - n))
            s.run_mcmc(None, add, progress=False); n += add
            tau = s.get_autocorr_time(tol=0, discard=n // 3)
        ch = s.get_chain(discard=n // 3, flat=True, thin=max(1, int(np.max(tau) // 2)))
        if args.save_chain:
            chains.append(s.get_chain(discard=n // 3, thin=args.save_chain)[:, :, free.index(5)].astype(np.float32))
        wlp = s.get_log_prob(discard=n // 3).mean(0)        # per-walker mean log posterior: stuck walkers stand out
        lp_gap = float(np.median(wlp) - np.min(wlp))
        th_true = FID.copy(); th_true[5] = mtrue
        gen = {"mean_all": ch.mean(0).tolist(), "std_all": ch.std(0).tolist(),
               "rank_all": (ch < th_true[free]).mean(0).tolist(), "free": free}
        m = ch[:, free.index(5)] if 5 in free else np.zeros(1)
        q = float((m < mtrue).mean())
        rows.append({"mean": float(m.mean()), "std": float(m.std()), "ul95": float(np.quantile(m, 0.95)), "rank": q,
                     "q": np.quantile(m, [0.025, 0.16, 0.5, 0.84, 0.975]).tolist(),
                     "nstep": n, "lp_gap": lp_gap,
                     "tau_max": float(np.max(tau)), "n_over_tau": float((n - n // 3) / np.max(tau)),
                     "acc": float(np.mean(s.acceptance_fraction)), "prior_mu": lpf.prior_mu} | gen)
        all_s.append(ch)
    dt = time.time() - t0
    d = {"n": len(rows), "sec_per_sim": round(dt / len(rows), 2),
         "mean_of_mnu_mean": float(np.mean([r["mean"] for r in rows])), "median_sigma": float(np.median([r["std"] for r in rows])),
         "median_ul95": float(np.median([r["ul95"] for r in rows])),
         "median_n_over_tau": float(np.median([r["n_over_tau"] for r in rows])),
         "min_n_over_tau": float(np.min([r["n_over_tau"] for r in rows])),
         "max_lp_gap": float(np.max([r.get("lp_gap", 0) for r in rows])),
         "n_extended": int(sum(r.get("nstep", args.nstep) > args.nstep for r in rows))}
    if mtrue > 0:
        qs = np.array([r["rank"] for r in rows])
        d.update(cov68=float(np.mean((qs >= 0.16) & (qs <= 0.84))), cov95=float(np.mean((qs >= 0.025) & (qs <= 0.975))))
    res[cosmo] = d
    print(cosmo, json.dumps(d), flush=True)
    np.savez(os.path.join(out, f"resampled_{args.prior}{args.suffix}_{cosmo}.npz"), rows=json.dumps(rows))
    if args.save_flat:
        np.savez(os.path.join(out, f"flat_{args.prior}{args.suffix}_{cosmo}.npz"), free=np.array(free),
                 **{f"s{k}": c.astype(np.float32) for k, c in enumerate(all_s)})
    if args.save_chain:
        np.savez(os.path.join(out, f"chains_{args.prior}{args.suffix}_{cosmo}.npz"), mnu=np.array(chains),
                 thin=args.save_chain, nwalk=args.nwalk)
json.dump(res, open(os.path.join(out, f"resample_{args.prior}{args.suffix}.json"), "w"), indent=1)
