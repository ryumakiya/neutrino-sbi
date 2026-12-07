"""Item (c): Gaussian-likelihood MCMC on the same 7D compressed summaries t as the NLE (comparison baseline).

  ln L(theta) = -1/2 (t - mu(theta))^T C^-1 (t - mu(theta))      (C constant)
  - t: the trained run's MLP compressor applied to the same data (same transform), exactly as in resample_nle.py
  - mu(theta): emulator of the mean of t, fitted to the run's NLE training set (nwLH NLE-train sims + second half of
    the near-fiducial local sets, realizations add_local/2..add_local-1, 3 axes), never the test realizations:
      --emu quad : per-component quadratic polynomial in theta (least squares, QuadraticEmulator)
      --emu mlp  : small MLP (7 -> 64 -> 64 -> 7, MSE, early stopping on a 1/8 validation split)
  - C: covariance of t over the Quijote fiducial sims (z axis, --ncov), Hartlap-corrected precision
  - prior and sampler identical to resample_nle.py (box prior x Planck prior A/B/none; emcee stretch, same p0 seeds)
--diag only reports the emulator accuracy: (mean t of test realizations - mu(theta_true)) / sigma(t) for the ZA sets.
Usage: python gauss_like_resample.py <tag> --emu mlp --prior B [--nwalk 32 --nstep 6000 --ntest 100] [--diag]
Output: runs/nle/<tag>/gauss_<emu>_<prior><suffix>.json (+ per-set rows npz)
"""
import argparse
import json
import os
import time

import emcee
import numpy as np
import torch
from torch import nn

from neutrino_sbi.compression import MLPCompressor, QuadraticEmulator, hartlap_precision
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--emu", default="mlp", choices=["quad", "mlp"])
ap.add_argument("--prior", default="B", choices=["A", "B", "none", "B4", "P5"])
ap.add_argument("--fix-mnu", action="store_true", help="LCDM mode: fix Mnu to the fiducial value 0 in the inference (free: Om, Ob, h, ns, s8); per-parameter mean/std/rank saved in rows")
ap.add_argument("--shift-prior", action="store_true", help="as in resample_nle.py: shift the Planck prior mean by a draw from the same covariance (seed 9000 + test index)")
ap.add_argument("--nwalk", type=int, default=32); ap.add_argument("--nstep", type=int, default=6000)
ap.add_argument("--ntest", type=int, default=100); ap.add_argument("--ncov", type=int, default=15000)
ap.add_argument("--sets", nargs="+", default=None); ap.add_argument("--suffix", default="")
ap.add_argument("--diag", action="store_true")
ap.add_argument("--moves", default="stretch", choices=["stretch", "mix"],
                help="mix = DEMove 0.4 + DESnookerMove 0.1 + StretchMove 0.5 (as in sbc_tarp_nle.py / resample_nle.py)")
ap.add_argument("--save-flat", action="store_true",
                help="also save each test's thinned, post-burn-in flat chain of all free parameters to "
                     "gauss_<emu><cov>_<prior><suffix>_<set>_flat.npz (keys s0, s1, ...; columns = free parameters)")
ap.add_argument("--out-dir", default=None, help="write outputs here instead of runs/nle/<tag> (created if missing)")
ap.add_argument("--dlogc", default="dlogC", choices=["dlogC", "dlogC_half1", "dlogC_half2"],
                help="--cov full: derivatives of log C from all realizations or from one half (stability check)")
ap.add_argument("--shape", default="gauss", choices=["gauss", "kde"],
                help="kde (with --cov interp): replace the normal shape by the simulations' empirical shape. The residual "
                     "is whitened with the Cholesky factor of C_interp(Mnu); each whitened component gets the 1D kernel "
                     "density of the whitened residuals of the ZA set (realizations 400-499 x 3 axes, Scott bandwidth, "
                     "rescaled to unit variance); log densities linearly interpolated in Mnu between the sets. Captures "
                     "the marginal skewness / kurtosis in the whitened basis, not co-skewness between components")
ap.add_argument("--clip-steps", type=float, default=0.0,
                help="--cov full: clamp |theta_k - theta_fid,k| to this many derivative steps (0 = no clamp)")
ap.add_argument("--cov", default="fid", choices=["fid", "za", "interp", "full"],
                help="fid: constant C from the fiducial (2LPT) sims; za: constant C from fiducial_ZA realizations "
                     "400-499 x 3 axes (ZA ICs, unused in training and testing); interp: C(Mnu) linearly interpolated "
                     "between the four ZA sets (realizations 400-499 x 3 axes each; Mnu clamped to [0, 0.4]), with the "
                     "-1/2 ln|C| term; dependence on the other parameters ignored; full: matrix-log-linear model "
                     "log C = log C_ZA(Mnu) [log-interpolated] + sum_k (theta_k - fid_k) dlogC/dtheta_k for the five "
                     "LCDM parameters from the 2LPT +/- sets (scripts/cov_theta.py -> cov_theta.npz), with ln|C|")
ap.add_argument("--min-n-over-tau", type=float, default=0.0)
ap.add_argument("--max-nstep", type=int, default=48000)
ap.add_argument("--planck", default="data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz")
args = ap.parse_args()
torch.set_num_threads(1)
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", args.tag)
rargs = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)["args"]
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
if rargs.get("mnu_min") is not None:
    lo[5] = rargs["mnu_min"]
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
free = [k for k in range(7) if not (rargs.get("fix_w") and PARAM_NAMES[k] == "w")]
if args.fix_mnu:
    free = [k for k in free if k != 5]
pl = np.load(os.path.join(root, args.planck))
out = args.out_dir or run
os.makedirs(out, exist_ok=True)
TRUE = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}

C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
_scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)


def compress(cosmo, idx, axes=(2,)):
    X = load_official(cosmo, idx, axes, stats)
    if rargs.get("transform") == "asinh":
        X = np.arcsinh(X / _scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


cache = os.path.join(run, "gauss_cache.npz")
if os.path.exists(cache):
    Z = np.load(cache); th_tr, t_tr, t_cov = Z["th_tr"], Z["t_tr"], Z["t_cov"]
else:
    S = np.load(os.path.join(run, "summaries_nwlh.npz"))
    th_tr, t_tr = [S["theta"][S["ntr"]]], [S["t"][S["ntr"]]]
    half, n = rargs["add_local"] // 2, rargs["add_local"]
    for c, m in TRUE.items():
        tl = compress(c, range(half, n), (0, 1, 2)); th = FID.copy(); th[5] = m
        th_tr.append(np.tile(th, (len(tl), 1))); t_tr.append(tl)
    th_tr, t_tr = np.concatenate(th_tr), np.concatenate(t_tr)
    t_cov = compress("fiducial", range(args.ncov))
    np.savez(cache, th_tr=th_tr, t_tr=t_tr, t_cov=t_cov)
prec = hartlap_precision(t_cov)
if args.cov != "fid":
    MK = np.array(list(TRUE.values()))
    Cz, ZW = [], []
    for c in TRUE:
        tz = compress(c, range(400, 500), (0, 1, 2)); n_, p_ = tz.shape
        ZW.append(np.linalg.solve(np.linalg.cholesky(np.cov(tz, rowvar=False)), (tz - tz.mean(0)).T).T)
        Cz.append(np.cov(tz, rowvar=False) * (n_ - 1) / (n_ - p_ - 2))      # Hartlap: inv of this = debiased precision
    Cz = np.array(Cz)
    ZW = np.array(ZW)                                         # (4 sets, n, 7) whitened residuals of the sims
    HB = ZW.shape[1] ** (-1 / 5)                              # Scott bandwidth (unit-variance data, 1D)
    AS = 1 / np.sqrt(1 + HB ** 2)                             # kernel-density variance 1 + h^2 -> rescale to 1
    if args.cov == "za":
        prec = np.linalg.inv(Cz[0])
    Cf_ = np.linalg.inv(hartlap_precision(t_cov))
    print("ZA covariances (realizations 400-499 x 3 axes): diagonal / fiducial-2LPT diagonal per set:",
          (np.diagonal(Cz, axis1=1, axis2=2) / np.diag(Cf_)).round(2).tolist(), flush=True)


if args.cov == "full":
    CT = np.load(os.path.join(run, "cov_theta.npz"))
    DLC, LCZ, FID5 = CT[args.dlogc], CT["logCz"], CT["fid"]
    STEP5 = np.array([0.02, 0.004, 0.04, 0.04, 0.03])


def cov_terms_full(th):
    """precision (n,7,7) and ln|C| (n,) at full theta (n,7) for --cov full"""
    m = np.clip(th[:, 5], MK[0], MK[-1])
    k = np.clip(np.searchsorted(MK, m, side="right") - 1, 0, len(MK) - 2)
    w = (m - MK[k]) / (MK[k + 1] - MK[k])
    L = (1 - w)[:, None, None] * LCZ[k] + w[:, None, None] * LCZ[k + 1]
    off = th[:, :5] - FID5
    if args.clip_steps:
        off = np.clip(off, -args.clip_steps * STEP5, args.clip_steps * STEP5)
    L = L + np.einsum("nk,kij->nij", off, DLC)
    L = 0.5 * (L + np.transpose(L, (0, 2, 1)))
    ev, V = np.linalg.eigh(L)
    P = np.einsum("nik,nk,njk->nij", V, np.exp(-ev), V)
    return P, ev.sum(1)


def kde_loglike(r, mnu):
    """log p(t|theta) with the simulations' marginal shape in the whitened basis of C_interp(Mnu) (--shape kde)"""
    m = np.clip(mnu, MK[0], MK[-1])
    k = np.clip(np.searchsorted(MK, m, side="right") - 1, 0, len(MK) - 2)
    w = (m - MK[k]) / (MK[k + 1] - MK[k])
    Cm = (1 - w)[:, None, None] * Cz[k] + w[:, None, None] * Cz[k + 1]
    L = np.linalg.cholesky(Cm)
    z = np.linalg.solve(L, r[..., None])[..., 0]                          # (n, 7)
    def logf(kk):                                                         # (n, 7) per-component log density, set kk
        d = (z[:, None, :] - AS * ZW[kk]) / (HB * AS)                     # (n, nsim, 7)
        return np.logaddexp.reduce(-0.5 * d ** 2, axis=1) - np.log(ZW.shape[1] * HB * AS * np.sqrt(2 * np.pi))
    f = (1 - w)[:, None] * logf(k) + w[:, None] * logf(k + 1)
    return f.sum(1) - np.log(np.abs(np.diagonal(L, axis1=1, axis2=2))).sum(1)


def cov_terms(mnu):
    """precision (n,7,7) and ln|C| (n,) at each Mnu for --cov interp"""
    m = np.clip(mnu, MK[0], MK[-1])
    k = np.clip(np.searchsorted(MK, m, side="right") - 1, 0, len(MK) - 2)
    w = (m - MK[k]) / (MK[k + 1] - MK[k])
    Cm = (1 - w)[:, None, None] * Cz[k] + w[:, None, None] * Cz[k + 1]
    return np.linalg.inv(Cm), np.linalg.slogdet(Cm)[1]
print(f"mean-emulator training set {len(t_tr)}, covariance from {len(t_cov)} fiducial sims", flush=True)

if args.emu == "quad":
    Q = QuadraticEmulator(th_tr, t_tr, lo, hi)
    mu = Q.mean
else:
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
    print(f"MLP emulator: {ep+1} epochs, validation MSE {best:.4f} (per-component variance units)", flush=True)
    def mu(th):
        with torch.no_grad():
            return em(u(th)).numpy() * ts + tm

sd = np.sqrt(np.diag(np.linalg.inv(prec)))
diag = {}
for c, m in TRUE.items():
    tt = compress(c, range(rargs["add_local"], rargs["add_local"] + args.ntest))
    th = FID.copy(); th[5] = m
    diag[c] = ((tt.mean(0) - mu(th)[0]) / sd).round(3).tolist()
    print(f"{c}: (mean t_test - mu(theta)) / sigma(t) = {diag[c]}  (noise of the mean ~ {1/np.sqrt(len(tt)):.2f})", flush=True)
if args.diag:
    raise SystemExit


def make_logpost(x_obs, mnu_true, j=0):
    if args.prior == "none":
        idx, pp, pm = [], None, None
    elif args.prior == "A":
        idx, pp, pm = list(range(5)), np.linalg.inv(pl["cov"]), FID[:5]
    elif args.prior == "P5":          # Planck 6x6 conditioned on Mnu = 0 (precision sub-block), centred on the truth
        idx, pp, pm = list(range(5)), np.linalg.inv(pl["cov6"])[:5, :5], FID[:5].copy()
    elif args.prior == "B4":          # Planck on (Om, Ob, h, ns) only; s8, Mnu box only
        idx, pp, pm = list(range(4)), np.linalg.inv(pl["cov6"][:4, :4]), FID[:4].copy()
    else:
        idx, pp = list(range(6)), np.linalg.inv(pl["cov6"]); pm = FID[:6].copy(); pm[5] = mnu_true
    if args.shift_prior and idx:      # identical expression and seed to resample_nle.py
        pm = pm + np.random.default_rng(9000 + j).multivariate_normal(np.zeros(len(idx)), np.linalg.inv(pp))
    def logpost(p):
        full = np.tile(FID, (len(p), 1)); full[:, free] = p
        inside = np.all((full >= lo) & (full <= hi), axis=1)
        lp = np.full(len(p), -np.inf)
        if inside.any():
            r = x_obs - mu(full[inside])
            if args.cov in ("interp", "full"):
                if args.shape == "kde":
                    lp[inside] = kde_loglike(r, full[inside][:, 5])
                else:
                    P_, ld_ = cov_terms(full[inside][:, 5]) if args.cov == "interp" else cov_terms_full(full[inside])
                    lp[inside] = -0.5 * np.einsum("ni,nij,nj->n", r, P_, r) - 0.5 * ld_
            else:
                lp[inside] = -0.5 * np.einsum("ni,ij,nj->n", r, prec, r)
            if idx:
                dl = full[inside][:, idx] - pm
                lp[inside] += -0.5 * np.einsum("ni,ij,nj->n", dl, pp, dl)
        return lp
    logpost.prior_mu = None if pm is None else np.asarray(pm).tolist()
    return logpost


cs = "" if args.cov == "fid" else f"_cov{args.cov}"
if args.shape == "kde":
    cs += "_kde"
if args.cov == "full":
    cs += ("" if args.dlogc == "dlogC" else "_" + args.dlogc.split("_")[1]) + (f"_clip{args.clip_steps:g}" if args.clip_steps else "")
res = {"tag": args.tag, "emu": args.emu, "cov": args.cov, "prior": args.prior, "nwalk": args.nwalk, "nstep": args.nstep,
       "emulator_bias_over_sigma": diag}
for cosmo, mtrue in TRUE.items():
    if args.sets and cosmo not in args.sets:
        continue
    f = os.path.join(run, f"samples_{cosmo}.npz")
    T = np.load(f)["t"][: args.ntest] if os.path.exists(f) else compress(cosmo, range(rargs["add_local"], rargs["add_local"] + args.ntest))
    t0 = time.time(); rows, all_s = [], []
    for j, x in enumerate(T):
        r = np.random.default_rng(5000 + j)
        p0 = np.array([FID[free]]) + 1e-3 * (hi[free] - lo[free]) * r.standard_normal((args.nwalk, len(free)))
        if 5 in free:
            p0[:, free.index(5)] = np.abs(p0[:, free.index(5)]) + 0.05
        mv = [(emcee.moves.DEMove(), 0.4), (emcee.moves.DESnookerMove(), 0.1), (emcee.moves.StretchMove(), 0.5)] \
            if args.moves == "mix" else None
        lpf = make_logpost(x, mtrue, j)
        s = emcee.EnsembleSampler(args.nwalk, len(free), lpf, vectorize=True, moves=mv)
        s.run_mcmc(p0, args.nstep, progress=False)
        n = args.nstep
        tau = s.get_autocorr_time(tol=0, discard=n // 3)
        while args.min_n_over_tau and (n - n // 3) / np.max(tau) < args.min_n_over_tau and n < args.max_nstep:
            add = min(args.max_nstep - n, max(args.nstep // 2, int(1.6 * args.min_n_over_tau * np.max(tau)) - n))
            s.run_mcmc(None, add, progress=False); n += add
            tau = s.get_autocorr_time(tol=0, discard=n // 3)
        ch = s.get_chain(discard=n // 3, flat=True, thin=max(1, int(np.max(tau) // 2)))
        all_s.append(ch)
        th_true = FID.copy(); th_true[5] = mtrue
        gen = {"mean_all": ch.mean(0).tolist(), "std_all": ch.std(0).tolist(),
               "rank_all": (ch < th_true[free]).mean(0).tolist(), "free": free}
        m = ch[:, free.index(5)] if 5 in free else np.zeros(1)
        rows.append({"mean": float(m.mean()), "std": float(m.std()), "ul95": float(np.quantile(m, 0.95)),
                     "rank": float((m < mtrue).mean()), "q": np.quantile(m, [0.025, 0.16, 0.5, 0.84, 0.975]).tolist(),
                     "nstep": n, "tau_max": float(np.max(tau)), "n_over_tau": float((n - n // 3) / np.max(tau)),
                     "acc": float(np.mean(s.acceptance_fraction)), "prior_mu": lpf.prior_mu} | gen)
    d = {"n": len(rows), "sec_per_sim": round((time.time() - t0) / len(rows), 2),
         "mean_of_mnu_mean": float(np.mean([q["mean"] for q in rows])), "median_sigma": float(np.median([q["std"] for q in rows])),
         "median_ul95": float(np.median([q["ul95"] for q in rows])),
         "median_n_over_tau": float(np.median([q["n_over_tau"] for q in rows])),
         "min_n_over_tau": float(np.min([q["n_over_tau"] for q in rows]))}
    if mtrue > 0:
        qs = np.array([q["rank"] for q in rows])
        d.update(cov68=float(np.mean((qs >= 0.16) & (qs <= 0.84))), cov95=float(np.mean((qs >= 0.025) & (qs <= 0.975))))
    res[cosmo] = d
    print(cosmo, json.dumps(d), flush=True)
    np.savez(os.path.join(out, f"gauss_{args.emu}{cs}_{args.prior}{args.suffix}_{cosmo}.npz"), rows=json.dumps(rows))
    if args.save_flat:
        np.savez(os.path.join(out, f"gauss_{args.emu}{cs}_{args.prior}{args.suffix}_{cosmo}_flat.npz"), free=np.array(free),
                 **{f"s{k}": c.astype(np.float32) for k, c in enumerate(all_s)})
json.dump(res, open(os.path.join(out, f"gauss_{args.emu}{cs}_{args.prior}{args.suffix}.json"), "w"), indent=1)
