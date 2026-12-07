"""Calibration of the GAUSSIAN likelihood (same compressed summaries as the NLE) on the held-out nwLH test simulations,
without Planck -- the Gaussian-likelihood counterpart of sbc_tarp_nle.py (identical tests, seeds, moves, extension,
box prior over all 7 parameters). Likelihood: mean = MLP emulator (gauss_like_resample.py recipe, seed 0, fitted to
gauss_cache.npz = the NLE training set); covariance = --cov fid (fiducial 2LPT, constant) or interp (ZA sets
400-499 x 3 axes, linear in Mnu, clamped to [0, 0.4] eV, with ln|C|). No new training of compressor or NLE.
Output: runs/nle/<tag>/sbc_tarp_gauss_<cov><suffix>.json / _rows.npz

Original description of sbc_tarp_nle.py:

For each of the 200 held-out nwLH simulations (te in summaries_nwlh.npz; disjoint from compressor and NLE training),
sample the posterior with emcee (mixed DE + stretch moves) over all 7 parameters (w free, as in the nwLH data) under the nwLH box prior
(the distribution the test parameters were drawn from: Mnu in [0.01, 1]). Then:
  - SBC: per-parameter rank of the truth among posterior draws (rank histogram + KS test against uniform)
  - TARP (Lemos+2023): expected coverage probability vs credibility, via sbi.diagnostics.tarp (random references,
    z-scored parameters); check_tarp gives the area-to-curve (ATC) and KS p-value
  - HPD coverage: joint 7D HPD region (fraction of draws with higher posterior density than the truth, using the
    exact log-posterior), and the 1D Mnu HPD interval (Gaussian KDE of the Mnu draws)
Chains shorter than --min-n-over-tau autocorrelation times are extended (up to --max-nstep), so every test sim
reaches N/tau >= 50 unless it hits the cap (reported).
Usage: python sbc_tarp_nle.py <tag> [--nwalk 32 --nstep 8000 --ntest 200 --ndraw 1000 --device cuda]
Output: runs/nle/<tag>/sbc_tarp{suffix}.json and sbc_tarp{suffix}_rows.npz
"""
import argparse
import json
import os
import time

import emcee
import numpy as np
import torch
from scipy.stats import gaussian_kde, kstest

from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES, nwlh_prior
from sbi.diagnostics.tarp import _run_tarp, check_tarp, get_tarp_references
from sbi.inference import likelihood_estimator_based_potential

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--nwalk", type=int, default=32); ap.add_argument("--nstep", type=int, default=6000)
ap.add_argument("--ntest", type=int, default=200); ap.add_argument("--ndraw", type=int, default=1000)
ap.add_argument("--device", default=None); ap.add_argument("--suffix", default="")
ap.add_argument("--cov", default="interp", choices=["fid", "interp"])
ap.add_argument("--moves", default="mix", choices=["mix", "stretch", "de"],
                help="mix = DEMove 0.4 + DESnookerMove 0.1 + StretchMove 0.5 (default: plain stretch leaves walkers stuck "
                     "when started uniformly in the 7D box)")
ap.add_argument("--min-n-over-tau", type=float, default=50.0, help="extend a chain until N/tau reaches this ...")
ap.add_argument("--max-nstep", type=int, default=48000, help="... or this many steps")
args = ap.parse_args()
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", args.tag)
dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False)
torch.set_num_threads(1)
from torch import nn
from neutrino_sbi.compression import MLPCompressor, hartlap_precision
from neutrino_sbi.datasets import load_official
rargs = E["args"]
ulo, uhi = np.array(NWLH_LOW), np.array(NWLH_HIGH); ulo[5] = rargs.get("mnu_min") if rargs.get("mnu_min") is not None else ulo[5]
Z = np.load(os.path.join(run, "gauss_cache.npz")); th_tr, t_tr, t_cov = Z["th_tr"], Z["t_tr"], Z["t_cov"]
torch.manual_seed(0)
u = lambda th: torch.as_tensor((np.atleast_2d(th) - ulo) / (uhi - ulo) * 2 - 1, dtype=torch.float32)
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
print(f"MLP emulator: {ep+1} epochs, validation MSE {best:.4f}", flush=True)
def mu(th):
    with torch.no_grad():
        return em(u(th)).numpy() * ts + tm
prec_fid = hartlap_precision(t_cov)
if args.cov == "interp":
    stats_ = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[rargs["stats"]]
    Cc = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
    cnet = MLPCompressor(Cc["feat_mu"].shape[0], 7); cnet.load_state_dict(Cc["net"]); cnet.eval()
    _scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats_)), 0)
    MK = np.array([0.0, 0.1, 0.2, 0.4]); Cz = []
    for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"):
        X = np.arcsinh(load_official(c, range(400, 500), (0, 1, 2), stats_) / _scale)
        with torch.no_grad():
            tz = cnet(torch.as_tensor((X - Cc["feat_mu"]) / Cc["feat_sd"], dtype=torch.float32)).numpy()
        n_, p_ = tz.shape; Cz.append(np.cov(tz, rowvar=False) * (n_ - 1) / (n_ - p_ - 2))
    Cz = np.array(Cz)
def gauss_ll(x, th):
    r = x - mu(th)
    if args.cov == "fid":
        return -0.5 * np.einsum("ni,ij,nj->n", r, prec_fid, r)
    m = np.clip(th[:, 5], MK[0], MK[-1]); k = np.clip(np.searchsorted(MK, m, side="right") - 1, 0, 2)
    w = (m - MK[k]) / (MK[k + 1] - MK[k]); Cm = (1 - w)[:, None, None] * Cz[k] + w[:, None, None] * Cz[k + 1]
    return -0.5 * np.einsum("ni,nij,nj->n", r, np.linalg.inv(Cm), r) - 0.5 * np.linalg.slogdet(Cm)[1]
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)        # nwLH box (Mnu >= 0.01): the test parameters' distribution
prior = nwlh_prior(device=dev, mnu_min=E["args"].get("mnu_min"))  # as in training (only enters as a constant here)
S = np.load(os.path.join(run, "summaries_nwlh.npz"))
te = S["te"][: args.ntest]
T, TH = S["t"][te], S["theta"][te]
D = 7


def make_logpost(x_obs):
    def logpost(p):
        p = np.atleast_2d(p)
        inside = np.all((p >= lo) & (p <= hi), axis=1)
        lp = np.full(len(p), -np.inf)
        if inside.any():
            lp[inside] = gauss_ll(x_obs, p[inside])
        return lp
    return logpost


t0 = time.time()
rows, draws = [], []
for j in range(len(te)):
    r = np.random.default_rng(7000 + j)
    lpf = make_logpost(T[j])
    p0 = lo + (hi - lo) * r.uniform(size=(args.nwalk, D))
    mv = {"mix": [(emcee.moves.DEMove(), 0.4), (emcee.moves.DESnookerMove(), 0.1), (emcee.moves.StretchMove(), 0.5)],
          "de": [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]}.get(args.moves)
    s = emcee.EnsembleSampler(args.nwalk, D, lpf, vectorize=True, moves=mv)
    s.run_mcmc(p0, args.nstep, progress=False)
    n = args.nstep
    tau = s.get_autocorr_time(tol=0, discard=n // 3)
    while (n - n // 3) / np.max(tau) < args.min_n_over_tau and n < args.max_nstep:   # extend slow chains
        add = min(args.max_nstep - n, max(args.nstep // 2, int(1.6 * args.min_n_over_tau * np.max(tau)) - n))
        s.run_mcmc(None, add, progress=False); n += add
        tau = s.get_autocorr_time(tol=0, discard=n // 3)
    ch = s.get_chain(discard=n // 3, flat=True, thin=max(1, int(np.max(tau) // 2)))
    wlp = s.get_log_prob(discard=n // 3).mean(0); lp_gap = float(np.median(wlp) - np.min(wlp))
    dr = ch[r.choice(len(ch), args.ndraw, replace=len(ch) < args.ndraw)]
    truth = TH[j]
    lp_d, lp_t = lpf(dr), lpf(truth)[0]
    m = dr[:, 5]
    kde = gaussian_kde(m)
    rows.append({"rank": (dr < truth).mean(0).tolist(), "hpd_joint": float((lp_d > lp_t).mean()),
                 "hpd_mnu": float((kde(m) > kde(truth[5])[0]).mean()),
                 "mnu_mean": float(m.mean()), "mnu_std": float(m.std()), "n_draw_indep": len(ch),
                 "nstep": n, "lp_gap": lp_gap, "tau_max": float(np.max(tau)), "n_over_tau": float((n - n // 3) / np.max(tau)),
                 "acc": float(np.mean(s.acceptance_fraction))})
    draws.append(dr)
    if (j + 1) % 10 == 0:
        print(f"{j+1}/{len(te)}  {(time.time()-t0)/(j+1):.0f} s/sim  N/tau min {min(x['n_over_tau'] for x in rows):.1f}"
              f"  max lp gap {max(x['lp_gap'] for x in rows):.1f}  extended {sum(x['nstep'] > args.nstep for x in rows)}  max nstep {max(x['nstep'] for x in rows)}", flush=True)

draws = np.array(draws)                                   # (ntest, ndraw, 7)
R = np.array([x["rank"] for x in rows])
sbc = {n: {"ks_p": float(kstest(R[:, k], "uniform").pvalue),
           "hist10": np.histogram(R[:, k], bins=10, range=(0, 1))[0].tolist(),
           "cov68": float(np.mean((R[:, k] >= 0.16) & (R[:, k] <= 0.84))),
           "cov95": float(np.mean((R[:, k] >= 0.025) & (R[:, k] <= 0.975)))} for k, n in enumerate(PARAM_NAMES)}
th_t = torch.as_tensor(TH, dtype=torch.float32)
smp_t = torch.as_tensor(draws.transpose(1, 0, 2), dtype=torch.float32)   # (ndraw, ntest, 7)
torch.manual_seed(0)
refs = get_tarp_references(th_t)
ecp, alpha = _run_tarp(smp_t, th_t, refs, z_score_theta=True)
atc, ks_p = check_tarp(ecp, alpha)
lv = np.linspace(0, 1, 21)
hj, hm = np.array([x["hpd_joint"] for x in rows]), np.array([x["hpd_mnu"] for x in rows])
res = {"tag": args.tag, "ntest": len(te), "nwalk": args.nwalk, "nstep": args.nstep, "ndraw": args.ndraw,
       "moves": args.moves, "max_lp_gap": float(max(x["lp_gap"] for x in rows)),
       "n_extended": int(sum(x["nstep"] > args.nstep for x in rows)), "max_nstep_used": int(max(x["nstep"] for x in rows)),
       "sec_per_sim": round((time.time() - t0) / len(te), 1),
       "median_n_over_tau": float(np.median([x["n_over_tau"] for x in rows])),
       "min_n_over_tau": float(np.min([x["n_over_tau"] for x in rows])),
       "sbc": sbc,
       "tarp": {"atc": float(atc), "ks_p": float(ks_p), "alpha": alpha.numpy().tolist(), "ecp": ecp.numpy().tolist()},
       "hpd_joint": {"cov68": float(np.mean(hj < 0.68)), "cov95": float(np.mean(hj < 0.95)),
                     "curve": [float(np.mean(hj < a)) for a in lv]},
       "hpd_mnu": {"cov68": float(np.mean(hm < 0.68)), "cov95": float(np.mean(hm < 0.95)),
                   "curve": [float(np.mean(hm < a)) for a in lv]},
       "levels": lv.tolist()}
json.dump(res, open(os.path.join(run, f"sbc_tarp_gauss_{args.cov}{args.suffix}.json"), "w"), indent=1)
np.savez(os.path.join(run, f"sbc_tarp_gauss_{args.cov}{args.suffix}_rows.npz"), rows=json.dumps(rows), draws=draws, theta=TH, te=te)
print(json.dumps({k: v for k, v in res.items() if k not in ("tarp", "levels")} | {"tarp_atc": res["tarp"]["atc"],
                  "tarp_ks_p": res["tarp"]["ks_p"]}, indent=1), flush=True)
