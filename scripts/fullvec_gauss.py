"""Stages 3-5 (plan 12/11): Gaussian-likelihood inference on the FULL data vector P0+P2+B0 (2,056 numbers, no
compression), judged by frequentist coverage at fixed true parameters (the NLE is not the reference).

Mean emulator mu(theta): MLP 7 -> 256 -> 256 -> 2056 on per-element standardized raw data, trained on nwLH (z axis,
2,000 sims) + the 4 ZA sets realizations 0-399 x 3 axes (official files); 1/8 validation, early stopping. Cached in
runs/fullvec/emu.pt. Accuracy reported at the ZA points against the held-out mean of realizations 400-499 x 3 axes.
Covariance C(theta) = D(theta) R D(theta), R = correlation matrix of the 15,000 fiducial 2LPT sims (Hartlap factor on
R^-1), D = standard deviations:
  const  D = fiducial 2LPT standard deviations (constant covariance, the usual analysis)
  mnu    D^2 = var_fid * v(Mnu), v = per-element variance ratio ZA(Mnu) / ZA(0) (1,500 sims each), linear in Mnu
         between the 4 points (clamped to [0, 0.4])
  full   as mnu, times exp(sum_a (theta_a - theta_fid,a) dlogvar/dtheta_a) for the 5 LCDM parameters from the
         +/- sets vs the matched fiducial 0-499 (central difference)
  lh     D(theta) learned from the Latin hypercube: MLP 7 -> 2056 regressing log(residual^2) of the training sims about
         mu(theta) (+1.27 bias correction for log chi^2_1), fiducial R           [stage 5]
Correlation dependence on theta is not modelled (only the variances); this is stated as a limitation.
--no-logdet drops the -1/2 ln|C(theta)| term (stage 4).
Test data: the 4 ZA sets, realizations 400-499, z axis (100 tests per point; never used for training).
Priors: B (Planck 6x6 incl. Mnu, mean shifted from the truth by a draw from its covariance, seed 9000 + j) or none (box).
Sampler: emcee stretch (B) / DE+stretch mix (none), 32 walkers x 6000 steps, extended to N/tau >= 50.
Output: runs/fullvec/gauss_<cov>[_nologdet]_<prior>.json with per-test rows (per-parameter posterior mean, std,
rank of the truth) and coverage summaries.
Usage: python fullvec_gauss.py --cov const|mnu|full|lh --prior B|none [--no-logdet] [--ntest 100]
"""
import argparse
import json
import os
import time

import emcee
import numpy as np
import torch
from torch import nn

from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.fisher import STEPS
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW

ap = argparse.ArgumentParser()
ap.add_argument("--cov", required=True, choices=["const", "mnu", "full", "lh"])
ap.add_argument("--prior", required=True, choices=["B", "none"])
ap.add_argument("--no-logdet", action="store_true")
ap.add_argument("--ntest", type=int, default=100)
ap.add_argument("--nstep", type=int, default=6000)
ap.add_argument("--emu", default="local", choices=["local", "mlp"],
                help="local: mu(theta) = ZA mean at Mnu (linear interpolation between the 4 sets, realizations 0-399 x 3 axes) + "
                     "sum_a (theta_a - fid_a) dmu/dtheta_a for the 5 LCDM parameters (official +/- sets, central difference, "
                     "0-499 x 3 axes); valid near the fiducial point (Planck prior). mlp: the wide-range MLP emulator (too "
                     "inaccurate for 2,056 numbers: rms bias 3.6 sigma per element, see stage 3 notes)")
ap.add_argument("--half", type=int, default=0, choices=[0, 1, 2], help="precision check: build R and the variance ratios from half of the sims (1 = first, 2 = second)")
args = ap.parse_args()
torch.set_num_threads(2)
dev = "cuda" if torch.cuda.is_available() else "cpu"
root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "fullvec"); os.makedirs(od, exist_ok=True)
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
get = lambda k: np.concatenate([A[f"pk_{k}"], A[f"bk_{k}"]], axis=-1).astype(np.float64)
FIDV = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = 0.0
free = [0, 1, 2, 3, 4, 5]
Zs = {c: get(c) for c in ZA}
chk = load_official("fiducial_ZA", [400], (2,), ("pk", "bk"))[0]
assert np.allclose(chk, Zs["fiducial_ZA"][400, 2], rtol=1e-6), "cache ordering differs from load_official"
FID = get("cov"); n_f, d = FID.shape
HS = {0: slice(None), 1: slice(0, 250), 2: slice(250, 500)}[args.half]                    # realization halves for 500-sim sets
if args.half:
    FID = FID[:7500] if args.half == 1 else FID[7500:]; n_f = len(FID)
var_fid = FID.var(0)
R = np.corrcoef(FID, rowvar=False)
Rinv = np.linalg.inv(R) * (n_f - d - 2) / (n_f - 1)
ldR = np.linalg.slogdet(R)[1]

# ---------------- mean emulator (cached) ----------------
ef = os.path.join(od, "emu.pt")
u = lambda th: (np.atleast_2d(th) - lo) / (hi - lo) * 2 - 1
if os.path.exists(ef):
    E = torch.load(ef, weights_only=False)
else:
    th_nw, X_nw, _ = load_nwlh(("pk", "bk"))
    th_l = np.concatenate([np.tile(np.r_[FIDV[:5], m, -1.0], (1200, 1)) for m in ZA.values()])
    X_l = np.concatenate([Zs[c][:400].reshape(-1, d) for c in ZA])
    TH, XX = np.r_[th_nw, th_l], np.r_[X_nw, X_l]
    xm, xs = XX.mean(0), XX.std(0)
    U, Y = torch.as_tensor(u(TH), dtype=torch.float32), torch.as_tensor((XX - xm) / xs, dtype=torch.float32)
    torch.manual_seed(0); p = torch.randperm(len(U)); nv = len(U) // 8; va, tr = p[:nv], p[nv:]
    net = nn.Sequential(nn.Linear(7, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, d)).to(dev)
    U, Y = U.to(dev), Y.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-6); best, state, wait = np.inf, None, 0
    for ep in range(5000):
        net.train()
        for b in tr[torch.randperm(len(tr))].split(256):
            loss = ((net(U[b]) - Y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(U[va]) - Y[va]) ** 2).mean().item()
        if vl < best - 1e-6:
            best, wait, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait > 200:
                break
    net.load_state_dict(state)
    # LH-learned log-variance model (stage 5): regress log(residual^2) about the emulator on the same training data
    with torch.no_grad():
        res2 = ((net(U) - Y) ** 2).clamp_min(1e-12)
    lnet = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, d)).to(dev)
    L2 = torch.log(res2) + 1.2704                                       # E[log chi2_1] = -1.2704
    opt = torch.optim.AdamW(lnet.parameters(), lr=1e-3, weight_decay=1e-6); bestl, statel, wait = np.inf, None, 0
    for ep2 in range(3000):
        lnet.train()
        for b in tr[torch.randperm(len(tr))].split(256):
            loss = ((lnet(U[b]) - L2[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        lnet.eval()
        with torch.no_grad():
            vl2 = ((lnet(U[va]) - L2[va]) ** 2).mean().item()
        if vl2 < bestl - 1e-6:
            bestl, wait, statel = vl2, 0, {k: v.clone() for k, v in lnet.state_dict().items()}
        else:
            wait += 1
            if wait > 100:
                break
    lnet.load_state_dict(statel)
    E = {"net": net.cpu().state_dict(), "lnet": lnet.cpu().state_dict(), "xm": xm, "xs": xs, "val_mse": best, "epochs": ep + 1,
         "lnet_val": bestl, "n_train": len(TH)}
    torch.save(E, ef)
net = nn.Sequential(nn.Linear(7, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, d)); net.load_state_dict(E["net"]); net = net.to(dev).eval()
lnet = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, d)); lnet.load_state_dict(E["lnet"]); lnet = lnet.to(dev).eval()
xm_t, xs_t = torch.as_tensor(E["xm"], device=dev), torch.as_tensor(E["xs"], device=dev)

# ---------------- covariance models (D only) ----------------
MK = np.array(list(ZA.values()))
vZA = np.array([Zs[c][HS].reshape(-1, d).var(0) for c in ZA]); vrat = vZA / vZA[0]            # (4, d)
F500 = get("fid500").reshape(-1, d); v500 = F500.var(0)
STEP_IDX = {"Om": 0, "Ob2": 1, "h": 2, "ns": 3, "s8": 4}
dlv = np.array([(np.log(get(p + "_p")[HS].reshape(-1, d).var(0)) - np.log(get(p + "_m")[HS].reshape(-1, d).var(0))) / STEPS[p] for p in STEPS])
t_var_fid = torch.as_tensor(var_fid, device=dev); t_vrat = torch.as_tensor(vrat, device=dev); t_dlv = torch.as_tensor(dlv, device=dev)
t_MK = torch.as_tensor(MK, device=dev); t_Rinv = torch.as_tensor(Rinv, device=dev)
t_fid5 = torch.as_tensor(FIDV[:5], device=dev); t_lo, t_hi = torch.as_tensor(lo, device=dev), torch.as_tensor(hi, device=dev)


def logvar(th):                                     # th (n, 7) torch -> (n, d) log variance
    if args.cov == "const":
        return torch.log(t_var_fid).expand(len(th), d)
    if args.cov == "lh":
        return lnet(((th - t_lo) / (t_hi - t_lo) * 2 - 1).float()).double() + 2 * torch.log(xs_t)
    m = th[:, 5].clamp(0.0, 0.4)
    k = torch.clamp(torch.searchsorted(t_MK, m.contiguous(), right=True) - 1, 0, 2)
    w = ((m - t_MK[k]) / (t_MK[k + 1] - t_MK[k]))[:, None]
    lv = torch.log(t_var_fid) + torch.log((1 - w) * t_vrat[k] + w * t_vrat[k + 1])
    if args.cov == "full":
        lv = lv + (th[:, :5] - t_fid5) @ t_dlv
    return lv


muZA = torch.as_tensor(np.array([Zs[c][:400][HS if args.half else slice(None)].reshape(-1, d).mean(0) for c in ZA]), device=dev)
dmu = torch.as_tensor(np.array([(get(p + "_p")[HS].reshape(-1, d).mean(0) - get(p + "_m")[HS].reshape(-1, d).mean(0)) / STEPS[p] for p in STEPS]), device=dev)


def mu_of(t):                                       # t (n, 7) torch float64
    if args.emu == "mlp":
        return net(((t - t_lo) / (t_hi - t_lo) * 2 - 1).float()).double() * xs_t + xm_t
    m = t[:, 5].clamp(0.0, 0.4)
    k = torch.clamp(torch.searchsorted(t_MK, m.contiguous(), right=True) - 1, 0, 2)
    w = ((m - t_MK[k]) / (t_MK[k + 1] - t_MK[k]))[:, None]
    return (1 - w) * muZA[k] + w * muZA[k + 1] + (t[:, :5] - t_fid5) @ dmu


@torch.no_grad()
def loglike(th, x):                                 # th (n, 7) numpy, x (d,) numpy
    t = torch.as_tensor(th, device=dev)
    mu = mu_of(t)
    lv = logvar(t); r = (torch.as_tensor(x, device=dev) - mu) * torch.exp(-0.5 * lv)
    chi2 = torch.einsum("ni,ij,nj->n", r, t_Rinv, r)
    ll = -0.5 * chi2
    if not args.no_logdet:
        ll = ll - 0.5 * lv.sum(1)
    return ll.cpu().numpy()


# emulator accuracy at the ZA points (held-out mean of realizations 400-499 x 3 axes)
acc = {}
for c, m in ZA.items():
    th = np.r_[FIDV[:5], m, -1.0][None]
    with torch.no_grad():
        mu = mu_of(torch.as_tensor(th, device=dev)).cpu().numpy()[0]
    T = Zs[c][400:].reshape(-1, d); b = (mu - T.mean(0)) / T.std(0)
    acc[c] = {"rms_bias_over_sigma": float(np.sqrt((b ** 2).mean())), "max_abs_bias_over_sigma": float(np.abs(b).max()),
              "noise_of_mean": float(1 / np.sqrt(len(T)))}
print("emulator accuracy:", json.dumps(acc), flush=True)

pl = np.load(os.path.join(root, "data/planck2018_base_mnu_plikHM_TTTEEE_lowl_lowE_lensing.npz"))
Pi = np.linalg.inv(pl["cov6"])


def make_logpost(x, mtrue, j):
    if args.prior == "B":
        pm = np.r_[FIDV[:5], mtrue] + np.random.default_rng(9000 + j).multivariate_normal(np.zeros(6), np.linalg.inv(Pi))
    def lp(p):
        p = np.atleast_2d(p); full = np.tile(FIDV, (len(p), 1)); full[:, free] = p
        inside = np.all((full >= lo) & (full <= hi), axis=1); out = np.full(len(p), -np.inf)
        if inside.any():
            out[inside] = loglike(full[inside], x)
            if args.prior == "B":
                dl = full[inside][:, :6] - pm; out[inside] += -0.5 * np.einsum("ni,ij,nj->n", dl, Pi, dl)
        return out
    return lp


tag = f"gauss_{args.emu}_{args.cov}{'_nologdet' if args.no_logdet else ''}_{args.prior}" + (f"_half{args.half}" if args.half else "")
res = {"cov": args.cov, "prior": args.prior, "logdet": not args.no_logdet, "emulator": {"val_mse": E["val_mse"], "n_train": E["n_train"]},
       "emulator_accuracy": acc, "sets": {}}
t0 = time.time()
for c, mtrue in ZA.items():
    truth = np.r_[FIDV[:5], mtrue]; rows = []
    for j in range(args.ntest):
        x = Zs[c][400 + j, 2]; r = np.random.default_rng(5000 + j)
        p0 = truth + 1e-3 * (hi[free] - lo[free]) * r.standard_normal((32, 6)); p0[:, 5] = np.abs(p0[:, 5]) + 0.02
        mv = None if args.prior == "B" else [(emcee.moves.DEMove(), 0.4), (emcee.moves.DESnookerMove(), 0.1), (emcee.moves.StretchMove(), 0.5)]
        s = emcee.EnsembleSampler(32, 6, make_logpost(x, mtrue, j), vectorize=True, moves=mv)
        s.run_mcmc(p0, args.nstep, progress=False); n = args.nstep
        tau = s.get_autocorr_time(tol=0, discard=n // 3)
        while (n - n // 3) / np.max(tau) < 50 and n < 48000:
            add = max(args.nstep // 2, int(80 * np.max(tau)) - n); s.run_mcmc(None, add, progress=False); n += add
            tau = s.get_autocorr_time(tol=0, discard=n // 3)
        ch = s.get_chain(discard=n // 3, flat=True, thin=max(1, int(np.max(tau) // 2)))
        rows.append({"mean": ch.mean(0).tolist(), "std": ch.std(0).tolist(), "rank": (ch < truth).mean(0).tolist(),
                     "ul95_mnu": float(np.quantile(ch[:, 5], 0.95)), "n_over_tau": float((n - n // 3) / np.max(tau)), "nstep": n})
    R_ = np.array([q["rank"] for q in rows]); M_ = np.array([q["mean"] for q in rows]); S_ = np.array([q["std"] for q in rows])
    res["sets"][c] = {"rows": rows, "cov68": np.mean((R_ >= 0.16) & (R_ <= 0.84), 0).round(3).tolist(),
                      "cov95": np.mean((R_ >= 0.025) & (R_ <= 0.975), 0).round(3).tolist(),
                      "mean_shift_over_sigma": np.mean((M_ - truth) / S_, 0).round(3).tolist(),
                      "median_sigma": np.median(S_, 0).round(5).tolist(),
                      "min_n_over_tau": float(min(q["n_over_tau"] for q in rows))}
    print(tag, c, "cov68", res["sets"][c]["cov68"], "cov95", res["sets"][c]["cov95"], "shift", res["sets"][c]["mean_shift_over_sigma"],
          f"{(time.time() - t0) / 60:.0f} min", flush=True)
    json.dump(res, open(os.path.join(od, tag + ".json"), "w"), indent=1)
