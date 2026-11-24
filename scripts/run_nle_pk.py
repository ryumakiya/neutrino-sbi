"""Pilot NLE on nwLH with redshift-space P0,P2 (k<=0.5): MLP compression -> sbi NLE (MAF ensemble).

Split by simulation: test = last 200 sims (LOS axis 2 only), val = 150, train = rest (all 3 LOS axes).
Outputs runs/nle_pk/ : compressor, flows, SBC ranks, Mnu posterior summaries.
"""
import json
import os
import time

import numpy as np
import torch

from neutrino_sbi.compression import train_compressor
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES, nwlh_prior, train_nle
from sbi.inference.posteriors import EnsemblePosterior
from sbi.diagnostics import check_sbc

torch.set_num_threads(2)  # leave CPU for the B0 measurement
dev = "cuda" if torch.cuda.is_available() else "cpu"
root = os.path.join(os.path.dirname(__file__), "..")
out = os.path.join(root, "runs", "nle_pk"); os.makedirs(out, exist_ok=True)
N_ENS, N_TEST, N_POST = 5, 200, 500

d = np.load(os.path.join(root, "data", "nwLH_pk.npz"))
theta, x, k = d["theta"], d["x"], d["k"]
nk = len(k)
# features: log P0, P2/P0 (both well-behaved; P0>0 after shot-noise subtraction here)
feat = np.concatenate([np.log(x[..., :nk]), x[..., nk:] / x[..., :nk]], axis=-1)

rng = np.random.default_rng(0)
order = rng.permutation(len(theta))
te, va, tr = order[:N_TEST], order[N_TEST:N_TEST + 150], order[N_TEST + 150:]
mu_x, sd_x = feat[tr].reshape(-1, feat.shape[-1]).mean(0), feat[tr].reshape(-1, feat.shape[-1]).std(0)
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
z = lambda f: (f - mu_x) / sd_x
y = lambda t: (t - lo) / (hi - lo) * 2 - 1   # theta scaled to [-1,1]

Xtr = z(feat[tr]).reshape(-1, feat.shape[-1]); Ytr = np.repeat(y(theta[tr]), 3, axis=0)
Xva = z(feat[va]).reshape(-1, feat.shape[-1]); Yva = np.repeat(y(theta[va]), 3, axis=0)
t0 = time.time()
comp, vloss = train_compressor(Xtr, Ytr, Xva, Yva, device=dev)
print(f"compressor: val MSE {vloss:.4f} ({time.time()-t0:.0f} s)", flush=True)
torch.save({"state": comp.state_dict(), "mu_x": mu_x, "sd_x": sd_x}, os.path.join(out, "compressor.pt"))

def compress(f):
    with torch.no_grad():
        return comp(torch.as_tensor(z(f), dtype=torch.float32, device=dev)).cpu()

# per-parameter regression quality on val (axis 2)
pred = compress(feat[va, 2]).numpy()
r2 = 1 - ((pred - y(theta[va])) ** 2).sum(0) / ((y(theta[va]) - y(theta[va]).mean(0)) ** 2).sum(0)
print("compressor R^2 (val):", dict(zip(PARAM_NAMES, np.round(r2, 3))), flush=True)

# NLE ensemble on t = f(x); training sims: train+val (all axes), sbi does its own validation split
idx = np.concatenate([tr, va])
T = compress(feat[idx].reshape(-1, feat.shape[-1]))
TH = torch.as_tensor(np.repeat(theta[idx], 3, axis=0), dtype=torch.float32)
prior = nwlh_prior()
posts = []
for s in range(N_ENS):
    torch.manual_seed(s)
    inf, est = train_nle(TH, T, prior=prior, model="maf", device="cpu", training_batch_size=256)
    posts.append(inf.build_posterior(est, mcmc_method="slice_np_vectorized",
                                     mcmc_parameters={"num_chains": 20, "warmup_steps": 100, "thin": 2}))
    print(f"NLE flow {s}: trained, best val {inf.summary.get('best_validation_loss', [float('nan')])[-1]}", flush=True)
posterior = EnsemblePosterior(posts)

# Held-out sims (LOS axis 2): one batched MCMC call gives posterior samples for all test x.
# SBC ranks and equal-tailed coverage are both computed from these samples.
th_te = torch.as_tensor(theta[te], dtype=torch.float32)
x_te = compress(feat[te, 2])
t0 = time.time()
samples = posterior.sample_batched((N_POST,), x=x_te, show_progress_bars=False)  # (N_POST, N_TEST, 7)
print(f"posterior sampling for {N_TEST} test sims: {time.time()-t0:.0f} s", flush=True)
np.savez(os.path.join(out, "test_samples.npz"), samples=samples.numpy(), theta=theta[te], test_sims=d["sim"][te])
ranks = (samples < th_te.unsqueeze(0)).sum(0)                 # (N_TEST, 7)
stats = check_sbc(ranks, th_te, samples[0], num_posterior_samples=N_POST)
res = {"r2_val": dict(zip(PARAM_NAMES, map(float, r2))),
       "sbc_ks_pvals": dict(zip(PARAM_NAMES, map(float, stats["ks_pvals"]))),
       "sbc_c2st_ranks": dict(zip(PARAM_NAMES, map(float, stats["c2st_ranks"])))}
S = samples.numpy()
for j, name in enumerate(PARAM_NAMES):
    q = ranks[:, j].numpy() / N_POST
    for lv in (0.68, 0.95):
        res[f"cov_{lv}_{name}"] = float(np.mean((q >= (1 - lv) / 2) & (q <= (1 + lv) / 2)))
    res[f"sigma_median_{name}"] = float(np.median(S[:, :, j].std(0)))
mnu_t = theta[te][:, 5]; low = mnu_t < 0.2
q = ranks[:, 5].numpy() / N_POST
for lv in (0.68, 0.95):
    res[f"cov_{lv}_Mnu<0.2"] = float(np.mean(((q >= (1 - lv) / 2) & (q <= (1 + lv) / 2))[low]))
res["sigma_median_Mnu<0.2"] = float(np.median(S[:, low, 5].std(0)))
res["n_test_Mnu<0.2"] = int(low.sum())
json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
