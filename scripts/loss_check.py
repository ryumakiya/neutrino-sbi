"""Would the training loss have revealed that the NLE misses the shape of p(t|theta)? (no change to production nets)

1. Production NLE (5 flows): per-member mean log p(t|theta) on its training set (gauss_cache.npz = the NLE training
   set), on the held-out ZA realizations 400-499 x 3 axes at the four fixed points, and on the 200 nwLH test sims.
   The loss curves were not saved in production, so one member (seed 100, same data and settings) is retrained here
   with the curves recorded: epochs, final validation loss, epoch-to-epoch scatter near the stop, and the standard
   error of the validation loss from the validation-set size.
2. At each fixed point, mean log p per held-out t (realizations 400-499 x 3 axes) under
   (a) the production NLE, (b) a Gaussian with the NLE's own mean / covariance (from 20,000 NLE draws),
   (c) a Gaussian with the mean / covariance of the training realizations 0-399 x 3 axes,
   (d) a small flow conditioned on Mnu only, trained on realizations 0-399 x 3 axes (the "1,200" pilot that reproduced
       the skewness), and (e) the Gaussian with that flow's own mean / covariance.
   (d) - (e) and (a) - (b) are the shape contributions in nats per sample.
Usage: python loss_check.py <stat>   -> runs/diag_none/loss_check_<stat>.json
"""
import json
import os
import sys

import numpy as np
import torch
from scipy import stats as ss

from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import nwlh_prior, train_nle
from sbi.utils import BoxUniform

torch.set_num_threads(2)
st = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
E = torch.load(os.path.join(run, "nle_ensemble.pt"), weights_only=False); ests = [e.eval() for e in E["estimators"]]
Cp = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(Cp["feat_mu"].shape[0], 7); net.load_state_dict(Cp["net"]); net.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
ZA = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}


def comp(c, idx):
    X = np.arcsinh(load_official(c, idx, (0, 1, 2), stats) / scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - Cp["feat_mu"]) / Cp["feat_sd"], dtype=torch.float32)).numpy()


@torch.no_grad()
def lp_member(e, t, th):
    return e.log_prob(torch.as_tensor(t[None], dtype=torch.float32), condition=torch.as_tensor(th, dtype=torch.float32))[0].numpy()


def gauss_lp(t, m, C):
    return ss.multivariate_normal(m, C).logpdf(t)


out = {"stat": st}
Z = np.load(os.path.join(run, "gauss_cache.npz")); th_tr, t_tr = Z["th_tr"], Z["t_tr"]
S = np.load(os.path.join(run, "summaries_nwlh.npz")); te = S["te"][:200]
HO = {c: comp(c, range(400, 500)) for c in ZA}; TR = {c: comp(c, range(0, 400)) for c in ZA}
# 1. per-member mean log p
mem = []
for k, e in enumerate(ests):
    row = {"train": float(lp_member(e, t_tr, th_tr).mean()), "nwlh_test": float(lp_member(e, S["t"][te], S["theta"][te]).mean())}
    for c, m in ZA.items():
        th = np.tile(FID, (len(HO[c]), 1)); th[:, 5] = m
        row[c] = float(lp_member(e, HO[c], th).mean())
    mem.append(row)
    print("member", k, {a: round(b, 3) for a, b in row.items()}, flush=True)
out["members_mean_logp"] = mem
# retrain one member with loss curves recorded
torch.manual_seed(100)
inf, est = train_nle(torch.as_tensor(th_tr, dtype=torch.float32), torch.as_tensor(t_tr, dtype=torch.float32),
                     prior=nwlh_prior(mnu_min=E["args"].get("mnu_min")), model="maf", device="cpu", training_batch_size=128,
                     show_train_summary=False)
vl, tl = np.array(inf.summary["validation_loss"]), np.array(inf.summary["training_loss"])
nval = int(round(0.1 * len(t_tr)))
lp_rep = lp_member(est.eval(), t_tr, th_tr)
out["retrained_member"] = {"epochs": len(vl), "best_epoch": int(np.argmin(vl)) + 1, "best_val_loss": float(vl.min()),
                           "final_train_loss": float(tl[-1]), "val_loss_last20": vl[-20:].round(3).tolist(),
                           "val_epoch_scatter_last20": float(np.std(np.diff(vl[-20:]))),
                           "val_loss_se_from_size": float(np.std(-lp_rep) / np.sqrt(nval)), "n_val": nval,
                           "val_curve": vl.round(4).tolist(), "train_curve": tl.round(4).tolist()}
print("retrained member:", {k: v for k, v in out["retrained_member"].items() if not k.endswith("curve")}, flush=True)
# 2. shape contributions at the fixed points; small Mnu-only flow on realizations 0-399
T1 = np.concatenate([TR[c] for c in ZA]); M1 = np.concatenate([np.full((len(TR[c]), 1), m) for c, m in ZA.items()])
torch.manual_seed(1)
inf1, fl = train_nle(torch.as_tensor(M1, dtype=torch.float32), torch.as_tensor(T1, dtype=torch.float32),
                     prior=BoxUniform(torch.tensor([0.0]), torch.tensor([0.5])), model="maf", device="cpu", training_batch_size=128,
                     show_train_summary=False)
fl.eval()
pts = {}
for c, m in ZA.items():
    th = FID.copy(); th[5] = m; t = HO[c]
    with torch.no_grad():
        xn = torch.cat([e.sample((4000,), condition=torch.as_tensor(th[None], dtype=torch.float32))[:, 0] for e in ests]).numpy()
        xf = fl.sample((20000,), condition=torch.tensor([[m]])).numpy()[:, 0]
        lpf = fl.log_prob(torch.as_tensor(t[None], dtype=torch.float32), condition=torch.tensor([[m]] * len(t), dtype=torch.float32))[0].numpy()
    lpn = np.log(np.mean(np.exp(np.array([lp_member(e, t, np.tile(th, (len(t), 1))) for e in ests])), 0))
    r = {"a_NLE": float(lpn.mean()), "b_gauss_NLEmoments": float(gauss_lp(t, xn.mean(0), np.cov(xn, rowvar=False)).mean()),
         "c_gauss_trainsims": float(gauss_lp(t, TR[c].mean(0), np.cov(TR[c], rowvar=False)).mean()),
         "d_smallflow": float(lpf.mean()), "e_gauss_smallflow_moments": float(gauss_lp(t, xf.mean(0), np.cov(xf, rowvar=False)).mean()),
         "se_of_mean": float(np.std(lpn) / np.sqrt(len(t) / 3))}
    r["shape_gain_NLE_a_minus_b"] = r["a_NLE"] - r["b_gauss_NLEmoments"]
    r["shape_gain_smallflow_d_minus_e"] = r["d_smallflow"] - r["e_gauss_smallflow_moments"]
    r["smallflow_vs_gauss_trainsims_d_minus_c"] = r["d_smallflow"] - r["c_gauss_trainsims"]
    r["skew_smallflow"] = ss.skew(xf, axis=0).round(2).tolist(); r["skew_sims"] = ss.skew(t, axis=0).round(2).tolist()
    pts[c] = r
    print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
out["fixed_points"] = pts
out["smallflow_val_curve"] = np.array(inf1.summary["validation_loss"]).round(4).tolist()
json.dump(out, open(os.path.join(root, "runs", "diag_none", f"loss_check_{st}.json"), "w"), indent=1)
