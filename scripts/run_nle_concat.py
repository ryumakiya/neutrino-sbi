"""P and B compressed separately, then concatenated (coordinator request 11/30, after P alone came out narrower than
P+B under setting A): does the joint P+B MLP compression lose the P information?

  t = [t_P(x_P), t_B(x_B)]  (7 + 7 = 14 summaries) using the already trained compressors of the P-only and B-only runs
  (runs/nle/{pk,bk}_mlp_wfixed_local300_asinh_planck/compressor.pt; same asinh transform and standardisation).
  The NLE ensemble (5 MAFs, sbi, same settings as run_nle.py) is trained on the same NLE-training set as the paper runs:
  nwLH NLE split (identical split in all runs, seed 0) + near-fiducial sets realizations 150-299 x 3 axes.
  --recompress 7 : additionally map the 14 summaries to 7 with a small MLP regression (trained on the compressor split
  only: nwLH compressor split + local realizations 0-149), then train the NLE on those 7.
Output run directory: runs/nle/pkbk_concat{14|7}_wfixed_local300_asinh_planck (nle_ensemble.pt with the P+B run args,
samples_<set>.npz with t of the test realizations 300-399, z axis), sampled afterwards with resample_nle.py.
"""
import argparse
import os

import numpy as np
import torch

from neutrino_sbi.compression import MLPCompressor, train_compressor
from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, nwlh_prior, train_nle

ap = argparse.ArgumentParser(); ap.add_argument("--recompress", type=int, default=0); args = ap.parse_args()
torch.set_num_threads(2)
root = os.path.join(os.path.dirname(__file__), "..")
R = lambda st: os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
ref = torch.load(os.path.join(R("pkbk"), "nle_ensemble.pt"), weights_only=False)["args"]
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0])
TRUE = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
comp = {}
for st in ("pk", "bk"):
    C = torch.load(os.path.join(R(st), "compressor.pt"), weights_only=False)
    net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
    sc = np.median(np.abs(load_official("fiducial", range(1000), (2,), (st,))), 0)
    comp[st] = (net, C, sc)


def T(st, X):
    net, C, sc = comp[st]
    with torch.no_grad():
        return net(torch.as_tensor((np.arcsinh(X / sc) - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


def tcat(cosmo, idx, axes):
    return np.concatenate([T(st, load_official(cosmo, idx, axes, (st,))) for st in ("pk", "bk")], 1)


S = {st: np.load(os.path.join(R(st), "summaries_nwlh.npz")) for st in ("pk", "bk")}
theta = S["pk"]["theta"]; ntr, ctr = S["pk"]["ntr"], S["pk"]["ctr"]
t_nw = np.concatenate([S["pk"]["t"], S["bk"]["t"]], 1)
half, n = ref["add_local"] // 2, ref["add_local"]
loc_n = [(np.tile(np.r_[FID[:5], m, FID[6]], (3 * (n - half), 1)), tcat(c, range(half, n), (0, 1, 2))) for c, m in TRUE.items()]
th_n = np.concatenate([theta[ntr]] + [a for a, _ in loc_n]); t_n = np.concatenate([t_nw[ntr]] + [b for _, b in loc_n])
t_test = {c: tcat(c, range(n, n + 100), (2,)) for c in TRUE}
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH); lo[5] = ref["mnu_min"]
tag = "pkbk_concat14_wfixed_local300_asinh_planck"
if args.recompress:
    loc_c = [(np.tile(np.r_[FID[:5], m, FID[6]], (3 * half, 1)), tcat(c, range(0, half), (0, 1, 2))) for c, m in TRUE.items()]
    th_c = np.concatenate([theta[ctr]] + [a for a, _ in loc_c]); t_c = np.concatenate([t_nw[ctr]] + [b for _, b in loc_c])
    mu, sd = t_c.mean(0), t_c.std(0); y = lambda th: (th - lo) / (hi - lo) * 2 - 1
    pv = np.random.default_rng(1).permutation(len(t_c)); nv = len(t_c) // 8
    rnet, _ = train_compressor((t_c[pv[nv:]] - mu) / sd, y(th_c[pv[nv:]]), (t_c[pv[:nv]] - mu) / sd, y(th_c[pv[:nv]]),
                               hidden=(64, 64))
    rc = lambda t: rnet(torch.as_tensor((t - mu) / sd, dtype=torch.float32)).detach().numpy()
    t_n = rc(t_n); t_test = {c: rc(v) for c, v in t_test.items()}
    tag = "pkbk_concat7_wfixed_local300_asinh_planck"
out = os.path.join(root, "runs", "nle", tag); os.makedirs(out, exist_ok=True)
print(tag, "NLE training set", t_n.shape, flush=True)
prior = nwlh_prior(mnu_min=ref["mnu_min"]); ests = []
for s in range(5):
    torch.manual_seed(100 + s)
    inf, est = train_nle(torch.as_tensor(th_n, dtype=torch.float32), torch.as_tensor(t_n, dtype=torch.float32), prior=prior,
                         model="maf", device="cpu", training_batch_size=128, show_train_summary=False)
    ests.append(est); print("flow", s, "epochs", inf.summary["epochs_trained"][-1], flush=True)
a = dict(ref); a["stats"] = "pkbk_concat"; a["compressor"] = f"concat{t_n.shape[1]}"
torch.save({"estimators": ests, "args": a}, os.path.join(out, "nle_ensemble.pt"))
for c, v in t_test.items():
    np.savez(os.path.join(out, f"samples_{c}.npz"), t=v)
print("saved", out, flush=True)
