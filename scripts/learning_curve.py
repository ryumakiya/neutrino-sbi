"""Test B: does the Mnu information extracted from the nwLH set grow with the number of training sims?
R^2 on a fixed held-out set of 200 sims for: MLP regression on asinh-transformed B0 (and P0,P2 if
available), and asinh-MOPED + quadratic fit. Ntrain = 250, 500, 1000, 1800. 3 seeds for the MLP.
"""
import json
import sys
import numpy as np
import torch
from neutrino_sbi.compression import QuadraticEmulator, ScoreCompressor, hartlap_precision, _quad_features, train_compressor
from neutrino_sbi.datasets import load_nwlh, load_official
from neutrino_sbi.nle import NWLH_HIGH, NWLH_LOW, PARAM_NAMES

stats = tuple(sys.argv[1].split("+")) if len(sys.argv) > 1 else ("bk",)
torch.set_num_threads(2)
lo, hi = np.array(NWLH_LOW), np.array(NWLH_HIGH)
TH0 = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.1, -1.0])
theta, X, sims = load_nwlh(stats)
F = load_official("fiducial", range(15000), (2,), stats)
s = np.median(np.abs(F), 0)
Xt, Ft = np.arcsinh(X / s), np.arcsinh(F / s)
rng = np.random.default_rng(0); p = rng.permutation(len(sims)); te, pool = p[:200], p[200:]
y = lambda t: (t - lo) / (hi - lo) * 2 - 1
dev = "cuda" if torch.cuda.is_available() else "cpu"


def r2(pred, true):
    return {n: round(float(1 - ((pred[:, k] - true[:, k]) ** 2).sum() / ((true[:, k] - true[:, k].mean()) ** 2).sum()), 3)
            for k, n in enumerate(PARAM_NAMES)}


res = {"stats": stats, "n_avail": int(len(sims))}
for n in [250, 500, 1000, len(pool)]:
    tr = pool[:n]
    mu, sd = Xt[tr].mean(0), Xt[tr].std(0); z = lambda a: (a - mu) / sd
    mlp = []
    for seed in range(3):
        nv = max(n // 8, 25)
        net, _ = train_compressor(z(Xt[tr[nv:]]), y(theta[tr[nv:]]), z(Xt[tr[:nv]]), y(theta[tr[:nv]]), device=dev, seed=seed)
        with torch.no_grad():
            pr = net(torch.as_tensor(z(Xt[te]), dtype=torch.float32, device=dev)).cpu().numpy()
        mlp.append(r2(pr, y(theta[te])))
    # MOPED on half of tr (emulator), quadratic regression of theta on t using the other half
    h = n // 2
    emu = QuadraticEmulator(theta[tr[:h]], Xt[tr[:h]], lo, hi)
    comp = ScoreCompressor(emu.mean(TH0)[0], emu.jacobian(TH0), hartlap_precision(Ft))
    tt = comp(Xt)
    A = _quad_features(tt[tr[h:]]); c, *_ = np.linalg.lstsq(A, theta[tr[h:]], rcond=None)
    res[n] = {"mlp_mean": {k: round(float(np.mean([m[k] for m in mlp])), 3) for k in PARAM_NAMES},
              "moped_quad": r2(_quad_features(tt[te]) @ c, theta[te])}
    print(n, json.dumps(res[n]), flush=True)
json.dump(res, open(f"runs/learning_curve_{'+'.join(stats)}.json", "w"), indent=1)
