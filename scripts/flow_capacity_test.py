"""Can a flow of the production structure (sbi MAF defaults, hidden 50, 5 transforms, batch 128) learn the skewness
of t at the fixed points when it is given many realizations there? Small side test; the production networks are not
touched. One network per case, CPU.
  A450 : condition = Mnu only; data = the four ZA sets, realizations 150-299 x 3 axes (the near-fiducial part of the
         production NLE training set)                                       -> skewness at Mnu = 0, 0.1, 0.2, 0.4
  A1200: same with realizations 0-399 x 3 axes (more data per point; 0-149 were used by the compressor)
  A750 : realizations 150-399 x 3 axes (no overlap with the compressor's training realizations 0-149)
  A750_holdout: as A750 but Mnu_pp (0.2 eV) left out of training (shape interpolation test)
  (--cases selects; default A450 A1200 B2LPT)
  B2LPT: the fiducial 2LPT t (15,000 sims, z axis, gauss_cache.npz) with a dummy random condition (learns p(t))
Reference: skewness of the simulations (ZA: realizations 400-499 x 3 axes, held out; 2LPT: the 15,000 themselves).
Usage: python flow_capacity_test.py <tag>   -> runs/diag_none/flow_capacity_<stat>.json
"""
import json
import os
import sys

import numpy as np
import torch
from scipy import stats as ss

from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official
from neutrino_sbi.nle import train_nle
from sbi.utils import BoxUniform

torch.set_num_threads(2)
tag = sys.argv[1]; st = tag.split("_")[0]
CASES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A450", "A1200", "B2LPT"]
root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", tag)
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
SETS = [("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]


def t_of(c, idx):
    X = np.arcsinh(load_official(c, idx, (0, 1, 2), stats) / scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()


ref = {c: t_of(c, range(400, 500)) for c, _ in SETS}
out = {"tag": tag, "sims_skew": {c: ss.skew(v, axis=0).round(2).tolist() for c, v in ref.items()}}
torch.manual_seed(1)
for name, idx, skip in (("A450", range(150, 300), None), ("A1200", range(0, 400), None),
                        ("A750", range(150, 400), None), ("A750_holdout", range(150, 400), "Mnu_pp")):
    if name not in CASES:
        continue
    T, TH = [], []
    for c, m in SETS:
        if c == skip:
            continue
        t = t_of(c, idx); T.append(t); TH.append(np.full((len(t), 1), m))
    T, TH = torch.as_tensor(np.concatenate(T), dtype=torch.float32), torch.as_tensor(np.concatenate(TH), dtype=torch.float32)
    prior = BoxUniform(torch.tensor([0.0]), torch.tensor([0.5]))
    _, est = train_nle(TH, T, prior=prior, model="maf", device="cpu", training_batch_size=128)
    res = {}
    for c, m in SETS:
        with torch.no_grad():
            x = est.sample((20000,), condition=torch.tensor([[m]])).numpy()[:, 0]
        res[c] = {"skew_flow": ss.skew(x, axis=0).round(2).tolist(), "exkurt_flow": ss.kurtosis(x, axis=0).round(2).tolist()}
        print(name, c, "flow", res[c]["skew_flow"], "sims", out["sims_skew"][c], flush=True)
    out[name] = res
if "B2LPT" not in CASES:
    json.dump(out, open(os.path.join(root, "runs", "diag_none", f"flow_capacity_{st}_{'_'.join(CASES)}.json"), "w"), indent=1)
    raise SystemExit
t2 = np.load(os.path.join(run, "gauss_cache.npz"))["t_cov"]
d = torch.rand(len(t2), 1)
_, est = train_nle(d, torch.as_tensor(t2, dtype=torch.float32), prior=BoxUniform(torch.tensor([0.0]), torch.tensor([1.0])),
                   model="maf", device="cpu", training_batch_size=128)
with torch.no_grad():
    x = est.sample((20000,), condition=torch.tensor([[0.5]])).numpy()[:, 0]
out["B2LPT"] = {"skew_flow": ss.skew(x, axis=0).round(2).tolist(), "skew_sims": ss.skew(t2, axis=0).round(2).tolist(),
                "exkurt_flow": ss.kurtosis(x, axis=0).round(2).tolist(), "exkurt_sims": ss.kurtosis(t2, axis=0).round(2).tolist()}
print("B2LPT flow", out["B2LPT"]["skew_flow"], "sims", out["B2LPT"]["skew_sims"], flush=True)
json.dump(out, open(os.path.join(root, "runs", "diag_none", f"flow_capacity_{st}.json"), "w"), indent=1)
