"""Skewness / excess kurtosis of t at the fixed ZA points under each NLE ensemble member separately (does averaging
the 5 members smooth the shape?). 20,000 samples per member and point. No training. -> runs/diag_none/skew_members.json"""
import json, os
import numpy as np, torch
from scipy import stats as ss
root = os.path.join(os.path.dirname(__file__), "..")
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0, -1.0]); TRUE = {"fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
out = {}
for st in ("pkbk", "bk"):
    E = torch.load(os.path.join(root, f"runs/nle/{st}_mlp_wfixed_local300_asinh_planck/nle_ensemble.pt"), weights_only=False)
    ests = [e.cuda().eval() for e in E["estimators"]]
    for c, m in TRUE.items():
        th = FID.copy(); th[5] = m; cond = torch.as_tensor(th[None], dtype=torch.float32).cuda()
        with torch.no_grad():
            xs = [e.sample((20000,), condition=cond)[:, 0].cpu().numpy() for e in ests]
        allx = np.concatenate(xs)
        out[f"{st}|{c}"] = {"skew_members": [ss.skew(x, axis=0).round(2).tolist() for x in xs],
                            "skew_mixture": ss.skew(allx, axis=0).round(2).tolist(),
                            "exkurt_members": [ss.kurtosis(x, axis=0).round(2).tolist() for x in xs],
                            "exkurt_mixture": ss.kurtosis(allx, axis=0).round(2).tolist()}
        print(st, c, "max|skew| per member", [round(float(np.abs(ss.skew(x, axis=0)).max()), 2) for x in xs],
              "mixture", round(float(np.abs(ss.skew(allx, axis=0)).max()), 2), flush=True)
json.dump(out, open(os.path.join(root, "runs/diag_none/skew_members.json"), "w"), indent=1)
