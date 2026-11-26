"""Derivative-noise check of the Hahn+2020 Fisher forecast (Wilson & Bean 2024; Coulton & Wandelt 2023).

Derivatives are built twice from disjoint halves of the derivative sims (0-249, 250-499; 3 RSD axes each).
  F_std   = d^T C^-1 d with d from all 500       (standard, noise-biased high)
  F_half  = d_a^T C^-1 d_a from one half          (noisier: shows the trend with N)
  F_cross = sym(d_a^T C^-1 d_b)                   (noise in d_a and d_b is independent, so the noise
                                                    term averages to zero: an approx. unbiased estimate)
Reported: marginalized sigma(Mnu) for P0+P2, B0, P0+P2+B0 with Hahn's 8 parameters
(Om, Ob2, h, ns, s8, Mnu, Mmin, b1), and unmarginalized. Uses public files (z axis covariance, 15000 sims).
"""
import json
import numpy as np
from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS, central_derivative
from neutrino_sbi.official import load_set

AX = [0, 1, 2]
halves = {"a": range(0, 250), "b": range(250, 500), "all": range(500)}
names = ["Om", "Ob2", "h", "ns", "s8", "Mnu", "Mmin", "b1"]


def derivs(stat, idx):
    L = lambda c, **kw: load_set(c, idx, AX, stat=stat, **kw)
    d = {p: central_derivative(L(p + "_p"), L(p + "_m"), STEPS[p]) for p in STEPS}
    z = L("fiducial_ZA")
    d["Mnu"] = mnu_derivative_hahn(z, L("Mnu_p"), L("Mnu_pp"), L("Mnu_ppp"))
    sub = "Bk_RS" if stat == "bk" else "Pk_RS"
    d["Mmin"] = central_derivative(L("fiducial", sub=sub + "_Mmin3.3e13"), L("fiducial", sub=sub + "_Mmin3.1e13"), 0.2)
    d["b1"] = (3.0 if stat == "bk" else 2.0) * L("fiducial").mean(0)
    return np.array([d[n] for n in names])


blocks = {}
for stat in ("pk", "bk"):
    blocks[stat] = {"cov": load_set("fiducial", range(15000), [2], stat=stat), **{h: derivs(stat, i) for h, i in halves.items()}}
    print("loaded", stat, flush=True)

res = {}
for label, stats in [("P0+P2", ["pk"]), ("B0", ["bk"]), ("P0+P2+B0", ["pk", "bk"])]:
    Ci = hartlap_precision(np.concatenate([blocks[s]["cov"] for s in stats], axis=1))
    D = {h: np.concatenate([blocks[s][h] for s in stats], axis=1) for h in halves}
    F = {"std (500)": D["all"] @ Ci @ D["all"].T, "half a (250)": D["a"] @ Ci @ D["a"].T,
         "half b (250)": D["b"] @ Ci @ D["b"].T}
    Fc = D["a"] @ Ci @ D["b"].T; F["cross a x b"] = 0.5 * (Fc + Fc.T)
    r = {}
    for k, M in F.items():
        ev = np.linalg.eigvalsh(M)
        inv = np.linalg.inv(M) if ev.min() > 0 else None
        r[k] = {"sigma_Mnu_marg": None if inv is None else round(float(np.sqrt(inv[5, 5])), 4),
                "sigma_Mnu_unmarg": round(float(1 / np.sqrt(M[5, 5])) if M[5, 5] > 0 else float("nan"), 4),
                "min_eigenvalue_positive": bool(ev.min() > 0)}
    res[label] = r
    print(label, json.dumps(r), flush=True)
res["Hahn Table 2 (kmax=0.5)"] = {"P0+P2": 0.294, "B0": 0.054, "P0+P2+B0": 0.035}
json.dump(res, open("runs/fisher_split_noise.json", "w"), indent=1)
