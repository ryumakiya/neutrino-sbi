"""Test A: is the Mnu signal in B0 (and P) visible near the fiducial cosmology?

Score compression at the fiducial point using the public sets (all Zel'dovich for Mnu):
  theta_hat = F^-1 dmu^T C^-1 (x - mu_ref)   (a linear, locally unbiased estimator; Fisher/MOPED)
Derivatives from realizations 0-249 of each set, estimates evaluated on the independent
realizations 250-499 (z axis), so the test is not in-sample. Reported for Mnu alone (others fixed)
and with the LCDM parameters [+ Mmin, b1] marginalized.
"""
import json
import numpy as np
from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS, central_derivative
from neutrino_sbi.official import load_set

AX = [0, 1, 2]
res = {}
for stat in ("bk", "pk"):
    L = lambda c, idx, axes, **kw: load_set(c, idx, axes, stat=stat, **kw)
    C = hartlap_precision(L("fiducial", range(15000), [2]))
    D, tr, ev = {}, range(0, 250), range(250, 500)
    sets = {c: L(c, tr, AX) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}
    D["Mnu"] = mnu_derivative_hahn(*sets.values())
    for p in STEPS:
        D[p] = central_derivative(L(p + "_p", tr, AX), L(p + "_m", tr, AX), STEPS[p])
    sub = "Bk_RS" if stat == "bk" else "Pk_RS"
    D["Mmin"] = central_derivative(L("fiducial", tr, AX, sub=sub + "_Mmin3.3e13"), L("fiducial", tr, AX, sub=sub + "_Mmin3.1e13"), 0.2)
    D["b1"] = (3.0 if stat == "bk" else 2.0) * sets["fiducial_ZA"].mean(0)
    mu0 = sets["fiducial_ZA"].mean(0)
    out = {}
    for label, names in [("Mnu only", ["Mnu"]), ("LCDM marginalized", ["Mnu"] + list(STEPS)),
                         ("LCDM+Mmin+b1 marginalized", ["Mnu"] + list(STEPS) + ["Mmin", "b1"])]:
        A = np.array([D[n] for n in names]); F = A @ C @ A.T; Finv = np.linalg.inv(F)
        est = lambda X: ((X - mu0) @ C @ A.T @ Finv)[:, 0]
        r = {"fisher_sigma_Mnu": float(np.sqrt(Finv[0, 0]))}
        for c, m in [("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]:
            e = est(L(c, ev, [2]))
            r[c] = {"true": m, "mean": round(float(e.mean()), 4), "std": round(float(e.std()), 4)}
        r["separation_0.1_vs_0.2_in_sigma"] = round((r["Mnu_pp"]["mean"] - r["Mnu_p"]["mean"]) / np.sqrt((r["Mnu_p"]["std"] ** 2 + r["Mnu_pp"]["std"] ** 2) / 2), 2)
        out[label] = r
        print(stat, label, json.dumps(r), flush=True)
    res[stat] = out
json.dump(res, open("runs/local_mnu_signal.json", "w"), indent=1)
