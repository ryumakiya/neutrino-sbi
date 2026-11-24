"""Reproduce Hahn+2020 Table 2 (kmax=0.5) from the public Quijote halo statistics, as a test of
our Fisher machinery, and give the 'same parameter set' baseline for the SBI comparison.

Parameters: Om, Ob(Ob2 sets), h, ns, s8, Mnu  [+ nuisance Mmin (3.1/3.3e13 catalogues), b1].
b1 is treated as an amplitude nuisance: dP_ell/db1 = 2 P_ell, dB0/db1 = 3 B0 at b1=1 (our
assumption; Hahn's exact b1 implementation is checked by comparing to Table 2).
Usage: python fisher_hahn.py [--ncov 15000] [--cov-axes 2] [--nderiv 500] [--kmax 0.5]
"""
import argparse
import json

import numpy as np

from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.fisher import STEPS, central_derivative, fisher_matrix, fixed_params_sigmas, marginal_sigmas
from neutrino_sbi.official import load_set

ap = argparse.ArgumentParser()
ap.add_argument("--ncov", type=int, default=15000)
ap.add_argument("--cov-axes", type=int, nargs="+", default=[2])
ap.add_argument("--nderiv", type=int, default=500)
ap.add_argument("--nmmin", type=int, default=500)
ap.add_argument("--kmax", type=float, default=0.5)
args = ap.parse_args()
AX = [0, 1, 2]


def stat_all(stat):
    load = lambda c, n, axes, **kw: load_set(c, range(n), axes, stat=stat, kmax=args.kmax, **kw)
    cov_sims = load("fiducial", args.ncov, args.cov_axes)
    fid = load("fiducial", args.nderiv, AX)
    d = {}
    for p in STEPS:
        d[p] = central_derivative(load(p + "_p", args.nderiv, AX), load(p + "_m", args.nderiv, AX), STEPS[p])
    d["Mnu"] = mnu_derivative_hahn(load("fiducial_ZA", args.nderiv, AX), load("Mnu_p", args.nderiv, AX),
                                   load("Mnu_pp", args.nderiv, AX), load("Mnu_ppp", args.nderiv, AX))
    mm = lambda m: load("fiducial", args.nmmin, AX, sub=("Bk_RS" if stat == "bk" else "Pk_RS") + f"_Mmin{m}")
    d["Mmin"] = central_derivative(mm("3.3e13"), mm("3.1e13"), 0.2)   # per 1e13 Msun/h
    d["b1"] = (3.0 if stat == "bk" else 2.0) * fid.mean(0)
    return cov_sims, d


names = ["Om", "Ob2", "h", "ns", "s8", "Mnu", "Mmin", "b1"]
res = {}
blocks = {s: stat_all(s) for s in ("pk", "bk")}
for label, stats in [("P0+P2", ["pk"]), ("B0", ["bk"]), ("P0+P2+B0", ["pk", "bk"])]:
    cov_sims = np.concatenate([blocks[s][0] for s in stats], axis=1)
    D = np.array([np.concatenate([blocks[s][1][p] for s in stats]) for p in names])
    F = fisher_matrix(D, hartlap_precision(cov_sims))
    res[label] = {
        "all8 (Hahn Table 2 setup)": dict(zip(names, map(float, marginal_sigmas(F)))),
        "6 cosmo, nuisance fixed": dict(zip(names[:6], map(float, fixed_params_sigmas(F, list(range(6)))))),
        "Ndata": int(cov_sims.shape[1]), "Ncov": int(cov_sims.shape[0]),
    }
    print(label, "sigma(Mnu): all8 %.4f | nuisance fixed %.4f" % (res[label]["all8 (Hahn Table 2 setup)"]["Mnu"],
                                                                  res[label]["6 cosmo, nuisance fixed"]["Mnu"]), flush=True)
res["Hahn Table 2 (kmax=0.5)"] = {"P0+P2": 0.294, "B0": 0.054, "P0+P2+B0": 0.035}
json.dump(res, open("runs/fisher_hahn.json", "w"), indent=1)
print(json.dumps(res, indent=1))
