"""Choose k_max for the one-loop EFT power spectrum multipoles (CLASS-PT) on Quijote halos (z = 0, M > 3.2e13).
Run with the classpt environment (/home/ryu/miniconda3/envs/classpt/bin/python).

Data: mean P0, P2 (official Quijote estimator, shot noise NOT subtracted) of the fiducial 2LPT sims (15,000, z axis)
and of the ZA sets fiducial_ZA, Mnu_p/pp/ppp (500 x 3 axes); covariance of ONE box from the same sims (for the ZA sets,
from the fiducial 2LPT sims). Model: CLASS-PT, RSD, IR resummation, cb power ("cb": "Yes"), at the true cosmology of
each set. Nuisance: b1, b2, bG2, bGamma3, cs0, cs2, Pshot, a0 (k^2 shot), b4 (k^4 mu^4 FoG counterterm).
For k_max in {0.10, 0.15, 0.20, 0.25, 0.30} (k_min = the first bin, 0.0089):
  (i)  fixed cosmology, best-fit nuisance with the covariance of N boxes (C/N, N = 1, 10, 100, 1000): chi^2 / dof and
       p-value -> the largest volume at which the model still fits the simulation mean
  (ii) free amplitude amp = A_s / A_s,fid (A_s fixed across the Quijote Mnu sets; truth 1) with the nuisance: shift of the best fit from the truth in units of
       its statistical error for N boxes (from the inverse Hessian of chi^2)
Output: runs/pt/fit_P.json and fit_P.md
"""
import json
import os
import sys

import numpy as np
from scipy import optimize, stats as ss

sys.path.insert(0, "/home/ryu/work/codes/CLASS-PT/python")
from classy import Class  # noqa: E402

root = "/home/ryu/work/neutrino-sbi"; od = os.path.join(root, "runs", "pt"); os.makedirs(od, exist_ok=True)
A = np.load("/mnt/d_drive/quijote_data/stats/official_cache_fisher.npz")
kall = np.load("/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH/pkRS_ax2/0.npz")["k"][:79]
FIDc = dict(h=0.6711, Om=0.3175, Ob=0.049, ns=0.9624, s8=0.834, Mnu=0.0)
SETS = {"fiducial_2LPT": 0.0, "fiducial_ZA": 0.0, "Mnu_p": 0.1, "Mnu_pp": 0.2, "Mnu_ppp": 0.4}
Pcov = A["pk_cov"].astype(float)                                     # (15000, 158)
DATA = {"fiducial_2LPT": Pcov.mean(0)}
for c in list(SETS)[1:]:
    DATA[c] = A[f"pk_{c}"].reshape(-1, 158).mean(0)
C1 = np.cov(Pcov, rowvar=False)


def _as_fid():
    h = FIDc["h"]; c = Class()
    c.set({"output": "mPk", "h": h, "omega_b": FIDc["Ob"] * h ** 2, "omega_cdm": (FIDc["Om"] - FIDc["Ob"]) * h ** 2,
           "n_s": FIDc["ns"], "sigma8": FIDc["s8"], "P_k_max_h/Mpc": 1.0}); c.compute()
    return c.get_current_derived_parameters(["A_s"])["A_s"]


AS_FID = _as_fid()          # Quijote keeps A_s fixed across the Mnu sets


class Model:
    """amplitude parameter amp = A_s / A_s,fid (amp = 1 is the truth for every set)"""
    def __init__(self):
        self.cache = {}

    def lin(self, amp, mnu):
        key = (round(amp, 6), round(mnu, 6))
        if key in self.cache:
            return self.cache[key]
        h = FIDc["h"]; c = Class()
        p = {"output": "mPk", "non linear": "PT", "IR resummation": "Yes", "Bias tracers": "Yes", "RSD": "Yes", "AP": "No",
             "cb": "Yes", "h": h, "omega_b": FIDc["Ob"] * h ** 2, "n_s": FIDc["ns"], "A_s": amp * AS_FID, "z_pk": 0.0, "P_k_max_h/Mpc": 1.0}
        if mnu > 0:
            p.update({"N_ur": 0.00641, "N_ncdm": 1, "deg_ncdm": 3, "m_ncdm": mnu / 3,
                      "omega_cdm": (FIDc["Om"] - FIDc["Ob"]) * h ** 2 - mnu / 93.14})
        else:
            p.update({"omega_cdm": (FIDc["Om"] - FIDc["Ob"]) * h ** 2})
        c.set(p); c.compute()
        k = kall * h; c.initialize_output(k, 0.0, len(k))
        self.cache[key] = c
        return c

    AG = np.array([0.94, 0.97, 1.0, 1.03, 1.06])                   # amplitude grid; polynomial interpolation in amp

    def __call__(self, nuis, s8=1.0, mnu=0.0):
        if abs(s8 - 1.0) < 1e-12:
            return self.at(nuis, 1.0, mnu)
        vals = np.array([self.at(nuis, a, mnu) for a in self.AG])
        w = np.array([np.prod([(s8 - b) / (a - b) for b in self.AG if b != a]) for a in self.AG])
        return w @ vals

    def at(self, nuis, s8, mnu):
        b1, b2, bG2, bG3, cs0, cs2, Psh, a0, b4 = nuis; h = FIDc["h"]; c = self.lin(s8, mnu)
        P0 = c.pk_gg_l0(b1, b2, bG2, bG3, cs0, 0.0, 0.0, 0.0, b4) * h ** 3 + Psh + a0 * kall ** 2
        P2 = c.pk_gg_l2(b1, b2, bG2, bG3, cs2, 0.0, b4) * h ** 3
        return np.r_[P0, P2]


M = Model()
x0 = np.array([2.7, 0.0, -0.3, 0.3, 0.0, 0.0, 6000.0, 0.0, 0.0])
KM = [0.10, 0.15, 0.20, 0.25, 0.30]; NB = [1, 10, 100, 1000]
out = {}
for cname, mtrue in SETS.items():
    s8t = 1.0                                                      # amp truth
    for km in KM:
        sel = np.r_[kall <= km, kall <= km]; d = DATA[cname][sel]; Ck = C1[np.ix_(sel, sel)]; Pk = np.linalg.inv(Ck)
        row = {"n_data": int(sel.sum())}
        for N in NB:
            L = np.linalg.cholesky(Pk * N)
            f = lambda x: L.T @ (M(x, s8t, mtrue)[sel] - d)
            r = optimize.least_squares(f, x0, x_scale="jac", max_nfev=3000)
            chi2 = float((r.fun ** 2).sum()); dof = int(sel.sum() - len(x0))
            row[f"fixed_cosmo_N{N}"] = {"chi2": chi2, "dof": dof, "p": float(ss.chi2.sf(chi2, dof)), "nuis": r.x.round(4).tolist()}
            # free sigma8 (+ Mnu for ZA sets with Mnu > 0 not attempted: Mnu kept fixed; sigma8 shift tested)
            g = lambda y: L.T @ (M(y[:-1], y[-1], mtrue)[sel] - d)
            r2 = optimize.least_squares(g, np.r_[r.x, s8t], x_scale="jac", max_nfev=3000, bounds=(np.r_[np.full(9, -np.inf), 0.94], np.r_[np.full(9, np.inf), 1.06]))
            J = r2.jac; cov = np.linalg.pinv(J.T @ J)
            row[f"free_s8_N{N}"] = {"s8": float(r2.x[-1]), "sigma_s8": float(np.sqrt(cov[-1, -1])),
                                    "shift_over_sigma": float((r2.x[-1] - s8t) / np.sqrt(cov[-1, -1])), "chi2": float((r2.fun ** 2).sum())}
        out[f"{cname}|kmax{km}"] = row
        print(cname, km, " ".join(f"N{N}: p={row[f'fixed_cosmo_N{N}']['p']:.3f} s8shift={row[f'free_s8_N{N}']['shift_over_sigma']:+.2f}" for N in NB), flush=True)
        json.dump(out, open(os.path.join(od, "fit_P.json"), "w"), indent=1)
L = ["### 摂動論(CLASS-PT、1 ループ P0・P2)の当てはめで k_max を決める(自動追記、scripts/pt_fit_P.py)", "",
     "シミュレーションの平均に、真の宇宙論で模型を当てはめ(バイアス・カウンター項・ショット項を自由に)、共分散を 1 Gpc/h の箱 N 個分(C/N)にしたときの χ² の p 値と、振幅 A_s を自由にしたときのずれ(統計誤差の何倍か)。", "",
     "| セット | k_max | p 値 N=1 / 10 / 100 / 1000 | A_s のずれ(σ)N=1 / 10 / 100 / 1000 |", "|---|---|---|---|"]
for key, row in out.items():
    c, km = key.split("|")
    L.append(f"| {c} | {km[4:]} | " + " / ".join(f"{row[f'fixed_cosmo_N{N}']['p']:.3f}" for N in NB) + " | "
             + " / ".join(f"{row[f'free_s8_N{N}']['shift_over_sigma']:+.2f}" for N in NB) + " |")
open(os.path.join(od, "fit_P.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
