"""Fig. A1 -- Fisher forecast of sigma(Mnu) with the noise-robust combined estimator (Coulton & Wandelt 2023).
Only the combined estimator is drawn (user decision 12/07); the other estimators stay in the input json files.

Inputs: runs/fisher_cw_noprior.json and runs/fisher_cw_planckB.json, written by scripts/fisher_cw.py (Coulton &
Wandelt 2023 estimators from the public Quijote P0,P2 / B0 statistics, kmax = 0.5 h/Mpc):
  std500   standard Fisher, derivatives from all 500 realizations per derivative set (one value)
  std_beta standard Fisher from one half (250) of a random 50/50 split   (biased towards small sigma)
  comp     compressed with one half, Fisher from the other half           (biased towards large sigma)
  comb     geometric mean of the two (approximately unbiased)
For the three split estimators: median and 16-84% over 20 random splits (error bars).
Rows: 8 parameters (Om, Ob, h, ns, s8, Mnu + halo nuisance Mmin, b1 marginalised, as Hahn+2020) and 6 cosmological
parameters (nuisance fixed, as in our NLE). Columns: no prior / setup-B Planck prior (6x6 incl. Mnu).
Numbers: figures/figA1_fisher_noise.csv
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S

PROBES = [("P0+P2", "P"), ("B0", "B"), ("P0+P2+B0", "P+B")]
EST = [("comb", "combined estimator (noise-robust)", S.BLUE, "o")]   # only the combined estimator is shown (user, 12/07)
PAR = ["8 params (Mmin,b1 marginalized)", "6 cosmo (nuisance fixed)"]
S.use()
fig, axs = plt.subplots(2, 2, figsize=(S.TWO * 0.8, 3.6), sharex=True)
tab = []
for j, (fn, pl) in enumerate([("fisher_cw_noprior.json", "no prior"), ("fisher_cw_planckB.json", "Planck prior")]):
    d = json.load(open(os.path.join(S.RUNS, fn)))
    for i, par in enumerate(PAR):
        ax = axs[i, j]
        for k, (e, lab, colr, mk) in enumerate(EST):
            for p, (probe, pn) in enumerate(PROBES):
                lo, med, hi = d[probe][f"{par} | {pl} | {e}"][0]
                ax.errorbar(p, med, yerr=[[med - lo], [hi - med]], fmt=mk, color=colr, ms=4,
                            lw=1, capsize=0, label=lab if p == 0 else None)
                tab.append([pl, par, pn, e, lo, med, hi])
        ax.set_yscale("log")
        ax.set_title(f"{'8 parameters (nuisance marg.)' if i == 0 else '6 cosmological parameters'}, {pl}")
for ax in axs[:, 0]:
    ax.set_ylabel(r"marginalised $\sigma(M_\nu)$ [eV]")
for ax in axs[1]:
    ax.set_xticks(range(3)); ax.set_xticklabels([pn for _, pn in PROBES])
fig.tight_layout()
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.04))
S.save(fig, "figA1_fisher_noise", tab, ["prior", "parameters", "probe", "estimator", "p16", "median", "p84"])
