"""Figs. 1/2 -- calibration on the held-out nwLH simulations without Planck (item b): SBC rank histograms per
parameter (top), TARP expected-coverage curve and HPD coverage curves (bottom). Draws every data combination whose
run has finished (P+B first; B and P are added automatically when runs/nle/<tag>/sbc_tarp.json exists).

Inputs: runs/nle/<tag>/sbc_tarp.json and sbc_tarp_rows.npz, written by scripts/sbc_tarp_nle.py (200 held-out nwLH sims,
box prior, 7 parameters free, emcee mixed DE+stretch moves, chains extended to N/tau >= 50; 1000 draws per sim).
Top: rank = fraction of posterior draws below the truth, 10 bins; grey band = 20 +- 2 sqrt(200 * 0.1 * 0.9) (uniform
ranks, 95% range per bin). Bottom left: TARP (sbi.diagnostics.tarp, random references, z-scored parameters).
Bottom middle/right: HPD coverage of the joint 7D region and of the 1D Mnu interval vs credibility level.
Numbers: figures/fig01_sbc_tarp.csv (histogram counts, KS p-values, TARP ATC and KS p, HPD coverage at 68/95%).
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S

NAMES = [r"$\Omega_m$", r"$\Omega_b$", r"$h$", r"$n_s$", r"$\sigma_8$", r"$M_\nu$", r"$w$"]
KEYS = ["Om", "Ob", "h", "ns", "s8", "Mnu", "w"]
COL = {"pk": (S.BLUE, ":"), "bk": (S.ORANGE, "--"), "pkbk": (S.AQUA, "-")}
S.use()
fig = plt.figure(figsize=(S.TWO, 3.6))
gs = fig.add_gridspec(2, 7, height_ratios=[1, 1.25], hspace=0.55, wspace=0.25)
top = [fig.add_subplot(gs[0, k]) for k in range(7)]
bot = [fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:5]), fig.add_subplot(gs[1, 5:7])]
tab = []
done = [(st, n) for st, n in S.STATS if os.path.exists(os.path.join(S.RUNS, "nle", S.TAG[st], "sbc_tarp.json"))]
for st, name in done:
    d = json.load(open(os.path.join(S.RUNS, "nle", S.TAG[st], "sbc_tarp.json")))
    colr, ls = COL[st]; n = d["ntest"]
    for k, key in enumerate(KEYS):
        h = d["sbc"][key]["hist10"]
        top[k].stairs(h, np.linspace(0, 1, 11), color=colr, ls=ls, lw=1.3, baseline=None, label=name)
        tab.append([name, "sbc_hist10_" + key] + h + [round(d["sbc"][key]["ks_p"], 3)])
    bot[0].plot(d["tarp"]["alpha"], d["tarp"]["ecp"], color=colr, ls=ls, label=f"{name} (ATC {d['tarp']['atc']:+.3f})")
    bot[1].plot(d["levels"], d["hpd_joint"]["curve"], color=colr, ls=ls, label=name)
    bot[2].plot(d["levels"], d["hpd_mnu"]["curve"], color=colr, ls=ls, label=name)
    tab.append([name, "tarp_atc_ks_p", round(d["tarp"]["atc"], 4), round(d["tarp"]["ks_p"], 4)])
    tab.append([name, "hpd_joint_cov68_cov95", d["hpd_joint"]["cov68"], d["hpd_joint"]["cov95"]])
    tab.append([name, "hpd_mnu_cov68_cov95", d["hpd_mnu"]["cov68"], d["hpd_mnu"]["cov95"]])
n = 200; e = 2 * np.sqrt(n * 0.1 * 0.9)
for k, ax in enumerate(top):
    ax.axhspan(n / 10 - e, n / 10 + e, color=S.GRID, alpha=0.7, lw=0, zorder=0); ax.axhline(n / 10, color=S.INK2, lw=0.6, zorder=1)
    ax.set_title(NAMES[k]); ax.set_xticks([0, 1]); ax.set_ylim(0, 40)
    ax.set_xlabel("rank", labelpad=0)
    if k:
        ax.set_yticklabels([])
top[0].set_ylabel("sims per bin")
for ax, t in zip(bot, ["TARP (all parameters)", "HPD coverage, joint 7D", r"HPD coverage, $M_\nu$"]):
    ax.plot([0, 1], [0, 1], color=S.INK2, lw=0.8, zorder=0); ax.set_title(t); ax.set_aspect("equal")
    ax.set_xlabel("credibility level"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
bot[0].set_ylabel("expected coverage")
bot[0].legend(loc="lower right")
S.save(fig, "fig01_sbc_tarp", tab, ["stat", "quantity", "values..."])
