"""Fig. 7 -- realization-by-realization comparison of NLE and the Gaussian likelihood (setup B): posterior std of
Mnu (top) and posterior mean of Mnu (bottom), for P, B, P+B. Each point is one test realization (300-399, z axis;
the same summaries t and the same walker seeds for both likelihoods). Colour = true Mnu (sequential blue ramp).

Usage: python fig07_nle_vs_gauss.py [gauss_interp | gauss_za | gauss_fid]   (default gauss_interp)
Inputs: runs/nle/<tag>/resampled_B_stretch*_<set>.npz (NLE) and gauss_mlp*_B_<set>.npz (Gaussian), fields std, mean.
Numbers: figures/fig07_nle_vs_<variant>.csv (one row per realization), plus the median ratio sigma_G / sigma_NLE
and the rms difference of the means per panel printed into the csv's last rows.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

import style as S

var = sys.argv[1] if len(sys.argv) > 1 else "gauss_interp"
vlab = {l: lab for l, lab, _, _ in S.LIKE}[var]
SEQ = ["#9ec5f4", "#5598e7", "#256abf", "#0d366b"]          # blue ramp steps 200 / 350 / 500 / 700
S.use()
fig, axs = plt.subplots(2, 3, figsize=(S.TWO, 4.4))
tab = []
for j, (st, name) in enumerate(S.STATS):
    allx, ally, allmx, allmy = [], [], [], []
    for i, (c, m) in enumerate(S.SETS):
        a = S.load_rows(S.rows_file(st, "nle", c)); b = S.load_rows(S.rows_file(st, var, c))
        sx, sy = np.array([r["std"] for r in a]), np.array([r["std"] for r in b])
        mx, my = np.array([r["mean"] for r in a]), np.array([r["mean"] for r in b])
        axs[0, j].plot(sx, sy, "o", ms=2.5, color=SEQ[i], mew=0, label=f"{m:g} eV")
        axs[1, j].plot(mx, my, "o", ms=2.5, color=SEQ[i], mew=0)
        tab += [[name, m, k, round(sx[k], 5), round(sy[k], 5), round(mx[k], 5), round(my[k], 5)] for k in range(len(sx))]
        allx += list(sx); ally += list(sy); allmx += list(mx); allmy += list(my)
    allx, ally, allmx, allmy = map(np.array, (allx, ally, allmx, allmy))
    tab.append([name, "all", "median sigma_G/sigma_NLE", round(float(np.median(ally / allx)), 4), "", "rms(mean_G-mean_NLE)",
                round(float(np.sqrt(np.mean((allmy - allmx) ** 2))), 5)])
    for row, (u, v) in enumerate(((allx, ally), (allmx, allmy))):
        ax = axs[row, j]; lo, hi = min(u.min(), v.min()), max(u.max(), v.max())
        ax.plot([lo, hi], [lo, hi], color=S.INK2, lw=0.8, zorder=0); ax.set_aspect("equal")
    axs[0, j].set_title(name)
    axs[0, j].set_xlabel(r"NLE $\sigma(M_\nu)$ [eV]"); axs[1, j].set_xlabel(r"NLE mean $M_\nu$ [eV]")
axs[0, 0].set_ylabel(r"Gaussian $\sigma(M_\nu)$ [eV]"); axs[1, 0].set_ylabel(r"Gaussian mean $M_\nu$ [eV]")
axs[0, 0].legend(title=r"true $M_\nu$", loc="lower right", handletextpad=0.2)
fig.suptitle(f"NLE vs {vlab}  (setup B)", y=1.0)
fig.tight_layout()
S.save(fig, f"fig07_nle_vs_{var}", tab, ["stat", "true_Mnu", "realization_index", "sigma_NLE", "sigma_gauss",
                                          "mean_NLE", "mean_gauss"])
