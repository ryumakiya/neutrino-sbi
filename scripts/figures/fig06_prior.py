"""Fig. 6 -- dependence on the prior: median posterior sigma(Mnu) of the NLE (MSE-regression compressor, the paper
runs) for P, B, P+B under the three priors: setup B (Planck 2018 incl. its Mnu information, centred on the truth),
setup A (Planck on the five LCDM parameters only) and no prior (nwLH box only). 100 test realizations per set.
Inputs: runs/nle/<tag>/resampled_{B_stretch*,A_stretch,none_mix}_<set>.npz (emcee stretch for B and A, mixed DE+stretch
for no prior; chains extended to N/tau >= 50 for A and no prior). Horizontal line: Planck alone, sigma(Mnu) = 0.077 eV
(setup B prior), and the flat-prior standard deviation 0.29 eV.
Numbers: figures/fig06_prior.csv
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

S.use()
fig, axs = plt.subplots(1, 3, figsize=(S.TWO, 2.4), sharey=True)
PR = [("B", "setup B (Planck incl. Mnu)", "-", "o"), ("A", "setup A (Planck LCDM only)", "--", "s"), ("none", "no prior", ":", "^")]
cols = {"pk": S.BLUE, "bk": S.ORANGE, "pkbk": S.AQUA}
tab = []
for ax, (pr, lab, ls, mk) in zip(axs, PR):
    for st, name in S.STATS:
        y = []
        for c, m in S.SETS:
            sd = np.array([r["std"] for r in S.load_rows(S.rows_file(st, "nle", c, prior=pr))])
            y.append(np.median(sd)); tab.append([pr, name, m, round(float(np.median(sd)), 4)])
        ax.plot([m for _, m in S.SETS], y, ls="-", marker={"pk": "o", "bk": "s", "pkbk": "^"}[st], color=cols[st],
                mfc="white" if st == "pkbk" else cols[st], label=name)
    ax.axhline(0.077, color=S.INK2, lw=0.8, ls="--"); ax.axhline(0.286, color=S.INK2, lw=0.8, ls=":")
    ax.set_title(lab); ax.set_xlabel(r"true $M_\nu$ [eV]"); ax.set_xticks([0, 0.1, 0.2, 0.4]); ax.set_yscale("log")
axs[0].set_ylabel(r"median $\sigma(M_\nu)$ [eV]")
axs[0].text(0.41, 0.080, "Planck alone", ha="right", fontsize=6, color=S.INK2)
axs[0].text(0.41, 0.30, "flat prior", ha="right", fontsize=6, color=S.INK2)
axs[1].legend(loc="lower right")
fig.tight_layout()
S.save(fig, "fig06_prior", tab, ["prior", "stat", "true_Mnu", "sigma_median"])
