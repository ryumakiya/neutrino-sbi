"""Fig. 3 -- sigma(Mnu) under setup B for each true Mnu: P, B, P+B panels.

Inputs (read only; produced by the commits that ran them, see docs/worklog.md 11/27-11/28):
  runs/nle/<tag>/resampled_B_stretch*_<set>.npz      NLE, emcee stretch 32x6000, 100 realizations (300-399, z axis)
  runs/nle/<tag>/gauss_mlp{,_covza,_covinterp}_B_<set>.npz   Gaussian likelihood on the same summaries t
  runs/fisher_cw_planckB.json                        Fisher with the setup-B Planck prior, 6 cosmological parameters,
                                                     standard estimator with all 500 derivative sims ("std500") and
                                                     the Coulton & Wandelt combined estimator ("comb", median of 20 splits)
Draws: NLE per-realization posterior std of Mnu as box plots (box 25-75%, whiskers 5-95%, line = median);
Gaussian variants as median with 16-84% bars; Fisher as horizontal lines.
Numbers: figures/fig03_sigma_mnu.csv (median and 16/84% of sigma(Mnu) for every series and set; Fisher values).
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

S.use()
fig, axs = plt.subplots(1, 3, figsize=(S.TWO, 2.4), sharey=True)
tab = []
for ax, (st, name) in zip(axs, S.STATS):
    for k, (lk, lab, colr, mk) in enumerate(S.LIKE):
        for i, (c, m) in enumerate(S.SETS):
            sd = np.array([r["std"] for r in S.load_rows(S.rows_file(st, lk, c))])
            q16, q50, q84 = np.percentile(sd, [16, 50, 84])
            tab.append([name, lk, m, len(sd), round(q50, 4), round(q16, 4), round(q84, 4)])
            x = i + (k - 1.5) * 0.18
            if lk == "nle":
                ax.boxplot(sd, positions=[x], widths=0.14, whis=(5, 95), showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor="white", edgecolor=colr, lw=1), medianprops=dict(color=colr, lw=1.5),
                           whiskerprops=dict(color=colr, lw=1), capprops=dict(color=colr, lw=1))
                if i == 0:
                    ax.plot([], [], color=colr, lw=1.5, label=lab + " (box: 25-75%, whiskers: 5-95%)")
            else:
                ax.errorbar(x, q50, yerr=[[q50 - q16], [q84 - q50]], fmt=mk, color=colr, mfc="white" if k == 2 else colr,
                            ms=4, lw=1, capsize=0, label=lab if i == 0 else None)
    for est, ls in [("std500", "--"), ("comb", ":")]:
        v = S.fisher(S.FISHER_PROBE[st], est)[1]
        ax.axhline(v, color=S.INK2, ls=ls, lw=1, label={"std500": "Fisher, standard (500 sims)",
                                                       "comb": "Fisher, combined estimator"}[est])
        tab.append([name, "fisher_" + est, "", "", v, "", ""])
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{m:g}" for _, m in S.SETS])
    ax.set_xlabel(r"true $M_\nu$ [eV]"); ax.set_title(name)
axs[0].set_ylabel(r"$\sigma(M_\nu)$ [eV]  (setup B)")
axs[0].set_ylim(0, None)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
S.save(fig, "fig03_sigma_mnu", tab, ["stat", "series", "true_Mnu", "n", "sigma_median", "sigma_p16", "sigma_p84"])
