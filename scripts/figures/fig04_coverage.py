"""Fig. 4 (the coverage of Table 4 as a figure) -- empirical 68% / 95% coverage of the equal-tailed Mnu interval,
setup B, for NLE and the three Gaussian-likelihood variants, per true Mnu (0.1, 0.2, 0.4 eV; 0 eV has no interval
test because the truth sits on the prior edge).

Inputs: the same per-realization rows as fig03 (runs/nle/<tag>/resampled_B_stretch*_<set>.npz and
gauss_mlp{,_covza,_covinterp}_B_<set>.npz), field "rank" = fraction of posterior samples below the true Mnu;
covered at 68% if 0.16 <= rank <= 0.84, at 95% if 0.025 <= rank <= 0.975.
Grey band: nominal level +- 1 binomial standard deviation for 100 realizations, sqrt(p(1-p)/100).
Numbers: figures/fig04_coverage.csv
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

S.use()
fig, axs = plt.subplots(2, 3, figsize=(S.TWO, 3.6), sharex=True, sharey="row")
tab = []
sets = S.SETS[1:]
for j, (st, name) in enumerate(S.STATS):
    for k, (lk, lab, colr, mk) in enumerate(S.LIKE):
        c68, c95, n = [], [], []
        for c, m in sets:
            rows = S.load_rows(S.rows_file(st, lk, c))
            a, b = S.coverage(rows, m); c68.append(a); c95.append(b); n.append(len(rows))
            tab.append([name, lk, m, len(rows), a, b])
        x = np.arange(3) + (k - 1.5) * 0.12
        for row, cv in ((0, c68), (1, c95)):
            axs[row, j].plot(x, cv, mk, color=colr, mfc="white" if k == 2 else colr, ms=4.5, label=lab)
    for row, p in ((0, 0.68), (1, 0.95)):
        ax = axs[row, j]; e = np.sqrt(p * (1 - p) / 100)
        ax.axhspan(p - e, p + e, color=S.GRID, alpha=0.6, lw=0, zorder=0); ax.axhline(p, color=S.INK2, lw=0.8, zorder=1)
        ax.set_ylim((0.5, 1.02) if row == 0 else (0.85, 1.01))
        if j == 0:
            ax.set_ylabel(f"{int(p*100)}% coverage")
    axs[0, j].set_title(name)
    axs[1, j].set_xticks(range(3)); axs[1, j].set_xticklabels([f"{m:g}" for _, m in sets])
    axs[1, j].set_xlabel(r"true $M_\nu$ [eV]")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05))
S.save(fig, "fig04_coverage", tab, ["stat", "series", "true_Mnu", "n", "coverage68", "coverage95"])
