"""Fig. 5 -- how the covariance of the compressed summaries t changes with Mnu (why a fixed-covariance Gaussian
likelihood under-covers for B).

Inputs: runs/nle/<tag>/diag_gauss_vs_nle.json, written by scripts/diag_gauss_vs_nle.py (commit c0ff8ce) from the
near-fiducial ZA sets, realizations 300-499 (z axis; never used in training).
Left: variance of t along the Mnu-information direction g = C_fid^-1 dmu/dMnu (normalised), set covariance / fiducial
(2LPT, 15000 sims) covariance ("var_ratio_mnu_direction").
Right: mean Mahalanobis distance of t with the fiducial covariance ("mahal_fidC.mean"); 7 expected if the fiducial
covariance were right (7 summaries).
Error bars: approximate 1-sigma sampling error for 200 realizations, ratio * sqrt(2/199) (left) and sqrt(2*7/200) (right).
Numbers: figures/fig05_cov_mnu.csv
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S

S.use()
fig, axs = plt.subplots(1, 2, figsize=(S.TWO * 0.75, 2.3))
tab = []
cols = {"pk": (S.BLUE, "o"), "bk": (S.ORANGE, "s"), "pkbk": (S.AQUA, "^")}
for st, name in S.STATS:
    d = json.load(open(os.path.join(S.RUNS, "nle", S.TAG[st], "diag_gauss_vs_nle.json")))
    m = np.array([mv for _, mv in S.SETS])
    r = np.array([d[c]["var_ratio_mnu_direction"] for c, _ in S.SETS])
    q = np.array([d[c]["mahal_fidC"]["mean"] for c, _ in S.SETS])
    colr, mk = cols[st]
    axs[0].errorbar(m, r, yerr=r * np.sqrt(2 / 199), fmt=mk + "-", color=colr, mfc="white" if st == "pkbk" else colr,
                    capsize=0, lw=1, label=name)
    axs[1].errorbar(m, q, yerr=np.sqrt(2 * 7 / 200), fmt=mk + "-", color=colr, mfc="white" if st == "pkbk" else colr,
                    capsize=0, lw=1, label=name)
    tab += [[name, mv, rv, qv] for mv, rv, qv in zip(m, r, q)]
axs[0].axhline(1, color=S.INK2, lw=0.8); axs[1].axhline(7, color=S.INK2, lw=0.8)
axs[0].set_ylabel(r"var. along $M_\nu$ direction / fiducial")
axs[1].set_ylabel("mean Mahalanobis distance\n(fiducial covariance)")
for ax in axs:
    ax.set_xlabel(r"true $M_\nu$ [eV]"); ax.set_xticks([0, 0.1, 0.2, 0.4])
axs[0].legend(loc="upper left")
fig.tight_layout()
S.save(fig, "fig05_cov_mnu", tab, ["stat", "true_Mnu", "var_ratio_mnu_direction", "mahalanobis_mean_fidC"])
