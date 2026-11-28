"""Fig. 8 -- P+B, setup B: sigma(Mnu) and 68% coverage for different compressors / training-set sizes, NLE on top.
Series appear automatically once their runs exist:
  MLP (main, 2000 nwLH)            runs/nle/pkbk_mlp_wfixed_local300_asinh_planck/resampled_B_stretch_<set>.npz
  MOPED                            runs/nle/pkbk_moped_wfixed_local300_asinh_planck/...
  MLP, 1000 / 500 nwLH (item d)    runs/nle/pkbk_mlp_wfixed_local300_asinh_planck_nw{1000,500}/...  (Mnu>0 sets only)
  VMIM, IMNN (item f)              runs/nle/pkbk_{vmim,imnn}_wfixed_local300_asinh_planck/...
All: emcee stretch 32x6000, the same 100 test realizations (300-399, z axis). Left: median of per-realization
posterior std of Mnu with 16-84% bars. Right: 68% coverage, grey band = 0.68 +- 1 binomial sd for 100 sims.
Numbers: figures/fig08_compressors.csv
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S

SER = [("pkbk_mlp_wfixed_local300_asinh_planck", "MLP (main, 2000 nwLH)", S.BLUE, "o"),
       ("pkbk_mlp_wfixed_local300_asinh_planck_nw1000", "MLP, 1000 nwLH", S.VIOLET, "v"),
       ("pkbk_mlp_wfixed_local300_asinh_planck_nw500", "MLP, 500 nwLH", S.MAGENTA, "<"),
       ("pkbk_moped_wfixed_local300_asinh_planck", "MOPED", S.ORANGE, "s"),
       ("pkbk_vmim_wfixed_local300_asinh_planck", "VMIM", S.AQUA, "^"),
       ("pkbk_imnn_wfixed_local300_asinh_planck", "IMNN", S.YELLOW, "D")]
S.use()
fig, axs = plt.subplots(1, 2, figsize=(S.TWO * 0.8, 2.5))
tab = []
k = 0
for tag, lab, colr, mk in SER:
    xs, med, lo, hi, cov, got = [], [], [], [], [], False
    for i, (c, m) in enumerate(S.SETS):
        f = os.path.join(S.RUNS, "nle", tag, f"resampled_B_stretch_{c}.npz")
        if not os.path.exists(f):
            continue
        rows = S.load_rows(f); sd = np.array([r["std"] for r in rows]); got = True
        q16, q50, q84 = np.percentile(sd, [16, 50, 84])
        c68, c95 = S.coverage(rows, m) if m > 0 else (np.nan, np.nan)
        xs.append(i); med.append(q50); lo.append(q50 - q16); hi.append(q84 - q50); cov.append(c68)
        tab.append([lab, m, len(rows), round(q50, 4), round(q16, 4), round(q84, 4), c68, c95])
    if not got:
        continue
    x = np.array(xs) + (k - 2) * 0.1; k += 1
    axs[0].errorbar(x, med, yerr=[lo, hi], fmt=mk, color=colr, ms=4, lw=1, capsize=0, label=lab)
    axs[1].plot(x, cov, mk, color=colr, ms=4.5, label=lab)
e = np.sqrt(0.68 * 0.32 / 100)
axs[1].axhspan(0.68 - e, 0.68 + e, color=S.GRID, alpha=0.6, lw=0, zorder=0); axs[1].axhline(0.68, color=S.INK2, lw=0.8)
axs[1].set_ylim(0.5, 1.02); axs[0].set_ylim(0, None)
for ax in axs:
    ax.set_xlim(-0.5, 3.5)
axs[0].set_ylabel(r"$\sigma(M_\nu)$ [eV]"); axs[1].set_ylabel("68% coverage")
for ax in axs:
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{m:g}" for _, m in S.SETS]); ax.set_xlabel(r"true $M_\nu$ [eV]")
axs[0].legend(loc="lower right")
fig.suptitle("P+B, setup B: compressors and training-set size", y=1.0)
fig.tight_layout()
S.save(fig, "fig08_compressors", tab, ["series", "true_Mnu", "n", "sigma_median", "sigma_p16", "sigma_p84",
                                       "coverage68", "coverage95"])
