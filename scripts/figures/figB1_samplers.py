"""Fig. B1 -- sampler comparison on long chains (P+B, setup B, Mnu_p realizations 300 and 301): emcee DE moves
(64 walkers x 20000 steps), emcee stretch (32 x 60000) and Metropolis (GaussianMove, 32 x 40000, proposal covariance
from a DE pilot, acceptance 0.27). N/tau > 500 for all three.

Only posterior quantiles were saved for these runs (not the samples), so the marginal Mnu posterior is shown through
its 2.5 / 16 / 50 / 84 / 97.5 % quantiles: thin bar 2.5-97.5 %, thick bar 16-84 %, tick = median. Right column:
the 2.5 % point alone on a zoomed axis (the lower tail, near the Mnu = 0 prior edge, where DE was found to
cut the tail).
Inputs: runs/nle/pkbk_mlp_wfixed_local300_asinh_planck/resampled_B_long{DE,ST,Gauss}_Mnu_p.npz (field "q", "std").
Numbers: figures/figB1_samplers.csv
"""
import os

import matplotlib.pyplot as plt

import style as S

run = os.path.join(S.RUNS, "nle", S.TAG["pkbk"])
SAMP = [("longGauss", "Metropolis", S.BLUE), ("longST", "stretch", S.ORANGE), ("longDE", "DE", S.AQUA)]
S.use()
fig, axs = plt.subplots(2, 2, figsize=(S.TWO * 0.8, 2.8), sharey=True)
tab = []
for i in range(2):
    for k, (sfx, lab, colr) in enumerate(SAMP):
        r = S.load_rows(os.path.join(run, f"resampled_B_{sfx}_Mnu_p.npz"))[i]
        q = r["q"]
        tab.append([300 + i, lab] + [round(v, 4) for v in q] + [round(r["std"], 4), round(r["n_over_tau"], 0)])
        ax = axs[i, 0]
        ax.plot([q[0], q[4]], [k, k], color=colr, lw=1.2, solid_capstyle="butt")
        ax.plot([q[1], q[3]], [k, k], color=colr, lw=5, solid_capstyle="butt")
        ax.plot([q[2]], [k], "|", color=S.INK, ms=9, mew=1.2)
        axs[i, 1].plot([q[0]], [k], "o", color=colr, ms=5, label="2.5% point" if k == 0 else None)
    axs[i, 0].axvline(0.1, color=S.INK2, lw=0.8, ls="--")
    axs[i, 0].set_ylabel(f"realization {300 + i}")
    lo_ = min(t[2] for t in tab[-3:]); hi_ = max(t[2] for t in tab[-3:]); pad = 0.6 * (hi_ - lo_)
    axs[i, 1].set_xlim(lo_ - pad, hi_ + pad)
    for ax in axs[i]:
        ax.set_yticks(range(3)); ax.set_yticklabels([s[1] for s in SAMP]); ax.set_ylim(-0.6, 2.6)
axs[0, 0].set_title(r"$M_\nu$ posterior quantiles (true 0.1 eV, dashed)")
axs[0, 1].set_title("lower tail: 2.5% point (zoomed)")
for ax in axs[1]:
    ax.set_xlabel(r"$M_\nu$ [eV]")
fig.tight_layout()
S.save(fig, "figB1_samplers", tab, ["realization", "sampler", "q2.5", "q16", "q50", "q84", "q97.5", "std", "N_over_tau"])
