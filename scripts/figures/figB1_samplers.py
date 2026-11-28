"""Fig. B1 -- sampler comparison on long chains (P+B, setup B, Mnu_p realizations 300 and 301): emcee DE moves
(64 walkers x 20000 steps), emcee stretch (32 x 60000) and Metropolis (GaussianMove, 32 x 40000, proposal covariance
from a DE pilot, acceptance ~0.27). N/tau > 500 for all three.

Two modes, chosen automatically:
 * samples mode (when runs/nle/<P+B tag>/chains_B_long{Gauss,ST,DE}2_Mnu_p.npz exist; scripts/long_chain_samples.sh):
   left = marginal Mnu posterior (histogram of the post-burn-in samples, thinned by 5), right = the lower tail
   (Mnu < 2.5% point of the Metropolis chain x 2, density on a zoomed axis). The 2.5% point of each sampler is
   marked with its Monte Carlo error: the chain is cut into 10 consecutive blocks in step (all walkers pooled per
   block), the 2.5% point is computed per block, and the error is std(blocks) / sqrt(10).
 * quantile mode (fallback; the first long runs saved only quantiles): bars at 2.5/16/50/84/97.5 %, from
   resampled_B_long{Gauss,ST,DE}_Mnu_p.npz.
Numbers: figures/figB1_samplers.csv (quantiles, std, N/tau, and in samples mode the 2.5% point and its MC error).
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S

run = os.path.join(S.RUNS, "nle", S.TAG["pkbk"])
SAMP = [("longGauss", "Metropolis", S.BLUE, "-"), ("longST", "stretch", S.ORANGE, "--"), ("longDE", "DE", S.AQUA, ":")]
have = all(os.path.exists(os.path.join(run, f"chains_B_{s}2_Mnu_p.npz")) for s, *_ in SAMP)
S.use()
tab = []


def q25_block_err(ch, nb=10):
    """2.5% point of a [step, walker] chain and its Monte Carlo error from nb consecutive blocks in step"""
    blocks = np.array_split(ch, nb, axis=0)
    qb = np.array([np.quantile(b.ravel(), 0.025) for b in blocks])
    return float(np.quantile(ch.ravel(), 0.025)), float(qb.std(ddof=1) / np.sqrt(nb))


fig, axs = plt.subplots(2, 2, figsize=(S.TWO * 0.8, 3.0))
for i in range(2):
    if have:
        ref = None
        for k, (sfx, lab, colr, ls) in enumerate(SAMP):
            ch = np.load(os.path.join(run, f"chains_B_{sfx}2_Mnu_p.npz"))["mnu"][i]       # [step, walker]
            x = ch.ravel(); q = np.quantile(x, [0.025, 0.16, 0.5, 0.84, 0.975])
            q25, e25 = q25_block_err(ch)
            ref = q25 if ref is None else ref
            bins = np.linspace(0, x.max(), 80)
            axs[i, 0].hist(x, bins=bins, density=True, histtype="step", color=colr, ls=ls, lw=1.2, label=lab)
            tb = np.linspace(0, 2 * ref, 25)
            axs[i, 1].hist(x[x < 2 * ref], bins=tb, density=False, weights=np.full((x < 2 * ref).sum(), 1 / len(x)),
                           histtype="step", color=colr, ls=ls, lw=1.2)
            axs[i, 1].errorbar(q25, 0.0, xerr=e25, fmt="|", color=colr, ms=10, mew=1.5, capsize=3)
            tab.append([300 + i, lab, "samples"] + [round(v, 4) for v in q] + [round(float(x.std()), 4), round(q25, 5),
                                                                              round(e25, 5), ch.shape[0], ch.shape[1]])
        axs[i, 1].set_xlim(0, 2 * ref); axs[i, 1].set_ylim(bottom=-0.002)
        axs[i, 1].set_ylabel("fraction per bin")
        axs[i, 0].set_ylabel(f"realization {300 + i}\nposterior density")
        axs[i, 0].axvline(0.1, color=S.INK2, lw=0.8, ls="--")
    else:
        for k, (sfx, lab, colr, ls) in enumerate(SAMP):
            r = S.load_rows(os.path.join(run, f"resampled_B_{sfx}_Mnu_p.npz"))[i]
            q = r["q"]
            tab.append([300 + i, lab, "quantiles"] + [round(v, 4) for v in q] + [round(r["std"], 4), "", "", "", ""])
            axs[i, 0].plot([q[0], q[4]], [k, k], color=colr, lw=1.2, solid_capstyle="butt")
            axs[i, 0].plot([q[1], q[3]], [k, k], color=colr, lw=5, solid_capstyle="butt")
            axs[i, 0].plot([q[2]], [k], "|", color=S.INK, ms=9, mew=1.2)
            axs[i, 1].plot([q[0]], [k], "o", color=colr, ms=5)
        for ax in axs[i]:
            ax.set_yticks(range(3)); ax.set_yticklabels([s[1] for s in SAMP]); ax.set_ylim(-0.6, 2.6)
        lo_ = min(t[3] for t in tab[-3:]); hi_ = max(t[3] for t in tab[-3:]); pad = 0.6 * (hi_ - lo_)
        axs[i, 1].set_xlim(lo_ - pad, hi_ + pad)
        axs[i, 0].set_ylabel(f"realization {300 + i}")
        axs[i, 0].axvline(0.1, color=S.INK2, lw=0.8, ls="--")
axs[0, 0].set_title(r"$M_\nu$ posterior (true 0.1 eV, dashed)")
axs[0, 1].set_title("lower tail; bars: 2.5% point $\\pm$ MC error" if have else "lower tail: 2.5% point (zoomed)")
if have:
    axs[0, 0].legend(loc="upper right")
for ax in axs[1]:
    ax.set_xlabel(r"$M_\nu$ [eV]")
fig.tight_layout()
S.save(fig, "figB1_samplers", tab, ["realization", "sampler", "mode", "q2.5", "q16", "q50", "q84", "q97.5", "std",
                                    "q2.5_samples", "q2.5_mc_error", "n_steps_saved", "n_walkers"])
