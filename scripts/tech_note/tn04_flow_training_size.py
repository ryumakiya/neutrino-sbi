"""Tech note Fig. 4 -- can a normalizing flow learn the skew of the MLP-compressed summaries? (fiducial 2LPT)
Input: figures/flow2lpt_{pkbk,bk}.json: flows (MAF, NSF) and a Gaussian fitted to N = 1,000 / 3,000 / 12,000 sims of a
single cosmology; skewness of the most-skewed component in samples from each model vs held-out sims, and the
classifier two-sample test accuracy (0.5 = indistinguishable from held-out sims).
"""
import matplotlib.pyplot as plt
import numpy as np

from _common import S, load

S.use()
N = [1000, 3000, 12000]
fig, axs = plt.subplots(1, 2, figsize=(S.TWO, 2.3))
for st, ls in (("pkbk", "-"), ("bk", "--")):
    d = load(f"flow2lpt_{st}.json"); j = int(np.argmax(np.abs(d["test_sims"]["skew"])))
    name = dict(S.STATS)[st]
    axs[0].axhline(abs(d["test_sims"]["skew"][j]), color=S.INK2, ls=ls, lw=0.8)
    for m, col in (("gauss", S.ORANGE), ("maf", S.BLUE), ("nsf", S.AQUA)):
        axs[0].plot(N, [abs(d[f"{m}_{n}"]["skew"][j]) for n in N], ls, marker="o", color=col, label=f"{m.upper()} ({name})")
        axs[1].plot(N, [d[f"{m}_{n}"]["c2st_acc"] for n in N], ls, marker="o", color=col, label=f"{m.upper()} ({name})")
axs[0].set_ylabel("|skew| of most-skewed component"); axs[0].set_ylim(0, 0.75); axs[0].text(1100, 0.66, "simulations (P+B solid, B dashed)", color=S.INK2, fontsize=7)
axs[1].set_ylabel("classifier accuracy (model vs sims)"); axs[1].axhline(0.5, color=S.INK2, lw=0.6)
for ax in axs:
    ax.set_xscale("log"); ax.set_xlabel("training simulations (one cosmology)")
axs[1].legend(ncol=2, fontsize=6)
S.save(fig, "tn04_flow_training_size")
