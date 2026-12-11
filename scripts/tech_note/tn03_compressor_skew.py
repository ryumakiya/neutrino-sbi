"""Tech note Fig. 3 -- skewness created by the compression (fiducial 2LPT, 15,000 sims, k_max = 0.5).
Input: figures/compressor_skew_{pk,bk,pkbk}.json: max |skew| over the compressed components for the nonlinear
MLP compressor, MOPED (linear, score), PCA (linear) -- raw data vector (no asinh).
Reference: the uncompressed data vector itself has median |skew| 0.02-0.03 per bin (Fig. 1).
"""
import matplotlib.pyplot as plt
import numpy as np

from _common import S, load

S.use()
meth = [("i_prod_mlp", "MLP (nonlinear)", S.RED), ("ii_moped_raw", "MOPED (linear)", S.BLUE), ("iii_pca_raw", "PCA (linear)", S.AQUA)]
fig, ax = plt.subplots(figsize=(S.COL, 2.3))
for j, (st, name) in enumerate(S.STATS):
    d = load(f"compressor_skew_{st}.json")
    for i, (m, lab, col) in enumerate(meth):
        sk = np.abs(np.asarray(d[m]["skew"])); se = np.asarray(d[m]["skew_se"])
        x = j + (i - 1) * 0.25
        ax.bar(x, sk.max(), 0.22, color=col, label=lab if j == 0 else None)
        ax.errorbar(x, sk.max(), yerr=se[np.argmax(sk)], color=S.INK, lw=0.8, capsize=1.5)
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in S.STATS])
ax.set_ylabel("max |skew| of compressed summaries"); ax.legend(loc="upper left")
S.save(fig, "tn03_compressor_skew")
