"""Tech note Fig. 1 -- per-bin skewness of the full data vector (k_max = 0.5 h/Mpc), fiducial 2LPT, 15,000 sims.
Input: figures/fullvec_nongauss.json (fiducial_2LPT: P0, P2, B0 skew per bin).
Gaussian-field expectation for P0: the bin power is an average of N = Nmodes independent |delta_k|^2 (exponential),
so skew = 2 / sqrt(Nmodes). Nmodes from the Quijote file (Pylians bins already count independent modes).
NOTE: the 'skew_gauss_field' stored in the json used Nmodes/2 (wrong by sqrt 2) and is NOT used here.
Shot noise / halo nonlinearity modify this only slightly at low k (expected 0.55 vs observed 0.59 in the first bin).
"""
import matplotlib.pyplot as plt
import numpy as np

from _common import S, load

S.use()
d = load("fullvec_nongauss.json")["fiducial_2LPT"]
Nm = np.load("/mnt/d_drive/quijote_data/stats/latin_hypercube_nwLH/pkRS_ax2/0.npz")["Nmodes"][:79]
se = np.sqrt(6 / 15000)
fig, axs = plt.subplots(1, 3, figsize=(S.TWO, 2.3), sharey=True)
for ax, key, col in zip(axs, ("P0", "P2", "B0"), (S.BLUE, S.AQUA, S.ORANGE)):
    sk = np.asarray(d[key]["skew"])
    if key == "B0":
        from neutrino_sbi.datasets import ref_triangles
        x = ref_triangles().max(1) * 2 * np.pi / 1000.0
        ax.plot(x, sk, ".", ms=1.5, color=col, alpha=0.6)
        ax.set_xlabel(r"largest side of triangle [$h$/Mpc]")
    else:
        k = np.asarray(d["P0"]["k"])
        ax.plot(k, sk, "o", ms=2.5, color=col)
        ax.set_xscale("log"); ax.set_xlabel(r"$k$ [$h$/Mpc]")
        if key == "P0":
            ax.plot(k, 2 / np.sqrt(Nm[:len(k)]), "-", color=S.INK2, lw=1, label=r"Gaussian field $2/\sqrt{N_{\rm modes}}$")
            ax.legend(loc="upper right")
    ax.axhspan(-3 * se, 3 * se, color=S.GRID, alpha=0.6, lw=0)
    ax.axhline(0, color=S.INK2, lw=0.5); ax.set_title(key)
axs[0].set_ylabel("skewness per bin")
S.save(fig, "tn01_bin_skew")
