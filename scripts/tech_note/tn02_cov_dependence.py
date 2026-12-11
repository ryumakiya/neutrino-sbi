"""Tech note Fig. 2 -- parameter dependence of the covariance of the full data vector (k_max = 0.5 h/Mpc).
Input: figures/fullvec_covdep.json: per-element ratio of the variance at a shifted cosmology to the reference
(Mnu_p/pp/ppp vs fiducial_ZA, 500 x 3 axes; Om_p/Om_m vs fid500, 500 x 3 axes). Grey: fiducial_ZA vs fid500
(same cosmology, different set; shows the noise of the ratio). Running median over 25 elements for readability.
"""
import matplotlib.pyplot as plt
import numpy as np

from _common import S, load

S.use()
d = load("fullvec_covdep.json")
nP = 79; parts = {"P0": slice(0, nP), "P2": slice(nP, 2 * nP), "B0": slice(2 * nP, None)}
show = [("fiducial_ZA", "same cosmology (noise)", S.GRID), ("Mnu_p", r"$M_\nu$ = 0.1 eV", S.YELLOW),
        ("Mnu_ppp", r"$M_\nu$ = 0.4 eV", S.RED), ("Om_p", r"$\Omega_m$ +", S.BLUE), ("Om_m", r"$\Omega_m$ −", S.VIOLET)]


def smooth(y, w):
    return np.array([np.median(y[max(0, i - w // 2): i + w // 2 + 1]) for i in range(len(y))])


fig, axs = plt.subplots(1, 3, figsize=(S.TWO, 2.4), sharey=True, gridspec_kw={"width_ratios": [1, 1, 2.2]})
for ax, (pn, sl) in zip(axs, parts.items()):
    for c, lab, col in show:
        r = np.asarray(d[c]["diag_ratio"])[sl]
        ax.plot(np.arange(len(r)), smooth(r, 5 if pn != "B0" else 25), color=col, lw=1.3 if c != "fiducial_ZA" else 2.5, label=lab)
    ax.axhline(1, color=S.INK2, lw=0.6); ax.set_title(pn)
    ax.set_xlabel("bin index (k increasing)" if pn != "B0" else "triangle index")
axs[0].set_ylabel("variance ratio (shifted / reference)")
axs[2].legend(loc="upper right", ncol=2)
axs[0].set_ylim(0.75, 1.45)
S.save(fig, "tn02_cov_dependence")
