"""Tech note Fig. 5 -- calibration of the Gaussian likelihood with Mnu-interpolated covariance on 200 Latin-hypercube
test sims, no Planck prior (figures/sbc_tarp_gauss_interp_{pkbk,bk}.json): empirical coverage of the joint 7-parameter
highest-posterior-density region vs nominal level, and TARP expected coverage (which looks fine).
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from _common import S, load

S.use()
fig, axs = plt.subplots(1, 2, figsize=(S.TWO, 2.4))
for st, col in (("pkbk", S.BLUE), ("bk", S.ORANGE)):
    d = load(f"sbc_tarp_gauss_interp_{st}.json"); name = dict(S.STATS)[st]
    lv = np.asarray(d["levels"] if not isinstance(d["levels"], str) else json.loads(d["levels"]))
    axs[0].plot(lv, d["hpd_joint"]["curve"], color=col, label=f"{name}: joint HPD")
    axs[1].plot(d["tarp"]["alpha"], d["tarp"]["ecp"], color=col, label=f"{name}: TARP (ATC {d['tarp']['atc']:+.3f})")
for ax, t in zip(axs, ("joint 7-parameter HPD coverage", "TARP")):
    ax.plot([0, 1], [0, 1], color=S.INK2, lw=0.6, ls=":"); ax.set_xlabel("nominal credibility"); ax.set_title(t); ax.legend(loc="upper left")
axs[0].set_ylabel("empirical coverage")
S.save(fig, "tn05_gauss_sbc")
