"""Noise-debiased signal-to-noise of the Mnu response near the fiducial point (follow-up of test A).

For Mnu_set in (p, pp, ppp): paired differences D_j = x(Mnu_set, j) - x(fiducial_ZA, j) (Quijote uses
the same seeds), mean Dbar over N = 500 sims x 3 axes. Per-box chi^2 of the true mean shift:
  chi2_true ~= Dbar^T Cinv Dbar - tr(Cinv S_D)/N_eff     (removes the noise contribution)
compared with what the Hahn-stencil Fisher predicts, (dMnu)^2 F_MnuMnu, unmarginalized.
Also reports the correlation between paired residuals (checks the seed matching).
"""
import json
import numpy as np
from neutrino_sbi.compression import hartlap_precision, mnu_derivative_hahn
from neutrino_sbi.official import load_set

res = {}
for stat in ("bk", "pk"):
    L = lambda c, axes: load_set(c, range(500), axes, stat=stat)
    Ci = hartlap_precision(load_set("fiducial", range(15000), [2], stat=stat))
    sets = {c: np.stack([L(c, [a]) for a in (0, 1, 2)]) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}  # (3,500,N)
    z = sets["fiducial_ZA"]
    r = {}
    # seed matching: correlation of paired residuals (per element, then median)
    for c, m in [("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]:
        D = (sets[c] - z).reshape(-1, z.shape[-1])          # 1500 paired differences
        a = (sets[c] - sets[c].mean(1, keepdims=True)).reshape(-1, z.shape[-1])
        b = (z - z.mean(1, keepdims=True)).reshape(-1, z.shape[-1])
        rho = np.median((a * b).mean(0) / (a.std(0) * b.std(0)))
        Db = D.mean(0); S = np.cov(D, rowvar=False)
        n_eff = 500.0                                         # 3 axes of one sim are not independent: conservative
        chi2_raw = float(Db @ Ci @ Db); noise = float(np.trace(Ci @ S) / n_eff)
        r[c] = {"true_Mnu": m, "paired_corr_median": round(float(rho), 3), "chi2_raw": round(chi2_raw, 2),
                "noise_term": round(noise, 2), "chi2_debiased": round(chi2_raw - noise, 2),
                "snr_debiased_per_box": round(float(np.sqrt(max(chi2_raw - noise, 0))), 2)}
    dM = mnu_derivative_hahn(*(sets[c].reshape(-1, z.shape[-1]) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")))
    F = float(dM @ Ci @ dM)
    r["fisher_unmarg_sigma_Mnu"] = round(1 / np.sqrt(F), 4)
    r["fisher_predicted_snr_at_0.1eV"] = round(0.1 * np.sqrt(F), 2)
    res[stat] = r
    print(stat, json.dumps(r), flush=True)
json.dump(res, open("runs/local_mnu_snr.json", "w"), indent=1)
