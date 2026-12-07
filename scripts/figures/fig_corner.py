"""Corner plots: full 6-parameter posteriors (Om, Ob, h, ns, s8, Mnu; w = -1 fixed) from the NLE (5-member ensemble)
and from the Gaussian likelihood on the same compressed summaries, with constant (fiducial 2LPT) covariance and with
the Mnu-interpolated covariance. One figure = one (statistic, true Mnu, prior, test realization).

Inputs (scripts/corner_runs.sh, scripts/corner_runs2.sh; no training): runs/corner/<tag>/
  flat_<pf>_<set>.npz                       NLE           (keys s0, s1, s2 = realizations 300, 301, 302, z axis)
  gauss_mlp_<pf>_<set>_flat.npz             Gaussian, constant C (fiducial 2LPT)
  gauss_mlp_covinterp_<pf>_<set>_flat.npz   Gaussian, C(Mnu) interpolated
Each array is the thinned (tau/2), post-burn-in flat chain [samples, 6]. Priors (key -> file prefix pf):
  Bshift -> B_shift : Planck 6x6 incl. Mnu, mean shifted from the truth by a draw from the Planck covariance
                      (seed 9000 + realization index, same draw for all three likelihoods; marked "+")  [main figure]
  B4     -> B4      : Planck marginalised to (Om, Ob, h, ns), centred on the truth; s8 and Mnu flat in the box
                      (amplitude not taken from the CMB)                                                 [supporting]
  B, A, none        : reference runs (B centred on the truth; A = Planck LCDM 5 params; none = box only)

Contours: 2D histogram (32 x 32 bins over the pooled range of the three likelihoods), smoothed by a Gaussian of 1.2 bins,
levels enclosing 68% and 95% of the smoothed mass. Diagonal: smoothed 1D histograms. Thin grey lines: truth.

Usage: python fig_corner.py                      -> every available case: figures/corner/corner_<stat>_<set>_<prior>_r<N>.png
       python fig_corner.py pkbk Mnu_ppp A 0     -> one case
Main candidates (P+B and B, 0.4 eV, priors Bshift and B4, realization 300) are also written as PDF/PNG to figures/;
realization 300 under Bshift and B4 is also copied to docs/figures/ (PNG, kept in git for the draft page).
Table: figures/corner_summary.csv -- per case and parameter, posterior mean and std of each likelihood, the width ratio
std(Gaussian)/std(NLE) and the mean difference (mean(Gaussian) - mean(NLE)) / std(NLE).
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import style as S

CORNER = os.path.join(S.RUNS, "corner")
NAMES = [r"$\Omega_{\rm m}$", r"$\Omega_{\rm b}$", r"$h$", r"$n_{\rm s}$", r"$\sigma_8$", r"$M_\nu$ [eV]"]
PNAMES = ["Om", "Ob", "h", "ns", "s8", "Mnu"]
FID = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834, 0.0])
MTRUE = {"Mnu_p": 0.1, "Mnu_ppp": 0.4}
LIKES = [("nle", "NLE", S.BLUE, "-"), ("gauss_fid", "Gaussian, constant C", S.ORANGE, "--"),
         ("gauss_interp", r"Gaussian, C($M_\nu$) interpolated", S.VIOLET, ":")]
FULL = ("gauss_full", r"Gaussian, C(all params), log-linear", S.GREEN, "-.")   # scripts/cov_theta.py
# prior key -> (file prefix, label)
PRIORS = {"Bshift": ("B_shift", "Planck 6 params incl. $M_\\nu$,\nprior mean shifted from truth (+)"),
          "B4": ("B4", "Planck on $\\Omega_{\\rm m},\\Omega_{\\rm b},h,n_{\\rm s}$ only;\n$\\sigma_8$, $M_\\nu$ flat"),
          "B": ("B", "Planck 6 params incl. $M_\\nu$,\ncentred on truth"),
          "A": ("A", "Planck LCDM 5 params"),
          "none": ("none", "no Planck prior")}
STAT_LABEL = dict(S.STATS)
NB, SM = 32, 1.2


def path(stat, like, cosmo, prior):
    d = os.path.join(CORNER, S.TAG[stat])
    pf = PRIORS[prior][0]
    return os.path.join(d, {"nle": f"flat_{pf}_{cosmo}.npz", "gauss_fid": f"gauss_mlp_{pf}_{cosmo}_flat.npz",
                            "gauss_interp": f"gauss_mlp_covinterp_{pf}_{cosmo}_flat.npz",
                            "gauss_full": f"gauss_mlp_covfull_{pf}_{cosmo}_flat.npz"}[like])


def prior_centre(stat, cosmo, prior, j):
    """shifted Planck prior mean used for this realization (saved in the NLE rows; identical for the Gaussian runs)"""
    f = os.path.join(CORNER, S.TAG[stat], f"resampled_{PRIORS[prior][0]}_{cosmo}.npz")
    return np.array(S.load_rows(f)[j]["prior_mu"])


def load(stat, cosmo, prior, j, likes=LIKES):
    out = {}
    for like, *_ in likes:
        f = path(stat, like, cosmo, prior)
        if not os.path.exists(f):
            return None
        z = np.load(f)
        if f"s{j}" not in z.files:
            return None
        out[like] = z[f"s{j}"].astype(float)
    return out


def levels(H, fr=(0.95, 0.68)):
    h = np.sort(H.ravel())[::-1]; c = np.cumsum(h) / h.sum()
    lv = [h[min(np.searchsorted(c, f), len(h) - 1)] for f in fr]
    return sorted(set(lv))


def corner(stat, cosmo, prior, j, pdf=False, full=False):
    """full=True: add the Gaussian likelihood with the all-parameter covariance as a 4th contour (file suffix _full)"""
    likes = LIKES + [FULL] if full else LIKES
    D = load(stat, cosmo, prior, j, likes)
    if D is None:
        return []
    truth = FID.copy(); truth[5] = MTRUE[cosmo]
    allx = np.vstack(list(D.values()))
    lo_, hi_ = np.quantile(allx, 0.002, axis=0), np.quantile(allx, 0.998, axis=0)
    pad = 0.05 * (hi_ - lo_); lo_ -= pad; hi_ += pad
    lo_[5] = max(lo_[5], 0.0)
    for k in range(6):                                   # keep the truth on the axes
        lo_[k] = min(lo_[k], truth[k] - pad[k]); hi_[k] = max(hi_[k], truth[k] + pad[k])
    lo_[5] = max(lo_[5], 0.0)
    edges = [np.linspace(lo_[k], hi_[k], NB + 1) for k in range(6)]
    fig, axs = plt.subplots(6, 6, figsize=(S.TWO, S.TWO))
    rows = []
    for like, lab, col, ls in likes:
        x = D[like]
        for a in range(6):
            for b in range(6):
                ax = axs[a, b]
                if b > a:
                    ax.axis("off"); continue
                if a == b:
                    h, e = np.histogram(x[:, a], bins=edges[a], density=True)
                    if a == 5 and lo_[5] == 0.0:                 # physical edge Mnu = 0: hold the edge value
                        h = gaussian_filter(np.r_[np.full(4, h[0]), h, np.zeros(4)], SM, mode="constant")[4:-4]
                    else:
                        h = gaussian_filter(h, SM, mode="constant")
                    ax.plot(0.5 * (e[1:] + e[:-1]), h / h.max(), color=col, ls=ls, lw=1.2)
                    ax.set_ylim(0, 1.1); ax.set_yticks([])
                else:
                    H, _, _ = np.histogram2d(x[:, b], x[:, a], bins=[edges[b], edges[a]])
                    H = gaussian_filter(H, SM)
                    xc = 0.5 * (edges[b][1:] + edges[b][:-1]); yc = 0.5 * (edges[a][1:] + edges[a][:-1])
                    ax.contour(xc, yc, H.T, levels=levels(H), colors=col, linestyles=ls, linewidths=1.0)
        m, sd = x.mean(0), x.std(0)
        for k in range(6):
            rows.append([stat, cosmo, prior, 300 + j, PNAMES[k], like, m[k], sd[k], len(x)])
    for a in range(6):
        for b in range(a + 1):
            ax = axs[a, b]
            ax.set_xlim(lo_[b], hi_[b]); ax.axvline(truth[b], color=S.INK2, lw=0.6)
            if a != b:
                ax.set_ylim(lo_[a], hi_[a]); ax.axhline(truth[a], color=S.INK2, lw=0.6)
            ax.grid(False)
            ax.tick_params(labelsize=5.5, length=2)
            ax.locator_params(nbins=3)
            if a == 5:
                ax.set_xlabel(NAMES[b]); [t.set_rotation(45) for t in ax.get_xticklabels()]
            else:
                ax.set_xticklabels([])
            if b == 0 and a > 0:
                ax.set_ylabel(NAMES[a])
            elif b > 0 or a == 0:
                if a != b:
                    ax.set_yticklabels([])
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=1.2) for _, _, c, ls in likes]
    fig.legend(handles, [l for _, l, _, _ in likes], loc="upper right", bbox_to_anchor=(0.97, 0.97), fontsize=8)
    if prior == "Bshift":
        pc = prior_centre(stat, cosmo, prior, j)
        for a in range(6):
            axs[a, a].plot([pc[a]], [0.03], marker="+", color=S.INK, ms=7, mew=1.2, clip_on=False)
            for b in range(a):
                axs[a, b].plot([pc[b]], [pc[a]], marker="+", color=S.INK, ms=7, mew=1.2)
    fig.text(0.97, 0.80, f"{STAT_LABEL[stat]}, true $M_\\nu$ = {MTRUE[cosmo]} eV\n{PRIORS[prior][1]}\n"
                         f"test realization {300 + j} (z axis)\ncontours: 68%, 95%", ha="right", va="top", fontsize=8)
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    name = f"corner_{stat}_{cosmo}_{prior}_r{300 + j}" + ("_full" if full else "")
    os.makedirs(os.path.join(S.OUT, "corner"), exist_ok=True)
    fig.savefig(os.path.join(S.OUT, "corner", name + ".png"), dpi=200, bbox_inches="tight")
    if pdf:
        fig.savefig(os.path.join(S.OUT, name + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(S.OUT, name + ".png"), dpi=200, bbox_inches="tight")
    if (prior in ("Bshift", "B4") or full) and j == 0:          # for the draft page (docs/figures, kept in git)
        os.makedirs(os.path.join(S.ROOT, "docs", "figures"), exist_ok=True)
        fig.savefig(os.path.join(S.ROOT, "docs", "figures", name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)
    return rows


S.use()
MAIN = [(s, "Mnu_ppp", p, 0) for p in ("Bshift", "B4") for s in ("pkbk", "bk")]
cases = ([(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))] if len(sys.argv) > 4 else
         [(s, c, p, j) for s, _ in S.STATS[::-1] for c in MTRUE for p in PRIORS for j in range(3)])
allrows = []
for cs in cases:
    allrows += corner(*cs, pdf=cs in MAIN)
if len(sys.argv) <= 4:                            # 4-contour versions where the all-parameter covariance runs exist
    for cs in [(s, c, p, j) for s in ("pkbk", "bk") for c in MTRUE for p in ("none", "Bshift", "B4") for j in range(3)]:
        corner(*cs, full=True)
if len(sys.argv) <= 4 and allrows:
    tab = {}
    for st, c, p, r, pn, like, m, sd, n in allrows:
        tab.setdefault((st, c, p, r, pn), {})[like] = (m, sd, n)
    hdr = ["stat", "set", "prior", "realization", "param", "nle_mean", "nle_std", "gfid_mean", "gfid_std",
           "ginterp_mean", "ginterp_std", "gfid_std_over_nle", "ginterp_std_over_nle", "gfid_dmean_over_nle_std",
           "ginterp_dmean_over_nle_std", "n_samples_nle"]
    with open(os.path.join(S.OUT, "corner_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr)
        for k, v in tab.items():
            (m0, s0, n0), (m1, s1, _), (m2, s2, _) = v["nle"], v["gauss_fid"], v["gauss_interp"]
            w.writerow(list(k) + [f"{x:.4g}" for x in (m0, s0, m1, s1, m2, s2, s1 / s0, s2 / s0, (m1 - m0) / s0,
                                                         (m2 - m0) / s0)] + [n0])
    print("wrote figures/corner_summary.csv")
