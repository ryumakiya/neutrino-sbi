"""Shared look and data loaders for the paper figures (scripts/figures/fig*.py).

Figure widths: COL = one column, TWO = two columns (inches; MNRAS-like 84 mm / 177 mm -- change here if the journal
differs). Colours: the first slots of the validated categorical palette (dataviz skill, references/palette.md,
light mode), always in this fixed order; every series also has its own marker / line style so that identity never
relies on colour alone (print, colour-vision deficiency).
Loaders only read files under runs/ (no computation besides summary statistics).
"""
import csv
import json
import os

import matplotlib as mpl
import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "figures")
COL, TWO = 3.31, 6.97

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

# data combinations (statistics) and their tags
STATS = [("pk", "P"), ("bk", "B"), ("pkbk", "P+B")]
TAG = {s: f"{s}_mlp_wfixed_local300_asinh_planck" for s, _ in STATS}
SETS = [("fiducial_ZA", 0.0), ("Mnu_p", 0.1), ("Mnu_pp", 0.2), ("Mnu_ppp", 0.4)]
# likelihood variants on the same compressed summaries (setup B): label, colour, marker
LIKE = [("nle", "NLE", BLUE, "o"),
        ("gauss_fid", "Gaussian, fixed C (fiducial 2LPT)", ORANGE, "s"),
        ("gauss_za", "Gaussian, fixed C (fiducial ZA)", AQUA, "^"),
        ("gauss_interp", r"Gaussian, C($M_\nu$) interpolated", YELLOW, "D")]


def use():
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "lines.markersize": 4, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif"})


def rows_file(stat, like, cosmo, prior="B"):
    run = os.path.join(RUNS, "nle", TAG[stat])
    if like == "nle":
        if prior == "B" and stat == "pk":          # P setup B was run in two halves (see docs/worklog.md 11/27 07:25)
            sfx = "_stretch_a" if cosmo == "fiducial_ZA" else "_stretch_b"
        else:
            sfx = "_stretch" if prior in ("A", "B") else "_mix"
        return os.path.join(run, f"resampled_{prior}{sfx}_{cosmo}.npz")
    cv = {"gauss_fid": "", "gauss_za": "_covza", "gauss_interp": "_covinterp"}[like]
    return os.path.join(run, f"gauss_mlp{cv}_{prior}_{cosmo}.npz")


def load_rows(path):
    """per-test-realization rows saved by resample_nle.py / gauss_like_resample.py (realizations 300-399, z axis,
    same ordering and walker seeds for every likelihood)"""
    return json.loads(str(np.load(path)["rows"]))


def coverage(rows, truth):
    q = np.array([r["rank"] for r in rows])
    return float(np.mean((q >= 0.16) & (q <= 0.84))), float(np.mean((q >= 0.025) & (q <= 0.975)))


def fisher(probe, est, prior="B", params="6 cosmo (nuisance fixed)"):
    """median marginalised sigma(Mnu) of the Coulton & Wandelt split estimators (runs/fisher_cw_*.json)"""
    f = {"B": "fisher_cw_planckB.json", "none": "fisher_cw_noprior.json"}[prior]
    d = json.load(open(os.path.join(RUNS, f)))
    key = f"{params} | {'Planck prior' if prior == 'B' else 'no prior'} | {est}"
    return d[probe][key][0]                      # [16%, 50%, 84%] over 20 splits


FISHER_PROBE = {"pk": "P0+P2", "bk": "B0", "pkbk": "P0+P2+B0"}


def save(fig, name, table_rows=None, header=None):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    if table_rows is not None:
        with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(header); w.writerows(table_rows)
    print("wrote", os.path.join(OUT, name) + ".{pdf,png" + (",csv}" if table_rows is not None else "}"))
