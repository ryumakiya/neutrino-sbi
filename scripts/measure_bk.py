"""Measure redshift-space B0 (pySpectrum, Hahn+2020 settings) for a Quijote halo set.

Usage: python measure_bk.py <set> <first> <last> [--axis 2] [--worker 0 --nworkers 4]
Writes <QUIJOTE_ROOT>/stats/<set>/bk_ax<axis>/<i>.npz. Skips done / not-yet-downloaded /
incomplete catalogues, so it can be re-run safely while transfers are in progress.
"""
import argparse
import os

import numpy as np

from neutrino_sbi.io import QUIJOTE_ROOT, halo_dir, read_halos, to_redshift_space
from neutrino_sbi.statistics import bispectrum_monopole

ap = argparse.ArgumentParser()
ap.add_argument("set")
ap.add_argument("first", type=int)
ap.add_argument("last", type=int)
ap.add_argument("--axis", type=int, default=2)
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--nworkers", type=int, default=1)
args = ap.parse_args()

outdir = os.path.join(QUIJOTE_ROOT, "stats", args.set, f"bk_ax{args.axis}")
os.makedirs(outdir, exist_ok=True)
for i in range(args.first + args.worker, args.last + 1, args.nworkers):
    out = os.path.join(outdir, f"{i}.npz")
    tab = os.path.join(halo_dir(args.set, i), "groups_004", "group_tab_004.0")
    if os.path.exists(out) or not os.path.exists(tab):
        continue
    try:
        cat = read_halos(args.set, i)
    except (ValueError, OSError, IndexError) as e:
        print(args.set, i, "skipped (incomplete?):", e, flush=True)
        continue
    bk = bispectrum_monopole(to_redshift_space(cat, axis=args.axis), nthreads=1)
    np.savez(out + ".tmp.npz", **{k: v for k, v in bk.items() if k != "meta"}, nhalo=len(cat.mass))
    os.replace(out + ".tmp.npz", out)
    print(args.set, i, "done", flush=True)
