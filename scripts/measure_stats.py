"""Measure redshift-space P0, P2 (and B0 if pySpectrum is installed) for a Quijote halo set.

Usage: python measure_stats.py <set> <first> <last> [--bk] [--axes 0 1 2]
Writes <QUIJOTE_ROOT>/stats/<set>/<i>.npz ; skips realizations already done or not yet downloaded.
"""
import argparse
import os

import numpy as np

from neutrino_sbi.io import QUIJOTE_ROOT, halo_dir, read_halos, to_redshift_space
from neutrino_sbi.statistics import bispectrum_monopole, power_multipoles

ap = argparse.ArgumentParser()
ap.add_argument("set")
ap.add_argument("first", type=int)
ap.add_argument("last", type=int)
ap.add_argument("--bk", action="store_true", help="also measure B0 with pySpectrum")
ap.add_argument("--axes", type=int, nargs="+", default=[2], help="RSD line-of-sight axes")
args = ap.parse_args()

outdir = os.path.join(QUIJOTE_ROOT, "stats", args.set)
os.makedirs(outdir, exist_ok=True)
for i in range(args.first, args.last + 1):
    out = os.path.join(outdir, f"{i}.npz")
    tab = os.path.join(halo_dir(args.set, i), "groups_004", "group_tab_004.0")
    if os.path.exists(out) or not os.path.exists(tab):
        continue
    try:
        cat = read_halos(args.set, i)
    except (ValueError, OSError, IndexError) as e:  # e.g. file still being written by Globus
        print(args.set, i, "skipped (incomplete?):", e, flush=True)
        continue
    res = {"nhalo": len(cat.mass)}
    for ax in args.axes:
        pos = to_redshift_space(cat, axis=ax)
        k, p0, p2, p4, nm = power_multipoles(pos, axis=ax)
        res.update({"k": k, "nmodes": nm, f"p0_ax{ax}": p0, f"p2_ax{ax}": p2})
        if args.bk:
            bk = bispectrum_monopole(pos)
            res.update({"i_k1": bk["i_k1"], "i_k2": bk["i_k2"], "i_k3": bk["i_k3"],
                        f"b0_ax{ax}": bk["b123"], f"b0sn_ax{ax}": bk["b123_sn"]})
    np.savez(out, **res)
    print(args.set, i, "done", flush=True)
