"""Redshift-space P0,P2,P4 with the settings of the official Quijote halo Pk_RS files
(Pylians MAS 'CIC', grid 1024, no shot-noise subtraction; reproduces Pk_RS2_0 of fiducial/0
to 1e-8 in P0 and 8e-7 in P2 for k<=0.5). Peak memory ~10-12 GB, ~55 s per (sim, axis) on 4 threads.

Usage: python measure_pk_official.py <set> <first> <last> [--axes 2 0 1] [--threads 4]
Writes <QUIJOTE_ROOT>/stats/<set>/pkRS_ax<axis>/<i>.npz (k, P0, P2, P4, Nmodes); axis loop is
outermost so that one LOS is complete before the next starts.
"""
import argparse
import os

import numpy as np
import MAS_library as MASL
import Pk_library as PKL

from neutrino_sbi.io import QUIJOTE_ROOT, halo_dir, read_halos, to_redshift_space

ap = argparse.ArgumentParser()
ap.add_argument("set"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
ap.add_argument("--axes", type=int, nargs="+", default=[2, 0, 1])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--grid", type=int, default=1024)
args = ap.parse_args()

for ax in args.axes:
    od = os.path.join(QUIJOTE_ROOT, "stats", args.set, f"pkRS_ax{ax}"); os.makedirs(od, exist_ok=True)
    for i in range(args.first, args.last + 1):
        out = os.path.join(od, f"{i}.npz")
        if os.path.exists(out) or not os.path.exists(os.path.join(halo_dir(args.set, i), "groups_004", "group_tab_004.0")):
            continue
        try:
            cat = read_halos(args.set, i)
        except (ValueError, OSError, IndexError) as e:
            print(args.set, i, "skipped:", e, flush=True); continue
        pos = to_redshift_space(cat, axis=ax)
        d = np.zeros((args.grid,) * 3, np.float32)
        MASL.MA(pos, d, cat.boxsize, "CIC", verbose=False)
        d /= d.mean(dtype=np.float64); d -= 1.0
        pk = PKL.Pk(d, cat.boxsize, ax, "CIC", args.threads, verbose=False)
        del d
        np.savez(out + ".tmp.npz", k=pk.k3D, P0=pk.Pk[:, 0], P2=pk.Pk[:, 1], P4=pk.Pk[:, 2], Nmodes=pk.Nmodes3D, nhalo=len(pos))
        os.replace(out + ".tmp.npz", out)
        print(args.set, i, f"ax{ax}", "done", flush=True)
