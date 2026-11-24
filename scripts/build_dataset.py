"""Assemble the nwLH training set: theta (Cosmo_params.dat) + redshift-space P0,P2 (k<=kmax, 3 LOS axes).

Output data/nwLH_pk.npz with
  theta (Nsim, 7)  [Om, Ob, h, ns, s8, Mnu, w]
  x     (Nsim, 3, 2*Nk)  [P0(k), P2(k)] for LOS axis 0,1,2
  k (Nk,), nhalo (Nsim,), sim (Nsim,)
Usage: python build_dataset.py [--kmax 0.5]
"""
import argparse
import os

import numpy as np

from neutrino_sbi.io import QUIJOTE_ROOT, halo_dir

ap = argparse.ArgumentParser()
ap.add_argument("--kmax", type=float, default=0.5)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "nwLH_pk.npz"))
args = ap.parse_args()

S = os.path.join(QUIJOTE_ROOT, "stats", "latin_hypercube_nwLH")
theta, x, nh, sims = [], [], [], []
for i in range(2000):
    f = os.path.join(S, f"{i}.npz")
    if not os.path.exists(f):
        continue
    d = np.load(f)
    m = d["k"] <= args.kmax
    x.append([np.concatenate([d[f"p0_ax{a}"][m], d[f"p2_ax{a}"][m]]) for a in range(3)])
    theta.append(np.loadtxt(os.path.join(halo_dir("latin_hypercube_nwLH", i), "Cosmo_params.dat")))
    nh.append(int(d["nhalo"])); sims.append(i)
    k = d["k"][m]
np.savez(args.out, theta=np.array(theta), x=np.array(x), k=k, nhalo=np.array(nh), sim=np.array(sims))
print("saved", args.out, np.array(theta).shape, np.array(x).shape)
