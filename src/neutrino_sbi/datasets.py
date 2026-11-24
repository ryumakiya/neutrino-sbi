"""Assemble data vectors in ONE definition for both training (nwLH, our measurements) and test /
covariance sets (public Quijote files):
  P: Pylians CIC grid-1024, no shot-noise subtraction (= public Pk_RS), P0 and P2 for k <= kmax
  B: pySpectrum B0 (shot-noise subtracted, = public Bk_RS), 1898 triangles for k <= 0.5
Triangles are always returned in the order of the public files.
"""
from __future__ import annotations

import os

import numpy as np

from .io import QUIJOTE_ROOT, halo_dir
from .official import KF, read_bk, read_pk

STATS = os.path.join(QUIJOTE_ROOT, "stats")
_REF_TRI = None


def ref_triangles(kmax=0.5):
    global _REF_TRI
    if _REF_TRI is None:
        for cosmo in ("fiducial", "fiducial_ZA", "Mnu_p"):   # any public file defines the order
            try:
                _REF_TRI = read_bk(cosmo, 0, 2, kmax)[0]
                break
            except OSError:
                continue
    return _REF_TRI


def nwlh_theta(i):
    return np.loadtxt(os.path.join(halo_dir("latin_hypercube_nwLH", i), "Cosmo_params.dat"))


def nwlh_bk(i, axis=2, kmax=0.5):
    f = os.path.join(STATS, "latin_hypercube_nwLH", f"bk_ax{axis}", f"{i}.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    key = {t: j for j, t in enumerate(zip(d["i_k1"].astype(int), d["i_k2"].astype(int), d["i_k3"].astype(int)))}
    tri = ref_triangles(kmax)
    try:
        idx = np.array([key[tuple(t)] for t in tri])
    except KeyError:
        return None
    return d["b123"][idx]


def nwlh_pk(i, axis=2, kmax=0.5):
    f = os.path.join(STATS, "latin_hypercube_nwLH", f"pkRS_ax{axis}", f"{i}.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    m = d["k"] <= kmax
    return np.concatenate([d["P0"][m], d["P2"][m]])


def vector(stats, *, pk=None, bk=None):
    parts = []
    if "pk" in stats:
        parts.append(pk)
    if "bk" in stats:
        parts.append(bk)
    if any(p is None for p in parts):
        return None
    return np.concatenate(parts)


def load_nwlh(stats=("pk", "bk"), axis=2, kmax=0.5):
    th, X, sims = [], [], []
    for i in range(2000):
        v = vector(stats, pk=nwlh_pk(i, axis, kmax) if "pk" in stats else None,
                   bk=nwlh_bk(i, axis, kmax) if "bk" in stats else None)
        if v is None:
            continue
        th.append(nwlh_theta(i)); X.append(v); sims.append(i)
    return np.array(th), np.array(X), np.array(sims)


def load_official(cosmo, indices, axes=(2,), stats=("pk", "bk"), kmax=0.5):
    X = []
    for i in indices:
        for a in axes:
            try:
                X.append(vector(stats, pk=read_pk(cosmo, i, a, kmax)[1] if "pk" in stats else None,
                                bk=read_bk(cosmo, i, a, kmax)[1] if "bk" in stats else None))
            except OSError:
                pass
    return np.array(X)
