"""Readers for the public Quijote halo statistics (Mmin=3.2e13, z=0, redshift space).

Bk_RS{axis}_{i}_z=0.txt : pySpectrum output, columns i_k1 i_k2 i_k3 (units of k_f), P0(k1) P0(k2) P0(k3),
                           B0 (shot-noise subtracted), Q0, B_SN, counts. 6350 triangles (Nmax=40).
Pk_RS{axis}_{i}_z=0.txt : Pylians (CIC, grid 1024, no shot-noise subtraction): k, P0, P2, P4.
"""
from __future__ import annotations

import os

import numpy as np

OFFICIAL_ROOT = os.environ.get("QUIJOTE_OFFICIAL", "/mnt/d_drive/quijote_data/official")
KF = 2 * np.pi / 1000.0


def bk_path(cosmo, i, axis, root=OFFICIAL_ROOT, sub="Bk_RS"):
    return os.path.join(root, sub, cosmo, f"Bk_RS{axis}_{i}_z=0.txt")


def pk_path(cosmo, i, axis, root=OFFICIAL_ROOT, sub="Pk_RS"):
    return os.path.join(root, sub, cosmo, f"Pk_RS{axis}_{i}_z=0.txt")


def bk_kmax_mask(tri: np.ndarray, kmax: float = 0.5) -> np.ndarray:
    return tri.max(axis=1) * KF <= kmax


def read_bk(cosmo, i, axis, kmax=0.5, **kw):
    """Return (triangles (N,3) int, B0 (N,)) for triangles with all sides <= kmax (1898 at 0.5)."""
    d = np.loadtxt(bk_path(cosmo, i, axis, **kw))
    tri = d[:, :3].astype(int)
    m = bk_kmax_mask(tri, kmax)
    return tri[m], d[m, 6]


def read_pk(cosmo, i, axis, kmax=0.5, ells=(0, 2), **kw):
    """Return (k, concatenated [P_ell(k) for ell in ells]) for k <= kmax."""
    d = np.loadtxt(pk_path(cosmo, i, axis, **kw))
    m = d[:, 0] <= kmax
    col = {0: 1, 2: 2, 4: 3}
    return d[m, 0], np.concatenate([d[m, col[l]] for l in ells])


def load_set(cosmo, indices, axes, stat="bk", kmax=0.5, **kw):
    """Stack a statistic over realizations x axes -> array (len(indices)*len(axes), Ndata)."""
    out = []
    for i in indices:
        for a in axes:
            out.append(read_bk(cosmo, i, a, kmax, **kw)[1] if stat == "bk" else read_pk(cosmo, i, a, kmax, **kw)[1])
    return np.array(out)
