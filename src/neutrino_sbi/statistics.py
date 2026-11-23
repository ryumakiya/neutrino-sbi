"""Summary statistics: P0, P2 (Pylians3) and bispectrum monopole B0 (pySpectrum).

Settings follow Hahn et al. (2020, arXiv:1909.11107): Ngrid=360, Lbox=1000 Mpc/h,
RSD along one axis, B0 with Delta k = 3 k_f (step=3), Ncut=3, Nmax=40.
"""
from __future__ import annotations

import numpy as np
import MAS_library as MASL  # Pylians3
import Pk_library as PKL    # Pylians3


def power_multipoles(pos: np.ndarray, boxsize: float = 1000.0, ngrid: int = 360,
                     axis: int = 2, mas: str = "CIC", threads: int = 8):
    """P_ell(k) (ell = 0, 2, 4) with Pylians3, shot noise subtracted from P0.

    Returns k [h/Mpc], P0, P2, P4 [(Mpc/h)^3], Nmodes.
    """
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    delta = np.zeros((ngrid, ngrid, ngrid), dtype=np.float32)
    MASL.MA(pos, delta, boxsize, mas, verbose=False)
    delta /= np.mean(delta, dtype=np.float64)
    delta -= 1.0
    pk = PKL.Pk(delta, boxsize, axis, mas, threads, verbose=False)
    shot = boxsize ** 3 / len(pos)
    return pk.k3D, pk.Pk[:, 0] - shot, pk.Pk[:, 1], pk.Pk[:, 2], pk.Nmodes3D


def bispectrum_monopole(pos: np.ndarray, boxsize: float = 1000.0, ngrid: int = 360,
                        step: int = 3, ncut: int = 3, nmax: int = 40, nthreads: int = 8):
    """B0(k1,k2,k3) with pySpectrum ``Bk_periodic`` (Scoccimarro 2015 FFT estimator).

    Returns the pySpectrum output dict (keys include i_k1,i_k2,i_k3, b123,
    b123_sn (shot noise), q123, counts, p0k1...). Positions in [0, boxsize).
    """
    from pyspectrum import pyspectrum as pySpec  # imported lazily

    xyz = np.ascontiguousarray(np.asarray(pos, dtype=np.float64).T)  # (3, N)
    return pySpec.Bk_periodic(xyz, Lbox=boxsize, Ngrid=ngrid, step=step, Ncut=ncut,
                              Nmax=nmax, fft="pyfftw", nthreads=nthreads, silent=True)


def triangle_kmax_mask(bk: dict, boxsize: float = 1000.0, kmax: float = 0.5) -> np.ndarray:
    """Select triangles with all sides <= kmax (as in Hahn+2020)."""
    kf = 2.0 * np.pi / boxsize
    return ((bk["i_k1"] * kf <= kmax) & (bk["i_k2"] * kf <= kmax) & (bk["i_k3"] * kf <= kmax))
