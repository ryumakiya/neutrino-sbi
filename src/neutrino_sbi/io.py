"""Reading Quijote FoF halo catalogues (thin wrapper around Pylians3 ``readfof``)."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import readfof  # Pylians3
import redshift_space_library as RSL  # Pylians3

QUIJOTE_ROOT = os.environ.get("QUIJOTE_ROOT", "/mnt/d_drive/quijote_data")
BOXSIZE = 1000.0  # Mpc/h
SNAPNUM_Z = {0: 3.0, 1: 2.0, 2: 1.0, 3: 0.5, 4: 0.0}


@dataclass
class HaloCatalog:
    pos: np.ndarray   # (N, 3) float32, Mpc/h
    vel: np.ndarray   # (N, 3) float32, km/s (peculiar)
    mass: np.ndarray  # (N,)   Msun/h
    redshift: float
    boxsize: float = BOXSIZE


def halo_dir(cosmology: str, realization: int | str, root: str = QUIJOTE_ROOT) -> str:
    return os.path.join(root, "Halos", "FoF", cosmology, str(realization))


def read_halos(cosmology: str, realization: int | str, snapnum: int = 4,
               mmin: float = 3.2e13, root: str = QUIJOTE_ROOT) -> HaloCatalog:
    """Read a FoF catalogue and keep halos with M > mmin [Msun/h].

    mmin = 3.2e13 matches Hahn et al. (2020, arXiv:1909.11107).
    """
    fof = readfof.FoF_catalog(halo_dir(cosmology, realization, root), snapnum,
                              long_ids=False, swap=False, SFR=False, read_IDs=False)
    pos = fof.GroupPos / 1e3            # kpc/h -> Mpc/h
    vel = fof.GroupVel * (1.0 + SNAPNUM_Z[snapnum])  # Gadget units -> km/s peculiar (Pylians convention)
    mass = fof.GroupMass * 1e10         # Msun/h
    sel = mass > mmin
    return HaloCatalog(pos[sel].astype(np.float32), vel[sel].astype(np.float32),
                       mass[sel], SNAPNUM_Z[snapnum])


def to_redshift_space(cat: HaloCatalog, axis: int = 2, hubble: float | None = None) -> np.ndarray:
    """Return redshift-space positions using Pylians3 ``RSL.pos_redshift_space``.

    hubble: H(z) in km/s/(Mpc/h). Defaults to H(z) for the Quijote fiducial
    Om=0.3175 (flat LCDM); pass it explicitly for other cosmologies.
    """
    z = cat.redshift
    if hubble is None:
        om = 0.3175
        hubble = 100.0 * np.sqrt(om * (1 + z) ** 3 + 1 - om)
    pos = np.ascontiguousarray(cat.pos.copy(), dtype=np.float32)
    vel = np.ascontiguousarray(cat.vel, dtype=np.float32)
    RSL.pos_redshift_space(pos, vel, cat.boxsize, hubble, z, axis)  # in place, periodic wrap
    return pos
