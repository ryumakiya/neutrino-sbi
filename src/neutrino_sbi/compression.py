"""Data compression of summary statistics.

MOPED / score compression (Tegmark, Taylor & Heavens 1997; Heavens+2000;
Alsing & Wandelt 2018): t = dmu/dtheta^T C^{-1} (d - mu). This is a
one-line linear-algebra formula, implemented here on top of numpy with the
Hartlap correction for the inverse covariance estimated from N simulations.
"""
from __future__ import annotations

import numpy as np


def hartlap_precision(sims: np.ndarray) -> np.ndarray:
    """Inverse covariance from (n_sims, n_data) with Hartlap+2007 debiasing."""
    n, p = sims.shape
    cov = np.cov(sims, rowvar=False)
    return (n - p - 2) / (n - 1) * np.linalg.inv(cov)


def finite_difference_derivative(d_p: np.ndarray, d_m: np.ndarray, dtheta: float) -> np.ndarray:
    """Central difference of the mean data vector."""
    return (d_p.mean(0) - d_m.mean(0)) / (2 * dtheta)


def mnu_derivative_hahn(d_fid_za, d_p, d_pp, d_ppp) -> np.ndarray:
    """Mnu derivative with the 4-point forward difference of Hahn+2020 (eq. 9).

    Mnu = 0, 0.1, 0.2, 0.4 eV (fiducial_ZA, Mnu_p, Mnu_pp, Mnu_ppp).
    """
    m0, m1, m2, m3 = (np.mean(x, 0) for x in (d_fid_za, d_p, d_pp, d_ppp))
    return (-21 * m0 + 32 * m1 - 12 * m2 + m3) / (1.2)


class ScoreCompressor:
    """Linear score (MOPED-like) compressor: d -> t (n_params)."""

    def __init__(self, mu: np.ndarray, dmu: np.ndarray, precision: np.ndarray):
        self.mu = mu
        self.dmu = np.atleast_2d(dmu)            # (n_params, n_data)
        self.prec = precision
        self.fisher = self.dmu @ precision @ self.dmu.T

    def __call__(self, d: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(d) - self.mu) @ self.prec @ self.dmu.T

    def fisher_sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(np.linalg.inv(self.fisher)))
