"""Fisher forecasts following Hahn et al. 2020 (arXiv:1909.11107), Sec. 4.

F_ij = dmu_i^T C^-1 dmu_j with the Hartlap-corrected precision (Eq. 4.3, no covariance-derivative
term). Derivatives: central differences for LCDM parameters (Eq. 4.4), the 4-point forward stencil
for Mnu (Eq. 4.5), Mmin from the 3.1e13/3.3e13 catalogues, and b1 as an amplitude nuisance.
"""
from __future__ import annotations

import numpy as np

from .compression import hartlap_precision, mnu_derivative_hahn

# Quijote derivative steps (theta_+ - theta_-) for the LCDM sets used by Hahn+2020
STEPS = {"Om": 0.02, "Ob2": 0.004, "h": 0.04, "ns": 0.04, "s8": 0.03}
FIDUCIAL = {"Om": 0.3175, "Ob2": 0.049, "h": 0.6711, "ns": 0.9624, "s8": 0.834, "Mnu": 0.0}


def central_derivative(d_p: np.ndarray, d_m: np.ndarray, step: float) -> np.ndarray:
    return (d_p.mean(0) - d_m.mean(0)) / step


def fisher_matrix(derivs: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """derivs (n_params, n_data)."""
    return derivs @ precision @ derivs.T


def marginal_sigmas(F: np.ndarray) -> np.ndarray:
    return np.sqrt(np.diag(np.linalg.inv(F)))


def fixed_params_sigmas(F: np.ndarray, keep: list[int]) -> np.ndarray:
    """Marginal sigmas when all parameters not in `keep` are held fixed."""
    Fk = F[np.ix_(keep, keep)]
    return np.sqrt(np.diag(np.linalg.inv(Fk)))
