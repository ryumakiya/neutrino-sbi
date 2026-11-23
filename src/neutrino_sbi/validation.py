"""Calibration checks using sbi's diagnostics (SBC, TARP) and coverage near Mnu~0."""
from __future__ import annotations

import numpy as np
import torch
from sbi.diagnostics import check_sbc, run_sbc, run_tarp, check_tarp


def sbc(theta_test: torch.Tensor, x_test: torch.Tensor, posterior, num_posterior_samples: int = 1000):
    ranks, dap = run_sbc(theta_test, x_test, posterior, num_posterior_samples=num_posterior_samples)
    return ranks, check_sbc(ranks, theta_test, dap, num_posterior_samples=num_posterior_samples)


def tarp(theta_test: torch.Tensor, x_test: torch.Tensor, posterior, num_posterior_samples: int = 1000):
    ecp, alpha = run_tarp(theta_test, x_test, posterior, num_posterior_samples=num_posterior_samples)
    return ecp, alpha, check_tarp(ecp, alpha)


def marginal_coverage(samples: np.ndarray, truth: np.ndarray, levels=(0.68, 0.95)) -> dict:
    """Empirical coverage of 1D equal-tailed credible intervals.

    samples: (n_test, n_samples) posterior draws of one parameter (e.g. Mnu);
    truth: (n_test,). Use on a subset with small true Mnu to test the boundary.
    """
    out = {}
    for lv in levels:
        lo, hi = np.quantile(samples, [(1 - lv) / 2, (1 + lv) / 2], axis=1)
        out[lv] = float(np.mean((truth >= lo) & (truth <= hi)))
    return out


def fisher_comparison(sigma_sbi: float, sigma_fisher: float = 0.057) -> float:
    """Ratio to the Hahn+2020 Fisher forecast sigma(Mnu) for P0+P2+B0, kmax=0.5."""
    return sigma_sbi / sigma_fisher
