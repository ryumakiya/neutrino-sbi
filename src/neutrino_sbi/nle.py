"""Neural likelihood estimation with ``sbi`` (normalizing flows).

Thin wrapper around sbi's NLE + MCMC posterior; all heavy lifting is sbi.
"""
from __future__ import annotations

import torch
from sbi.inference import NLE
from sbi.neural_nets import likelihood_nn
from sbi.utils import BoxUniform

# latin_hypercube_nwLH ranges (Quijote docs): Om, Ob, h, ns, s8, Mnu, w
NWLH_LOW = [0.1, 0.03, 0.5, 0.8, 0.6, 0.01, -1.3]
NWLH_HIGH = [0.5, 0.07, 0.9, 1.2, 1.0, 1.0, -0.7]
PARAM_NAMES = ["Om", "Ob", "h", "ns", "s8", "Mnu", "w"]


def nwlh_prior(device: str = "cpu", mnu_min: float | None = None) -> BoxUniform:
    """Uniform prior on the nwLH box; mnu_min lowers the Mnu edge (e.g. 0 to include fiducial_ZA)."""
    low = list(NWLH_LOW)
    if mnu_min is not None:
        low[5] = mnu_min
    return BoxUniform(torch.tensor(low, device=device), torch.tensor(NWLH_HIGH, device=device))


def train_nle(theta: torch.Tensor, x: torch.Tensor, prior=None, model: str = "maf",
              device: str = "cpu", **train_kwargs):
    """Train an NLE flow p(x|theta) and return (inference, density_estimator)."""
    prior = prior if prior is not None else nwlh_prior(device)
    inference = NLE(prior=prior, density_estimator=likelihood_nn(model=model), device=device)
    inference.append_simulations(theta, x)
    estimator = inference.train(**train_kwargs)
    return inference, estimator


def build_posterior(inference, estimator, mcmc_method: str = "slice_np_vectorized", **kwargs):
    """MCMC posterior from the trained likelihood (sbi's built-in samplers)."""
    return inference.build_posterior(estimator, mcmc_method=mcmc_method, **kwargs)
