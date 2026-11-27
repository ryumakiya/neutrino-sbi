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


# ---------------------------------------------------------------------------
# Neural compression: regress theta from the summary vector with a small MLP
# (e.g. Jeffrey, Alsing & Lanusse 2021; Charnock+2018 for the general idea).
# Plain torch; the compressed t = f(x) is then fed to sbi's NLE.
# ---------------------------------------------------------------------------
import torch
from torch import nn


class MLPCompressor(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden=(256, 256), dropout: float = 0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_compressor(x_tr, y_tr, x_va, y_va, device="cpu", lr=1e-3, weight_decay=1e-4,
                     batch=256, max_epochs=2000, patience=50, seed=0, **kw):
    """MSE regression of standardized theta. Returns the model with the best validation loss."""
    torch.manual_seed(seed)
    model = MLPCompressor(x_tr.shape[1], y_tr.shape[1], **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_tr, y_tr, x_va, y_va = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x_tr, y_tr, x_va, y_va))
    best, best_state, wait = np.inf, None, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), batch):
            idx = perm[i:i + batch]
            loss = ((model(x_tr[idx]) - y_tr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = ((model(x_va) - y_va) ** 2).mean().item()
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait > patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


# ---------------------------------------------------------------------------
# MOPED / linear score compression with derivatives from a quadratic emulator fitted to the
# latin hypercube (all 7 parameters incl. w, ZA ICs, consistent with the training set).
# t = dmu/dtheta(theta0)^T C^-1 (x - mu(theta0)); C from the public fiducial sims (Hartlap).
# ---------------------------------------------------------------------------
def _quad_features(u):
    n, p = u.shape
    cols = [np.ones(n)] + [u[:, i] for i in range(p)]
    cols += [u[:, i] * u[:, j] for i in range(p) for j in range(i, p)]
    return np.stack(cols, axis=1)


class QuadraticEmulator:
    """Per-element quadratic polynomial mean model mu(theta) fitted by least squares."""

    def __init__(self, theta, X, lo, hi):
        self.lo, self.hi = np.asarray(lo), np.asarray(hi)
        A = _quad_features(self._u(theta))
        self.coef, *_ = np.linalg.lstsq(A, X, rcond=None)

    def _u(self, theta):
        return (np.atleast_2d(theta) - self.lo) / (self.hi - self.lo) * 2 - 1

    def mean(self, theta):
        return _quad_features(self._u(theta)) @ self.coef

    def jacobian(self, theta0, eps=1e-4):
        theta0 = np.asarray(theta0, float)
        J = []
        for k in range(len(theta0)):
            d = np.zeros_like(theta0); d[k] = eps * (self.hi[k] - self.lo[k])
            J.append((self.mean(theta0 + d)[0] - self.mean(theta0 - d)[0]) / (2 * d[k]))
        return np.array(J)  # (n_params, n_data)


def moped_from_emulator(theta, X, lo, hi, theta0, cov_sims):
    emu = QuadraticEmulator(theta, X, lo, hi)
    return ScoreCompressor(emu.mean(theta0)[0], emu.jacobian(theta0), hartlap_precision(cov_sims)), emu


# ---------------------------------------------------------------------------
# VMIM (variational mutual information maximisation; Jeffrey, Alsing & Lanusse 2021): train the compressor
# f(x) -> t jointly with a conditional flow q(theta | t) by maximising E[log q(theta | f(x))] (zuko MAF).
# ---------------------------------------------------------------------------
def train_vmim(x_tr, y_tr, x_va, y_va, n_out=7, device="cpu", lr=1e-3, weight_decay=1e-4, batch=256,
               max_epochs=2000, patience=50, seed=0):
    import zuko
    torch.manual_seed(seed)
    comp = MLPCompressor(x_tr.shape[1], n_out).to(device)
    flow = zuko.flows.MAF(features=y_tr.shape[1], context=n_out, transforms=3, hidden_features=(64, 64)).to(device)
    params = list(comp.parameters()) + list(flow.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    x_tr, y_tr, x_va, y_va = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x_tr, y_tr, x_va, y_va))
    nll = lambda x, y: -flow(comp(x)).log_prob(y).mean()
    best, state, wait = np.inf, None, 0
    for ep in range(max_epochs):
        comp.train(); flow.train()
        perm = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), batch):
            idx = perm[i:i + batch]
            loss = nll(x_tr[idx], y_tr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        comp.eval(); flow.eval()
        with torch.no_grad():
            vl = nll(x_va, y_va).item()
        if vl < best:
            best, wait = vl, 0
            state = {k: v.detach().clone() for k, v in comp.state_dict().items()}
        else:
            wait += 1
            if wait > patience:
                break
    comp.load_state_dict(state); comp.eval()
    return comp, best


# ---------------------------------------------------------------------------
# IMNN (information maximising neural network; Charnock, Lavaux & Wandelt 2018): maximise ln det F of the network
# summaries at the fiducial point, F = dmu^T C^-1 dmu, with C from fiducial sims and dmu from seed-matched
# derivative sims; the regulariser lam * sum(log eig(C))^2 only fixes the summary scale (C -> 1, as their eq. 11,
# but scale-invariant so it does not swamp ln det F early on). Early stopping on ln det F of validation sims.
# fid: (n_fid, d); derivs: list of (plus, minus, step) with plus/minus (n_k, d) seed-matched, or for a forward
# stencil (sets, weights): sets list of (n_k, d) arrays, derivative = sum_i w_i * mean f(sets_i).
# ---------------------------------------------------------------------------
def train_imnn(fid_tr, der_tr, fid_va, der_va, n_out, device="cpu", lr=1e-3, weight_decay=1e-4, lam=1.0,
               nbatch_fid=2000, max_epochs=3000, patience=100, seed=0):
    torch.manual_seed(seed)
    net = MLPCompressor(fid_tr.shape[1], n_out, dropout=0.0).to(device)   # no dropout: keeps seed-matched pairs exact
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    fid_tr, fid_va = T(fid_tr), T(fid_va)
    conv = lambda D: [(tuple(T(s) for s in sets), torch.as_tensor(w, dtype=torch.float32, device=device)) for sets, w in D]
    der_tr, der_va = conv(der_tr), conv(der_va)

    def logdetF(fid, der, train):
        f = net(fid[torch.randperm(len(fid), device=device)[:nbatch_fid]] if train else fid)
        C = torch.cov(f.T); Ci = torch.linalg.inv(C)
        dmu = torch.stack([sum(wi * net(s).mean(0) for wi, s in zip(w, sets)) for sets, w in der])   # (n_par, n_out)
        F = dmu @ Ci @ dmu.T
        reg = (torch.log(torch.linalg.eigvalsh(C)) ** 2).sum()     # scale-only regulariser (F is invariant to it)
        return torch.linalg.slogdet(F)[1], reg, F

    best, state, wait = -np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        ld, reg, _ = logdetF(fid_tr, der_tr, True)
        loss = -ld + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ldv, _, _ = logdetF(fid_va, der_va, False)
        if ldv.item() > best:
            best, wait = ldv.item(), 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait > patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        _, _, Fv = logdetF(fid_va, der_va, False)
    return net, Fv.cpu().numpy()
