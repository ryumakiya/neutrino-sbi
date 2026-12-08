"""Feasibility of splitting each 1 Gpc/h box into 8 sub-boxes of 500 Mpc/h (more, smaller-volume samples per
parameter point). Measures redshift-space halo P0, P2 and B0 (M > 3.2e13, LOS = z axis) with ONE simple estimator
used identically for the full box and the sub-boxes, so that the two can be compared:
  - CIC assignment on a grid with the same cell size (full 1000 Mpc/h: 256^3; sub-box 500 Mpc/h: 128^3)
  - window: each sub-box is treated as a periodic box (halos inside it only, CIC wrap at the faces). This is the
    simplest consistent choice for a feasibility study; it adds edge effects at the lowest k. A production version
    would zero-pad the sub-box (or use FKP with randoms); any choice works for SBI if data and simulations share it.
  - bins: dk = 3 k_f(sub-box) = 0.0377 h/Mpc, centres 3 j k_f(sub), j = 1..13 (k <= 0.5) -- the SAME bins for the
    full box (6 of its own k_f), so the full and sub-box statistics have the same definition
  - P_l(k) = <|delta_k|^2 L_l(mu)>_shell (2l+1) / V ; B0 = sum_x I1 I2 I3 / sum_x N1 N2 N3 / V (FFT shell method,
    Scoccimarro 2015), all triangles j1 <= j2 <= j3 <= j1 + j2; no shot-noise subtraction
Sets: fiducial_ZA, Mnu_p, Mnu_pp, Mnu_ppp, realizations <first>..<last> (default 400-499, not used in training).
Output: runs/subbox/<set>.npz with full [nreal, d] and sub [nreal, 8, d], plus timing.
Usage: python subbox_measure.py [first last]
"""
import os
import sys
import time

import numpy as np
import torch

from neutrino_sbi.io import QUIJOTE_ROOT, read_halos, to_redshift_space

first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (400, 499)
dev = "cuda"
root = os.path.join(os.path.dirname(__file__), "..")
od = os.path.join(root, "runs", "subbox"); os.makedirs(od, exist_ok=True)
CELL = 1000.0 / 256
KF_SUB = 2 * np.pi / 500.0
NB = int(np.floor((0.5 / KF_SUB + 1.5) / 3))                      # bins with centre <= 0.5 h/Mpc
NB = min(NB, int(0.5 / (3 * KF_SUB)))
TRI = [(a, b, c) for a in range(1, NB + 1) for b in range(a, NB + 1) for c in range(b, NB + 1) if c <= a + b]


def cic(pos, L, N):
    u = torch.as_tensor(pos, device=dev, dtype=torch.float64) / L * N
    i0 = torch.floor(u).long(); f = (u - i0).float(); g = torch.zeros(N ** 3, device=dev)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                idx = (((i0[:, 0] + dx) % N) * N + (i0[:, 1] + dy) % N) * N + (i0[:, 2] + dz) % N
                g.index_add_(0, idx, w)
    g = g.view(N, N, N)
    return g / g.mean() - 1


class Est:
    def __init__(self, L, N):
        self.L, self.N = L, N
        k1 = torch.fft.fftfreq(N, d=L / N, device=dev) * 2 * np.pi
        kx, ky, kz = torch.meshgrid(k1, k1, k1, indexing="ij")
        k = torch.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
        mu = torch.where(k > 0, kz / k, torch.zeros_like(k))
        self.L2 = 0.5 * (3 * mu ** 2 - 1)
        jj = torch.round(k / (3 * KF_SUB)).long()                 # shell index, width 3 k_f(sub)
        self.masks = [(jj == j) for j in range(1, NB + 1)]
        self.Nsh = [torch.fft.ifftn(m.to(torch.complex64)).real for m in self.masks]
        self.norm = {t: (self.Nsh[t[0] - 1] * self.Nsh[t[1] - 1] * self.Nsh[t[2] - 1]).sum().item() for t in TRI}

    def __call__(self, delta):
        V = self.L ** 3; dk = torch.fft.fftn(delta) * (self.L / self.N) ** 3
        p = (dk.abs() ** 2) / V
        P0 = torch.stack([p[m].mean() for m in self.masks]); P2 = torch.stack([(5 * p * self.L2)[m].mean() for m in self.masks])
        I = [torch.fft.ifftn(torch.where(m, dk, torch.zeros_like(dk))).real for m in self.masks]
        B = torch.stack([(I[a - 1] * I[b - 1] * I[c - 1]).sum() / self.norm[(a, b, c)] for a, b, c in TRI]) / V
        return torch.cat([P0, P2, B]).cpu().numpy()


est_full, est_sub = Est(1000.0, 256), Est(500.0, 128)
print(f"{NB} bins, {len(TRI)} triangles, data dim {2 * NB + len(TRI)}", flush=True)
for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"):
    F, Sb, tread, tmeas = [], [], 0.0, 0.0
    for i in range(first, last + 1):
        t0 = time.time()
        cat = read_halos(c, i); pos = to_redshift_space(cat, axis=2).astype(np.float64)
        t1 = time.time()
        F.append(est_full(cic(pos, 1000.0, 256)))
        sub = []
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    o = np.array([ix, iy, iz]) * 500.0
                    sel = np.all((pos >= o) & (pos < o + 500.0), axis=1)
                    sub.append(est_sub(cic(pos[sel] - o, 500.0, 128)))
        Sb.append(sub)
        torch.cuda.synchronize(); t2 = time.time()
        tread += t1 - t0; tmeas += t2 - t1
        if (i - first) % 20 == 0:
            print(c, i, f"read {t1 - t0:.1f} s, measure full+8 sub {t2 - t1:.1f} s", flush=True)
    n = len(F)
    np.savez(os.path.join(od, f"{c}.npz"), full=np.array(F), sub=np.array(Sb), nb=NB, tri=np.array(TRI),
             sec_read=tread / n, sec_measure=tmeas / n)
    print(c, "done", n, f"mean read {tread / n:.1f} s, measure {tmeas / n:.1f} s per realization", flush=True)
