"""Producer for GPU B0: pySpectrum's own gridding (quartic MAS + interlacing, FFT_periodic),
truncated exactly to a 256^3 Fourier grid, written to a queue for the PolyBin3D consumer.

Exactness: B0 for k<=0.5 h/Mpc only uses modes |n|<=79.5 k_f; on a 256 grid the triple
products cannot alias (3*79 < 256), so the bispectrum equals the 360^3 one.
Also stores pySpectrum-convention shell P0 (for its Poisson shot-noise term) and nbar.

Usage: python gpu_bk_producer.py <set> <first> <last> [--axis 2] [--queue DIR] [--maxq 8]
"""
import argparse
import os
import time

import numpy as np
from pyspectrum import pyspectrum as pySpec

from neutrino_sbi.io import QUIJOTE_ROOT, halo_dir, read_halos, to_redshift_space

ap = argparse.ArgumentParser()
ap.add_argument("set"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
ap.add_argument("--axis", type=int, default=2)
ap.add_argument("--queue", default=os.path.join(QUIJOTE_ROOT, "gpu_queue"))
ap.add_argument("--maxq", type=int, default=8)
ap.add_argument("--force", action="store_true", help="queue even if a B0 result exists (validation)")
ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nworkers", type=int, default=1)
args = ap.parse_args()

L, N, M, STEP, NMAX = 1000.0, 360, 256, 3, 26
os.makedirs(args.queue, exist_ok=True)
outdir = os.path.join(QUIJOTE_ROOT, "stats", args.set, f"bk_ax{args.axis}")

n = np.fft.fftfreq(N, 1.0 / N).astype(int)
keep = np.abs(n) < M // 2
pos_idx = np.where(n[keep] < 0, n[keep] + M, n[keep])
nk = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2)
shell = (nk / STEP + 0.5).astype(int)          # pySpectrum binning
kf = 2 * np.pi / L

for i in range(args.first + args.worker, args.last + 1, args.nworkers):
    tag = f"{args.set}__{i}__ax{args.axis}"
    if (not args.force and os.path.exists(os.path.join(outdir, f"{i}.npz"))) or os.path.exists(os.path.join(args.queue, tag + ".npz")):
        continue
    if not os.path.exists(os.path.join(halo_dir(args.set, i), "groups_004", "group_tab_004.0")):
        continue
    while len([f for f in os.listdir(args.queue) if f.endswith(".npz")]) >= args.maxq:
        time.sleep(2)
    try:
        cat = read_halos(args.set, i)
    except (ValueError, OSError, IndexError) as e:
        print(tag, "skipped:", e, flush=True); continue
    pos = to_redshift_space(cat, axis=args.axis)
    xyz = np.ascontiguousarray(pos.astype(np.float64).T)
    dk = pySpec.reflect_delta(pySpec.FFT_periodic(xyz, Lbox=L, Ngrid=N, fft="pyfftw"), Ngrid=N)  # complex64 (N,N,N)
    nbar = len(pos) / L ** 3
    p2 = np.abs(dk) ** 2
    p0raw = np.array([p2[shell == j].mean() for j in range(1, NMAX + 1)])
    p0 = p0raw * (2 * np.pi) ** 3 / kf ** 3 - 1.0 / nbar    # pySpectrum convention (shot-noise subtracted)
    small = np.zeros((M, M, M), np.complex64)
    small[np.ix_(pos_idx, pos_idx, pos_idx)] = dk[np.ix_(keep, keep, keep)]
    field = np.fft.ifftn(small).real.astype(np.float32)
    tmp = os.path.join(args.queue, tag + ".tmp.npz")
    np.savez(tmp, field=field, p0=p0, nbar=nbar, nhalo=len(pos))
    os.replace(tmp, os.path.join(args.queue, tag + ".npz"))
    print(tag, "queued", flush=True)
