"""Compare PolyBin3D (JAX/GPU) B0 with pySpectrum on Quijote fiducial/0 (z=0, RSD along z).

Run in the `polybin` env. Inputs (made with the neutrino-sbi env):
  samples/fid0_delta_pyspectrum_real.npy : pySpectrum's own gridded field (quartic+interlacing), real space
  samples/fid0_delta_pylians_tsc.npy     : Pylians TSC overdensity (no interlacing)
  samples/bk_fid0_mine.npy               : pySpectrum B0 (Nmax=40) of the same catalogue
Binning matches pySpectrum: shells |n| in [3j-1.5, 3j+1.5) k_f, j=1..26 (k <= 0.5 h/Mpc).
Usage: python compare_polybin.py <field: pyspectrum|tsc> [gridsize]
"""
import sys
import time

import numpy as np
import PolyBin3D as pb

S = "/mnt/d_drive/quijote_data/samples/"
field = sys.argv[1]
L = 1000.0
N = int(sys.argv[2]) if len(sys.argv) > 2 else 360  # 256 is exact for k<=0.5 (no aliasing of k1+k2+k3)
kf = 2 * np.pi / L
edges = kf * (3 * np.arange(1, 28) - 1.5)  # 27 edges -> 26 bins, centres 3j k_f

if field == "pyspectrum":
    fn = "fid0_delta_pyspectrum_real.npy" if N == 360 else f"fid0_delta_pyspectrum_real_{N}.npy"
    delta = np.load(S + fn).astype(np.float64)  # Fourier-truncated copy for N<360
    window = "none"   # pySpectrum's fcomb already deconvolves its window
else:
    delta = np.load(S + "fid0_delta_pylians_tsc.npy").astype(np.float64)
    window = "tsc"

base = pb.PolyBin3D([L] * 3, [N] * 3, boxcenter=[0, 0, 0], pixel_window=window,
                    backend="jax", sightline="global")
bspec = pb.BSpec(base, edges, lmax=0, mask=None, applySinv=None, Pk_fid=None)

t0 = time.time()
bspec.compute_fisher_ideal(discreteness_correction=False)
t1 = time.time()
b0 = bspec.Bk_ideal(delta, discreteness_correction=False)["b0"]
t2 = time.time()
print(f"PolyBin3D: normalisation {t1 - t0:.1f} s (once), per-field B0 {t2 - t1:.1f} s, N_tri={len(b0)}")

# match triangles with pySpectrum (k1>=k2>=k3 there, k1<=k2<=k3 here)
ref = np.load(S + "bk_fid0_mine.npy", allow_pickle=True).item()
ks = np.rint(bspec.get_ks() / kf).astype(int)  # (3, N_tri) in units of k_f, ascending
key_pb = {tuple(t): i for i, t in enumerate(ks.T)}
raw_ref = ref["b123"] + ref["b123_sn"]          # pySpectrum before shot-noise subtraction
sel, idx = [], []
for j, t in enumerate(zip(ref["i_k3"], ref["i_k2"], ref["i_k1"])):
    if t in key_pb:
        sel.append(j); idx.append(key_pb[t])
sel, idx = np.array(sel), np.array(idx)
a, b = b0[idx], raw_ref[sel]
amp = np.median(a / b)
rel = a / (amp * b) - 1
print(f"matched {len(sel)} / {len(b0)} triangles; overall amplitude ratio PB/pySpec = {amp:.4e}")
print("relative difference after removing overall amplitude: "
      f"median {np.median(rel):+.2e}, 16-84% [{np.percentile(rel,16):+.2e}, {np.percentile(rel,84):+.2e}], "
      f"max |.| {np.max(abs(rel)):.2e}")
kmaxside = ks[:, idx].max(0) * kf
for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]:
    m = (kmaxside > lo) & (kmaxside <= hi)
    if m.any():
        print(f"  k_max side in ({lo},{hi}]: n={m.sum():4d}  median {np.median(rel[m]):+.2e}  max|.| {np.max(abs(rel[m])):.2e}")
np.savez(S + f"polybin_vs_pyspectrum_{field}_{N}.npz", b0_pb=a, b_ref=b, rel=rel, ks=ks[:, idx])
