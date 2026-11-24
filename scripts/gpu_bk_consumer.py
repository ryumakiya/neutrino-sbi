"""Consumer for GPU B0 (run in the `polybin` env): PolyBin3D Bk_ideal on the queued 256^3 fields.

Units: boxsize = 2*pi so k is in units of k_f; bin edges 3j-1.5 (j=1..26) are then exact in
floating point, so the triangle selection (bin centres 3j, |k1-k2|<=k3<=k1+k2) has no rounding
loss and reproduces pySpectrum's 1898 triangles. One process, one JIT compile (+ persistent cache).
Output per realisation: stats/<set>/bk_ax<axis>/<i>.npz with i_k1>=i_k2>=i_k3 (pySpectrum order),
b123 (shot-noise subtracted, pySpectrum normalisation), b123_sn, b_raw_pb.

Usage: python gpu_bk_consumer.py --amp AMP [--queue DIR] [--idle-exit 600]
"""
import argparse
import os
import time

import jax
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--queue", default="/mnt/d_drive/quijote_data/gpu_queue")
ap.add_argument("--root", default="/mnt/d_drive/quijote_data")
ap.add_argument("--amp", type=float, default=None, help="PolyBin3D->pySpectrum raw-B factor; None = calibration mode")
ap.add_argument("--idle-exit", type=float, default=900)
args = ap.parse_args()
jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax_polybin"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 10)
import PolyBin3D as pb  # noqa: E402

M, NMAX = 256, 26
edges = 3.0 * np.arange(1, NMAX + 2) - 1.5
base = pb.PolyBin3D([2 * np.pi] * 3, [M] * 3, boxcenter=[0, 0, 0], pixel_window="none",
                    backend="jax", sightline="global")
bs = pb.BSpec(base, edges, lmax=0, Pk_fid=None)
fishf = os.path.join(args.root, "gpu_queue_fisher_256.npy")
if os.path.exists(fishf):
    fish = np.load(fishf)
    bs.discreteness_correction = False  # attribute normally set by compute_fisher_ideal
else:
    fish = bs.compute_fisher_ideal(discreteness_correction=False); np.save(fishf, fish)
ks = np.rint(bs.get_ks()).astype(int)              # ascending k1<=k2<=k3, in k_f units
print("N triangles:", ks.shape[1], flush=True)
j1, j2, j3 = ks[2] // 3, ks[1] // 3, ks[0] // 3     # descending shell indices (pySpectrum order)

last = time.time()
while True:
    files = sorted(f for f in os.listdir(args.queue) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    if not files:
        if time.time() - last > args.idle_exit:
            break
        time.sleep(3); continue
    f = files[0]; path = os.path.join(args.queue, f)
    setname, i, ax = f[:-4].split("__")
    d = np.load(path)
    t0 = time.time()
    b = np.asarray(bs.Bk_ideal(d["field"].astype(np.float64), fish_ideal=fish, discreteness_correction=False)["b0"])
    out = {"i_k1": ks[2], "i_k2": ks[1], "i_k3": ks[0], "b_raw_pb": b, "nhalo": int(d["nhalo"])}
    if args.amp is not None:
        p0, nbar = d["p0"], float(d["nbar"])
        sn = (p0[j1 - 1] + p0[j2 - 1] + p0[j3 - 1]) / nbar + 1.0 / nbar ** 2
        out.update(b123=b / args.amp - sn, b123_sn=sn, p0k1=p0[j1 - 1], p0k2=p0[j2 - 1], p0k3=p0[j3 - 1])
        od = os.path.join(args.root, "stats", setname, ax.replace("ax", "bk_ax")); os.makedirs(od, exist_ok=True)
        np.savez(os.path.join(od, f"{i}.npz.tmp.npz"), **out); os.replace(os.path.join(od, f"{i}.npz.tmp.npz"), os.path.join(od, f"{i}.npz"))
    else:
        np.savez(os.path.join(args.root, "samples", f"pbcal_{setname}_{i}.npz"), **out, p0=d["p0"], nbar=d["nbar"])
    os.remove(path)
    print(f, f"{time.time()-t0:.1f} s", flush=True)
    last = time.time()
