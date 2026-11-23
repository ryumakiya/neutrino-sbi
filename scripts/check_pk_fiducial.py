"""Measure redshift-space P0, P2 of a few Quijote fiducial halo catalogues (z=0, M>3.2e13)."""
import sys
import numpy as np
from neutrino_sbi.io import read_halos, to_redshift_space
from neutrino_sbi.statistics import power_multipoles

reals = [int(r) for r in sys.argv[1:]] or [0]
out = []
for r in reals:
    cat = read_halos("fiducial", r)
    pos = to_redshift_space(cat, axis=2)
    k, p0, p2, p4, nm = power_multipoles(pos)
    out.append(np.stack([p0, p2]))
    print(f"real {r}: Nhalo={len(cat.mass)}  nbar={len(cat.mass)/1e9:.3e}")
out = np.array(out)
mean = out.mean(0)
for kk in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
    i = np.argmin(abs(k - kk))
    print(f"k={k[i]:.3f}  P0={mean[0,i]:.4e}  P2={mean[1,i]:.4e}")
np.save("/mnt/d_drive/quijote_data/samples/check_pk_fiducial.npy", {"k": k, "P": out, "reals": reals})
