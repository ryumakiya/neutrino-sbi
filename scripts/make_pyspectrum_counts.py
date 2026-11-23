"""Create pySpectrum's triangle-count cache for a smaller Nmax by slicing the shipped Nmax=40 file.

counts[i,j,l] (number of closed triangles per shell triplet) does not depend on Nmax,
so the Nmax=N table is the [:N,:N,:N] block of the Nmax=40 table. pySpectrum would
otherwise recompute it with a (105, 360^3) complex array (73 GB).
Usage: python make_pyspectrum_counts.py 26
"""
import os
import sys

import numpy as np
from scipy.io import FortranFile
from pyspectrum import dat_dir

nmax = int(sys.argv[1])
src = os.path.join(dat_dir(), "counts.Ngrid360.Nmax40.Ncut3.step3.pyfftw")
dst = os.path.join(dat_dir(), f"counts.Ngrid360.Nmax{nmax}.Ncut3.step3.pyfftw")
f = FortranFile(src, "r"); c40 = f.read_reals().reshape(40, 40, 40); f.close()
c = np.ascontiguousarray(c40[:nmax, :nmax, :nmax])
f = FortranFile(dst, "w"); f.write_record(c); f.close()
print("wrote", dst)
