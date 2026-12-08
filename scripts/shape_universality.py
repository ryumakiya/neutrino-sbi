"""Is the shape of the whitened residual of t the same at different parameter points? (no training)
If so, a non-Gaussian shape could be learned once from all simulations pooled and combined with a parameter-dependent
mean and covariance. Points: the 4 ZA sets (realizations 0-499 x 3 axes), fiducial 2LPT (15,000, z axis), and the
10 LCDM +/- sets (500 x 3 axes). At each point: z = L^-1 (t - mean) with L the Cholesky factor of that point's
covariance; per-component skewness / excess kurtosis with realization-bootstrap errors.
Usage: python shape_universality.py <stat>  -> runs/diag_none/shape_universality_<stat>.json"""
import json, os, sys
import numpy as np, torch
from scipy import stats as ss
from neutrino_sbi.compression import MLPCompressor
from neutrino_sbi.datasets import load_official
torch.set_num_threads(2)
st = sys.argv[1]; root = os.path.join(os.path.dirname(__file__), "..")
run = os.path.join(root, "runs", "nle", f"{st}_mlp_wfixed_local300_asinh_planck")
stats = {"pk": ("pk",), "bk": ("bk",), "pkbk": ("pk", "bk")}[st]
C = torch.load(os.path.join(run, "compressor.pt"), weights_only=False)
net = MLPCompressor(C["feat_mu"].shape[0], 7); net.load_state_dict(C["net"]); net.eval()
scale = np.median(np.abs(load_official("fiducial", range(1000), (2,), stats)), 0)
def t_of(c, idx, axes=(0, 1, 2)):
    X = np.arcsinh(load_official(c, idx, axes, stats) / scale)
    with torch.no_grad():
        return net(torch.as_tensor((X - C["feat_mu"]) / C["feat_sd"], dtype=torch.float32)).numpy()
pts = {c: (t_of(c, range(150, 500)), 3) for c in ("fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp")}   # 0-149: compressor training
for p in ("Om", "Ob2", "h", "ns", "s8"):
    for s in ("_p", "_m"):
        pts[p + s] = (t_of(p + s, range(500)), 3)
pts["fiducial_2LPT"] = (np.load(os.path.join(run, "gauss_cache.npz"))["t_cov"], 1)
rng = np.random.default_rng(0); out = {}
for c, (t, na) in pts.items():
    zt = np.linalg.solve(np.linalg.cholesky(np.cov(t, rowvar=False)), (t - t.mean(0)).T).T
    nr = len(zt) // na; zz = zt[: nr * na].reshape(nr, na, 7)
    B = rng.integers(0, nr, size=(1000, nr))
    bs = np.array([np.r_[ss.skew(zz[b].reshape(-1, 7), axis=0), ss.kurtosis(zz[b].reshape(-1, 7), axis=0)] for b in B])
    out[c] = {"n": len(zt), "skew": ss.skew(zt, axis=0).round(3).tolist(), "skew_se": bs[:, :7].std(0).round(3).tolist(),
              "exkurt": ss.kurtosis(zt, axis=0).round(3).tolist(), "exkurt_se": bs[:, 7:].std(0).round(3).tolist()}
    print(f"{c:14s} n={len(zt):5d} skew {np.round(out[c]['skew'], 2)} (se~{np.mean(out[c]['skew_se']):.2f})  exkurt {np.round(out[c]['exkurt'], 2)}", flush=True)
# consistency with a common shape: chi2 of each point's skewness vector about the precision-weighted mean
S = np.array([out[c]["skew"] for c in pts]); E = np.array([out[c]["skew_se"] for c in pts])
w = 1 / E ** 2; mbar = (w * S).sum(0) / w.sum(0)
chi2 = (((S - mbar) / E) ** 2).sum(0); dof = len(pts) - 1
out["common_skew"] = mbar.round(3).tolist(); out["chi2_per_component"] = chi2.round(1).tolist(); out["dof"] = dof
out["p_per_component"] = [float(ss.chi2.sf(x, dof)) for x in chi2]
print("common skew", mbar.round(2), "chi2", chi2.round(1), "dof", dof, "p", np.round(out["p_per_component"], 3), flush=True)
json.dump(out, open(os.path.join(root, "runs", "diag_none", f"shape_universality_{st}.json"), "w"), indent=1)
