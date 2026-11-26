"""Per-simulation comparison of emcee DE vs long stretch chains (resampled_B_cmpDE_* vs resampled_B_cmpST_*)."""
import json, sys
import numpy as np
tag = sys.argv[1]
d = f"runs/nle/{tag}"
out = {}
for c in ["fiducial_ZA", "Mnu_p", "Mnu_pp", "Mnu_ppp"]:
    try:
        de = json.loads(str(np.load(f"{d}/resampled_B_cmpDE_{c}.npz")["rows"])); st = json.loads(str(np.load(f"{d}/resampled_B_cmpST_{c}.npz")["rows"]))
    except FileNotFoundError:
        continue
    r = {}
    for k, f in [("sigma", lambda x: x["std"]), ("mean", lambda x: x["mean"]), ("q2.5", lambda x: x["q"][0]), ("q16", lambda x: x["q"][1]),
                 ("q84", lambda x: x["q"][3]), ("q97.5", lambda x: x["q"][4])]:
        a = np.array([f(x) for x in de]); b = np.array([f(x) for x in st])
        rel = (a - b) / np.array([x["std"] for x in st])      # difference in units of the posterior sigma
        r[k] = {"DE_mean": round(float(a.mean()), 4), "ST_mean": round(float(b.mean()), 4), "max_|diff|/sigma": round(float(np.abs(rel).max()), 3)}
    r["n_over_tau_DE"] = [round(x["n_over_tau"], 1) for x in de]; r["n_over_tau_ST"] = [round(x["n_over_tau"], 1) for x in st]
    out[c] = r
print(json.dumps(out, indent=1))
json.dump(out, open(f"{d}/compare_moves.json", "w"), indent=1)
