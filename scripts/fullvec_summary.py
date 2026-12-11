"""Summarize runs/fullvec/gauss_*.json (stage 3-4) into runs/fullvec/gauss_summary.md for the worklog."""
import glob, json, os, sys
import numpy as np
root = os.path.join(os.path.dirname(__file__), ".."); od = os.path.join(root, "runs", "fullvec")
P = ["Om", "Ob", "h", "ns", "s8", "Mnu"]
L = ["### 全データベクトル(2,056 次元)のガウス尤度の推論(自動追記、scripts/fullvec_gauss.py)", "",
     "真値を固定した ZA 4 点(実現 400–499、z 方向)、設定 B(Planck、中心ずらし)。平均は局所エミュレータ(ZA 平均の Mν 補間 + ±セットの一次微分)。共分散 C = D R D(R は 2LPT 15,000 本の相関、Hartlap 込み)。",
     "各点: 68% 被覆率(Ωm, Ωb, h, ns, σ8, Mν) / 事後平均のずれ(σ 単位、試験の平均)。", ""]
for f in sorted(glob.glob(os.path.join(od, "gauss_*.json"))):
    r = json.load(open(f)); name = os.path.basename(f)[:-5]
    acc = r.get("emulator_accuracy", {})
    L.append(f"- {name}(logdet {'あり' if r['logdet'] else 'なし'}): エミュレータの誤差 rms " + ", ".join(f"{v['rms_bias_over_sigma']:.3f}σ" for v in acc.values()))
    for c, v in r["sets"].items():
        n = len(v["rows"])
        L.append(f"  - {c}(n={n}): 68% " + ", ".join(f"{x:.2f}" for x in v["cov68"]) + " / 95% " + ", ".join(f"{x:.2f}" for x in v["cov95"])
                 + " / ずれ " + ", ".join(f"{x:+.2f}" for x in v["mean_shift_over_sigma"]) + f"(N/τ 最小 {v['min_n_over_tau']:.0f})")
open(os.path.join(od, "gauss_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
