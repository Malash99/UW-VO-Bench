r"""
Phase A verdict table (Stage 9): collects exp_173-177 metrics and applies the
PRE-REGISTERED GO/NO-GO criteria (written before any result was seen):

  GO  =  on ALL val seqs:
         exp_176 residual scale in [0.9, 1.1]
     AND exp_176 SE(3) ATE < exp_173 SE(3) ATE
     AND exp_175 fails (residual scale outside [0.8, 1.25] or erratic windows)
     AND exp_176 <= exp_174 on |scale-1| (distillation adds value over
         zero-shot foundation depth)

Usage:  python -m src.distill.eval_phaseA
"""

import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
POC = ROOT / "results" / "distill_poc"

ROWS = [
    ("exp_173", "DROID raw (no anchor)", POC / "exp_173_droid_raw"),
    ("exp_174", "DAv2 zero-shot anchor", POC / "exp_174_anchor_da2"),
    ("exp_175", "CONTROL student anchor", POC / "exp_175_anchor_exp_175"),
    ("exp_176", "TREATMENT student anchor", POC / "exp_176_anchor_exp_176"),
    ("exp_177", "SGM stereo-at-test anchor", POC / "exp_177_anchor_sgbm"),
]


def collect():
    table = {}
    for exp, label, d in ROWS:
        per_seq = {}
        if exp == "exp_173":
            for seq_dir in sorted(d.glob("seq_*")):
                m = json.load(open(seq_dir / "metrics.json"))
                per_seq[seq_dir.name] = {
                    "scale": m["scale"], "se3_ate": m["ate_se3_rmse"],
                    "sim3_ate": m["ate_sim3_rmse"]}
        else:
            p = d / "anchor_metrics.json"
            if not p.exists():
                continue
            for seq, m in json.load(open(p))["results"].items():
                if "error" in m:
                    per_seq[seq] = {"error": m["error"]}
                else:
                    per_seq[seq] = {
                        "scale": m["residual_scale_after_anchor"],
                        "se3_ate": m["ate_se3_rmse"],
                        "sim3_ate": m["ate_sim3_rmse_ref"],
                        "anchor_s": m["anchor_scale_global"],
                        "win_spread": m["anchor_scale_window_spread"]}
        table[exp] = {"label": label, "per_seq": per_seq}
    return table


def verdict(table):
    seqs = sorted(table.get("exp_173", {}).get("per_seq", {}))
    checks, ok = [], True

    def get(exp, seq, key):
        e = table.get(exp, {}).get("per_seq", {}).get(seq, {})
        return e.get(key)

    for seq in seqs:
        s176 = get("exp_176", seq, "scale")
        c1 = s176 is not None and 0.9 <= s176 <= 1.1
        a176, a173 = get("exp_176", seq, "se3_ate"), get("exp_173", seq, "se3_ate")
        c2 = a176 is not None and a173 is not None and a176 < a173
        s175 = get("exp_175", seq, "scale")
        w175 = get("exp_175", seq, "win_spread")
        c3 = (s175 is None or not (0.8 <= s175 <= 1.25)
              or (w175 is not None and w175 > 0.3))
        s174 = get("exp_174", seq, "scale")
        c4 = (s176 is not None and s174 is not None
              and abs(s176 - 1) <= abs(s174 - 1))
        checks.append({"seq": seq, "treatment_scale_in_band": c1,
                       "treatment_beats_raw_se3": c2, "control_fails": c3,
                       "beats_foundation": c4})
        ok = ok and c1 and c2 and c3 and c4
    return ("GO" if ok and seqs else "NO-GO"), checks


def main():
    table = collect()
    seqs = sorted(table.get("exp_173", {}).get("per_seq", {}))
    if not seqs:
        print("exp_173 results missing -- run scripts/run_droid_osl12.py first")
        sys.exit(1)

    print(f"\n{'exp':8s} {'method':28s}" + "".join(
        f"  {s}: scale / SE3-ATE" for s in seqs))
    for exp, info in table.items():
        cells = []
        for s in seqs:
            e = info["per_seq"].get(s, {})
            if "error" in e:
                cells.append("  FAILED".ljust(24))
            elif e:
                cells.append(f"  {e['scale']:.3f} / {e['se3_ate']:.3f} m".ljust(24))
            else:
                cells.append("  --".ljust(24))
        print(f"{exp:8s} {info['label']:28s}" + "".join(cells))

    v, checks = verdict(table)
    print(f"\nPRE-REGISTERED VERDICT: {v}")
    for c in checks:
        print(" ", c)
    json.dump({"verdict": v, "checks": checks, "table": table},
              open(POC / "phaseA_verdict.json", "w"), indent=2)
    print(f"-> {POC / 'phaseA_verdict.json'}")


if __name__ == "__main__":
    main()
