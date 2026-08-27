"""
Append exp_190-197 (TartanVO scale-free re-run + barometer anchor) to results/experiment_log.json,
taking every metric from results/canonical/benchmark_rescored.csv (the paper's single source of truth)
and runtime from the per-run metrics.json files.  Idempotent: existing entries with the same id are replaced.

Usage: python scripts/append_paper_v1_log.py
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "experiment_log.json"
CSV = ROOT / "results" / "canonical" / "benchmark_rescored.csv"

CELLS = {  # exp_id -> (enhancement label, results dir, reproduce command)
    "exp_190": ("raw", "tartanvo_sf_mclab_raw",
                "python scripts/run_tartanvo_mclab.py --all --undistort --no-gt-scale --results-subdir tartanvo_sf_mclab_raw"),
    "exp_191": ("CLAHE", "tartanvo_sf_mclab_clahe", "python scripts/run_tartanvo_enhanced.py --enhance clahe --no-gt-scale"),
    "exp_192": ("HE+Denoise", "tartanvo_sf_mclab_he_denoise", "python scripts/run_tartanvo_enhanced.py --enhance he_denoise --no-gt-scale"),
    "exp_193": ("CLAHE+Sharpen", "tartanvo_sf_mclab_clahe_sharpen", "python scripts/run_tartanvo_enhanced.py --enhance clahe_sharpen --no-gt-scale"),
    "exp_194": ("FUnIE-GAN", "tartanvo_sf_mclab_funiegan",
                "python scripts/run_tartanvo_mclab.py --all --undistort --no-gt-scale --images-subdir images_funiegan --results-subdir tartanvo_sf_mclab_funiegan"),
    "exp_195": ("U-Shape", "tartanvo_sf_mclab_ushape",
                "python scripts/run_tartanvo_mclab.py --all --undistort --no-gt-scale --images-subdir images_ushape --results-subdir tartanvo_sf_mclab_ushape"),
    "exp_196": ("Semi-UIR", "tartanvo_sf_mclab_semiuir",
                "python scripts/run_tartanvo_mclab.py --all --undistort --no-gt-scale --images-subdir images_semiuir --results-subdir tartanvo_sf_mclab_semiuir"),
    "exp_197": ("raw", "depth_anchor/exp_197", "python scripts/run_depth_anchor.py --exp-id exp_197 --seq all"),
}


def main():
    rows = {(r["exp_id"], r["seq"]): r for r in csv.DictReader(open(CSV))}
    log = json.load(open(LOG))
    entries = log if isinstance(log, list) else log["experiments"]
    by_id = {e["id"]: i for i, e in enumerate(entries)}
    for exp, (enh, rdir, cmd) in CELLS.items():
        summary = {}
        for seq in ("mclab_1", "mclab_2"):
            r = rows.get((exp, seq))
            if not r or r["status"] in ("NO_DATA", "NO_GT", "ERROR"):
                summary[f"{seq}_status"] = "PENDING"
                continue
            tag = seq.replace("_", "")
            summary[f"status_{tag}"] = r["status"]
            for k_csv, k_log in (("ate_sim3_rmse", "ate_sim3_rmse"), ("ate_se3_rmse", "ate_se3_rmse"), ("scale", "scale"),
                                 ("rpe_trans_1s", "rpe_trans_1s"), ("rpe_rot_1s", "rpe_rot_deg_1s"), ("time_yield", "time_yield"),
                                 ("gt_coverage", "gt_coverage"), ("pose_rate_hz", "pose_rate_hz"), ("n_matched", "n_matched")):
                try:
                    summary[f"{k_log}_{tag}"] = round(float(r[k_csv]), 4)
                except (TypeError, ValueError):
                    pass
            m = ROOT / "results" / rdir / seq / "metrics.json"
            if m.exists():
                mj = json.load(open(m))
                if "fps" in mj:
                    summary[f"fps_{tag}"] = mj["fps"]
        is_anchor = exp == "exp_197"
        entry = {
            "id": exp,
            "date": str(date.today()),
            "model": "TartanVO (scale-free) + barometer-Z anchor" if is_anchor else "TartanVO (scale-free)",
            "dataset": "NTNU MCLab (mclab_1, mclab_2)",
            "sequences": ["mclab_1", "mclab_2"],
            "stage": "Paper v1 (JIRS) — corrected TartanVO baseline" if not is_anchor else "Paper v1 (JIRS) — depth anchoring",
            "modifications": "None to the network. Inference WITHOUT the GT per-frame motion norm (`--no-gt-scale`): the "
                             "legacy runs (exp_002-007d) passed ||dt_gt|| as `motion`, which TartanVO.py uses to rescale "
                             "its translation -> GT speed leakage. See paper_assets/reports/audit_2026-08-27.md."
                             + (" Post-hoc: VO z replaced by barometer depth (gain fitted against pGT z); x,y untouched." if is_anchor else ""),
            "weights": "tartanvo_1914.pkl",
            "preprocessing": f"Fisheye undistortion (underwater Kalibr) + {enh} enhancement; centre crop 640x448",
            "scale_source": "None (scale-free monocular)" if not is_anchor else "Barometer depth on z only",
            "hardware": "RTX 5060 Ti 16GB, i5-14400F",
            "results_dir": f"results/{rdir}",
            "gt_note": "Reference is the ReAqROVIO baseline trajectory (pseudo-GT); metrics via scripts/rescore_benchmark.py",
            "summary": summary,
            "key_findings": [
                "TartanVO's own scale is ~0.05 (estimate ~20x too large); legacy scale ~0.84-0.94 was the injected GT norm.",
                "Sim(3) shape error comparable to the legacy runs; SE(3) error ~100 m (scale-dominated); status SCALEOUT (dagger) in paper tables.",
            ] + (["Anchoring reduces the Sim(3) shape error but leaves SE(3) ~90 m: x,y keep the wrong scale."] if is_anchor else []),
            "reproduce_command": cmd + " && python scripts/rescore_benchmark.py --only " + exp,
        }
        if exp in by_id:
            entries[by_id[exp]] = entry
        else:
            entries.append(entry)
    json.dump(log, open(LOG, "w"), indent=2)
    print(f"log now has {len(entries)} entries")


if __name__ == "__main__":
    main()
