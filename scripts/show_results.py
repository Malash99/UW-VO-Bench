"""
Show all experiment results in a formatted summary.

Usage:
    python scripts/show_results.py                    # Show all experiments
    python scripts/show_results.py --model TartanVO   # Filter by model
    python scripts/show_results.py --dataset NTNU     # Filter by dataset keyword
    python scripts/show_results.py --stage 1          # Filter by stage number
    python scripts/show_results.py --table             # Compact comparison table
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
LOG_FILE = PROJECT_ROOT / "results" / "experiment_log.json"


def load_log():
    if not LOG_FILE.exists():
        print("No experiment log found.")
        return []
    with open(LOG_FILE) as f:
        return json.load(f)


def show_experiment(exp, verbose=True):
    """Pretty-print one experiment."""
    print(f"\n{'='*70}")
    print(f"  {exp['id']}  |  {exp['model']} on {exp['dataset']}  |  {exp['date']}")
    print(f"{'='*70}")
    print(f"  Stage:          {exp['stage']}")
    print(f"  Modifications:  {exp['modifications']}")
    print(f"  Sequences:      {len(exp['sequences'])} ({', '.join(exp['sequences'][:5])}{'...' if len(exp['sequences']) > 5 else ''})")
    print(f"  Results dir:    {exp['results_dir']}")
    print(f"  Script:         {exp['script']}")

    s = exp["summary"]
    print(f"\n  --- Metrics ---")
    for k, v in s.items():
        if isinstance(v, float):
            print(f"  {k:25s} {v:.4f}")
        else:
            print(f"  {k:25s} {v}")

    if verbose and "key_findings" in exp:
        print(f"\n  --- Key Findings ---")
        for f in exp["key_findings"]:
            print(f"  - {f}")


def show_comparison_table(experiments):
    """Show compact comparison table across all experiments."""
    # Column widths
    C = {"id":10, "model":28, "dataset":16, "ate":8, "rel":9, "tlen":8,
         "scale":7, "rpe_t":7, "rpe_r":8, "track":7, "fps":5}
    W = sum(C.values()) + len(C) - 1

    def f(v, w, dec=3):
        return f"{v:>{w}.{dec}f}" if isinstance(v, (int, float)) else f"{'n/a':>{w}}"

    hdr = (f"{'ID':<{C['id']}} {'Model':<{C['model']}} {'Dataset':<{C['dataset']}}"
           f" {'ATE(m)':>{C['ate']}} {'RelATE%':>{C['rel']}} {'Traj(m)':>{C['tlen']}}"
           f" {'Scale':>{C['scale']}} {'RPE_t':>{C['rpe_t']}} {'RPE_r(d)':>{C['rpe_r']}}"
           f" {'Track%':>{C['track']}} {'FPS':>{C['fps']}}")

    print(f"\n{'='*W}")
    print(hdr)
    print(f"{'='*W}")

    for exp in experiments:
        s     = exp["summary"]
        ate   = s.get("ate_rmse_mean",         s.get("ate_rmse"))
        rel   = s.get("relative_ate_pct_mean", s.get("relative_ate_pct"))
        tlen  = s.get("trajectory_length_m")
        scale = s.get("scale_mean",            s.get("scale"))
        rpe_t = s.get("rpe_trans_mean")
        rpe_r = s.get("rpe_rot_mean")
        track = s.get("tracking_rate")
        fps   = s.get("fps_mean",              s.get("fps"))

        row = (f"{exp['id']:<{C['id']}} {exp['model']:<{C['model']}} "
               f"{exp['dataset']:<{C['dataset']}}"
               f" {f(ate,  C['ate'],  3)}"
               f" {f(rel,  C['rel'],  2)}"
               f" {f(tlen, C['tlen'], 1)}"
               f" {f(scale,C['scale'],3)}"
               f" {f(rpe_t,C['rpe_t'],4)}"
               f" {f(rpe_r,C['rpe_r'],3)}"
               f" {f(track,C['track'],1)}"
               f" {f(fps,  C['fps'],  1)}")
        print(row)

    print(f"{'='*W}")


def main():
    parser = argparse.ArgumentParser(description="Show UW-VO-Bench experiment results")
    parser.add_argument("--model", type=str, help="Filter by model name")
    parser.add_argument("--dataset", type=str, help="Filter by dataset keyword")
    parser.add_argument("--stage", type=int, help="Filter by stage number")
    parser.add_argument("--table", action="store_true", help="Show compact comparison table")
    parser.add_argument("--id", type=str, help="Show specific experiment by ID")
    args = parser.parse_args()

    experiments = load_log()
    if not experiments:
        return

    # Apply filters
    if args.model:
        experiments = [e for e in experiments if args.model.lower() in e["model"].lower()]
    if args.dataset:
        experiments = [e for e in experiments if args.dataset.lower() in e["dataset"].lower()]
    if args.stage:
        experiments = [e for e in experiments if f"Stage {args.stage}" in e["stage"]]
    if args.id:
        experiments = [e for e in experiments if e["id"] == args.id]

    if not experiments:
        print("No experiments match the filters.")
        return

    print(f"\nFound {len(experiments)} experiment(s)")

    if args.table:
        show_comparison_table(experiments)
    else:
        for exp in experiments:
            show_experiment(exp)

    # Also show per-sequence details if single experiment with individual metrics
    if len(experiments) == 1 and not args.table:
        exp = experiments[0]
        results_dir = PROJECT_ROOT / exp["results_dir"]
        metric_files = sorted(results_dir.glob("*_metrics.json"))
        if len(metric_files) > 1:
            print(f"\n  --- Per-Sequence Results ({len(metric_files)} sequences) ---")
            print(f"  {'Sequence':<20} {'ATE RMSE':>10} {'Scale':>8} {'RPE Trans':>10} {'RPE Rot':>10} {'FPS':>6}")
            print(f"  {'-'*70}")
            for mf in metric_files:
                with open(mf) as f:
                    m = json.load(f)
                seq = mf.stem.replace("_metrics", "")
                ate = m.get("ate", {})
                rpe = m.get("rpe", {})
                print(f"  {seq:<20} {ate.get('rmse', 0):>10.4f} {ate.get('scale', 0):>8.4f} "
                      f"{rpe.get('trans_rmse', 0):>10.4f} {rpe.get('rot_rmse', 0):>10.4f} "
                      f"{m.get('fps', 0):>6.1f}")


if __name__ == "__main__":
    main()
