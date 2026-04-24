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
    W = 125
    print(f"\n{'='*W}")
    print(f"{'ID':<10} {'Model':<12} {'Dataset':<22} {'ATE(m)':>8} {'Rel ATE%':>9} {'TrajLen':>8} {'Scale':>7} {'RPE_t':>7} {'RPE_r':>8} {'Track%':>7} {'FPS':>5}")
    print(f"{'='*W}")

    for exp in experiments:
        s = exp["summary"]
        ate   = s.get("ate_rmse_mean",     s.get("ate_rmse", None))
        rel   = s.get("relative_ate_pct_mean", s.get("relative_ate_pct", None))
        tlen  = s.get("trajectory_length_m", None)
        scale = s.get("scale_mean",        s.get("scale", None))
        rpe_t = s.get("rpe_trans_mean",    None)
        rpe_r = s.get("rpe_rot_mean",      None)
        track = s.get("tracking_rate",     None)
        fps   = s.get("fps_mean",          s.get("fps", None))

        def f(v, w, dec=4):
            return f"{v:>{w}.{dec}f}" if isinstance(v, (int, float)) else f"{'—':>{w}}"

        print(f"{exp['id']:<10} {exp['model'][:12]:<12} {exp['dataset'][:22]:<22} "
              f"{f(ate,8,3)} {f(rel,9,2)} {f(tlen,8,1)} {f(scale,7,3)} "
              f"{f(rpe_t,7,4)} {f(rpe_r,8,3)} {f(track,7,1)} {f(fps,5,1)}")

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
