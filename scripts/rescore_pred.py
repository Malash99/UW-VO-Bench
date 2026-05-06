"""
Re-score an existing pred_poses.txt against gt_poses_matched.txt with both
Sim(3) ATE (scale absorbed) and SE(3) ATE (scale NOT absorbed).

Use this after metric-scale recovery (pressure / cross-model / IMU EKF) to see
how much absolute scale was actually achieved. The gap between sim3_rmse and
se3_rmse quantifies the residual scale error.

Usage:
    python scripts/rescore_pred.py results/dpvo_mclab/mclab_1
    python scripts/rescore_pred.py --pred path/to/pred.txt --gt path/to/gt.txt --out out.json
    python scripts/rescore_pred.py --all-under results/  # recursive
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_ate, trajectory_length


def _load_xyz(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, skiprows=1)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, :3]


def rescore(pred_path: Path, gt_path: Path, out_path: Path | None = None) -> dict:
    pred = _load_xyz(pred_path)
    gt = _load_xyz(gt_path)
    if pred.shape[0] != gt.shape[0]:
        n = min(pred.shape[0], gt.shape[0])
        pred, gt = pred[:n], gt[:n]

    sim3 = compute_ate(pred, gt, align=True, scale_align=True)
    se3 = compute_ate(pred, gt, align=True, scale_align=False)
    raw = compute_ate(pred, gt, align=False)

    traj_len = trajectory_length(gt)
    out = {
        "n_frames": int(pred.shape[0]),
        "trajectory_length_m": float(traj_len),
        "sim3": {
            "ate_rmse": sim3["rmse"], "ate_mean": sim3["mean"],
            "ate_median": sim3["median"], "scale": sim3["scale"],
            "rel_pct": sim3["relative_ate_pct"],
        },
        "se3": {
            "ate_rmse": se3["rmse"], "ate_mean": se3["mean"],
            "ate_median": se3["median"],
            "rel_pct": se3["relative_ate_pct"],
        },
        "raw": {
            "ate_rmse": raw["rmse"],
            "rel_pct": raw["relative_ate_pct"],
        },
        "scale_gap_m": float(se3["rmse"] - sim3["rmse"]),
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
    return out


def _resolve_pair(d: Path) -> tuple[Path, Path] | None:
    """Find pred_poses.txt + gt_poses_matched.txt under d (subdir form),
    OR mclab_X_pred_poses.txt + mclab_X_gt_poses_matched.txt (flat form)."""
    pred = d / "pred_poses.txt"
    gt = d / "gt_poses_matched.txt"
    if pred.exists() and gt.exists():
        return pred, gt
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", help="result directory containing pred_poses.txt + gt_poses_matched.txt")
    ap.add_argument("--pred")
    ap.add_argument("--gt")
    ap.add_argument("--out", help="output JSON path (default: <dir>/rescore.json)")
    ap.add_argument("--all-under", help="recursively rescore every dir with pred_poses.txt")
    args = ap.parse_args()

    if args.all_under:
        root = Path(args.all_under)
        targets = sorted({f.parent for f in root.rglob("pred_poses.txt")})
        if not targets:
            print(f"no pred_poses.txt under {root}")
            sys.exit(1)
        rows = []
        for d in targets:
            pair = _resolve_pair(d)
            if not pair:
                continue
            r = rescore(pair[0], pair[1], d / "rescore.json")
            rows.append((d, r))
            print(f"{d}: sim3={r['sim3']['ate_rmse']:.3f}m  "
                  f"se3={r['se3']['ate_rmse']:.3f}m  "
                  f"scale={r['sim3']['scale']:.3f}  "
                  f"gap={r['scale_gap_m']:.3f}m")
        return

    if args.dir:
        pair = _resolve_pair(Path(args.dir))
        if not pair:
            print(f"could not find pred/gt pair in {args.dir}")
            sys.exit(1)
        pred_path, gt_path = pair
        out_path = Path(args.out) if args.out else Path(args.dir) / "rescore.json"
    elif args.pred and args.gt:
        pred_path = Path(args.pred)
        gt_path = Path(args.gt)
        out_path = Path(args.out) if args.out else pred_path.parent / "rescore.json"
    else:
        ap.print_help(); sys.exit(1)

    r = rescore(pred_path, gt_path, out_path)
    print(json.dumps(r, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
