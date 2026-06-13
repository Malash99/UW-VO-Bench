r"""
Depth-ratio scale anchor for DROID trajectories (Stage 9 Phase A, exp_174-177).

Geometric principle: DROID's trajectory AND its internal keyframe disparities
share the same arbitrary gauge ("blops"). A metric depth source for the same
frames gives  s = median( D_metric / D_droid )  -> multiply the trajectory's
translations by s (rotations untouched) -> metric trajectory. No assumption
about how the VO scales its output (the Stage 6 lesson).

Depth sources (--source):
  exp_175 / exp_176 : trained student checkpoint (control / treatment)
  da2     (exp_174) : Depth Anything V2 Small metric-indoor, zero-shot
  sgbm    (exp_177) : SGM stereo depth at test time = privileged upper bound

Usage:
  python -m src.distill.anchor_droid --source exp_176 --seq seq_0009
  python -m src.distill.anchor_droid --source da2 --all-val
"""

import os, sys, json, argparse
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_ate
from src.distill.depth_dataset import IN_W, IN_H, IMAGENET_MEAN, IMAGENET_STD

DATASET = Path(r"E:/UW-SIM-OUTPUT/holoocean/osl12")
LABELS = DATASET / "_depth_sgbm"
DROID_DIR = ROOT / "results" / "distill_poc" / "exp_173_droid_raw"
OUT_ROOT = ROOT / "results" / "distill_poc"
MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
TICKS_PER_SEC = 200
MIN_DISP = 0.02                  # DROID inverse-depth validity floor
DEPTH_RANGE = (0.3, 20.0)        # metric source validity (matches labels)
WINDOW_KF = 25                   # keyframes per window (secondary estimator)

SOURCE_EXP = {"da2": "exp_174", "sgbm": "exp_177"}    # students map to themselves


# ---------------------------------------------------------------------------
def load_student(ckpt_path, device="cuda"):
    import torch
    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(sd)
    return model.to(device).eval()


def infer_depth(model, img_bgr, device="cuda"):
    import torch
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    img = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(img.transpose(2, 0, 1))[None].to(device)
    with torch.no_grad():
        d = model(pixel_values=x).predicted_depth
    return d.squeeze().float().cpu().numpy()


def sgbm_depth_for_tick(seq, tick, max_gap_ticks=100):
    """Nearest precomputed SGBM label (labels exist every 5th frame)."""
    idx = json.load(open(LABELS / seq / "index.json"))
    ticks = np.array([f["tick"] for f in idx["frames"]])
    if not len(ticks):
        return None
    j = int(np.argmin(np.abs(ticks - tick)))
    if abs(int(ticks[j]) - tick) > max_gap_ticks:
        return None
    d = cv2.imread(str(LABELS / seq / idx["frames"][j]["file"]),
                   cv2.IMREAD_UNCHANGED)
    return d.astype(np.float32) / 1000.0


# ---------------------------------------------------------------------------
def keyframe_ratios(seq, depth_fn):
    """Per-keyframe median ratio D_metric / D_droid on DROID's 1/8 grid."""
    ddir = DROID_DIR / seq
    disps = np.load(ddir / "kf_disps.npy")               # (n_kf, h8, w8)
    kf_idx = np.load(ddir / "kf_frame_idx.npy")
    image_files = sorted((DATASET / seq / "cam_left").glob("*.png"))

    ratios, kf_used = [], []
    for k in range(len(disps)):
        fi = int(kf_idx[k])
        if fi >= len(image_files):
            continue
        d_metric = depth_fn(seq, image_files[fi])
        if d_metric is None:
            continue
        h8, w8 = disps[k].shape
        d_metric8 = cv2.resize(d_metric, (w8, h8), interpolation=cv2.INTER_AREA)
        disp = disps[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            d_droid = 1.0 / disp
        m = (disp > MIN_DISP) & (d_metric8 > DEPTH_RANGE[0]) & (d_metric8 < DEPTH_RANGE[1])
        if m.sum() < 100:
            continue
        ratios.append(float(np.median(d_metric8[m] / d_droid[m])))
        kf_used.append(k)
    return np.array(ratios), np.array(kf_used)


def anchor_and_eval(seq, ratios):
    ddir = DROID_DIR / seq
    pred = np.loadtxt(ddir / "pred.tum", skiprows=1)
    gt = np.loadtxt(DATASET / seq / "pose.tum")
    m = min(len(pred), len(gt))
    pred, gt = pred[:m], gt[:m]

    s_global = float(np.median(ratios))
    windows = [float(np.median(ratios[i:i + WINDOW_KF]))
               for i in range(0, max(len(ratios) - WINDOW_KF + 1, 1),
                              WINDOW_KF)] or [s_global]

    anchored_xyz = pred[:, 1:4] * s_global
    ate_se3 = compute_ate(anchored_xyz, gt[:, 1:4], align=True, scale_align=False)
    ate_sim3 = compute_ate(anchored_xyz, gt[:, 1:4], align=True, scale_align=True)

    return {
        "anchor_scale_global": s_global,
        "anchor_scale_windows": windows,
        "anchor_scale_window_spread": float(np.std(windows)),
        "n_keyframe_ratios": int(len(ratios)),
        "residual_scale_after_anchor": float(ate_sim3["scale"]),
        "ate_se3_rmse": float(ate_se3["rmse"]),
        "ate_sim3_rmse_ref": float(ate_sim3["rmse"]),
    }, np.column_stack([pred[:, 0], anchored_xyz, pred[:, 4:8]])


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="exp_175 | exp_176 | da2 | sgbm")
    ap.add_argument("--seq", default=None)
    ap.add_argument("--all-val", action="store_true")
    args = ap.parse_args()

    man = json.load(open(DATASET / "dataset_manifest.json"))
    seqs = ([s["name"] for s in man["sequences"]
             if s["status"] == "ok" and s["split"] == "val"]
            if args.all_val else [args.seq])

    exp_id = SOURCE_EXP.get(args.source, args.source)
    out_dir = OUT_ROOT / f"{exp_id}_anchor_{args.source}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source in ("da2", "exp_175", "exp_176"):
        ckpt = None if args.source == "da2" else \
            OUT_ROOT / args.source / "best.pt"
        model = load_student(ckpt)
        cache = {}
        def depth_fn(seq, img_path):
            key = str(img_path)
            if key not in cache:
                cache[key] = infer_depth(model, cv2.imread(key))
            return cache[key]
    elif args.source == "sgbm":
        def depth_fn(seq, img_path):
            return sgbm_depth_for_tick(seq, int(Path(img_path).stem))
    else:
        raise ValueError(args.source)

    results = {}
    for seq in seqs:
        ratios, _ = keyframe_ratios(seq, depth_fn)
        if len(ratios) < 5:
            results[seq] = {"error": f"only {len(ratios)} usable keyframes"}
            print(f"[anchor] {seq}: FAILED ({results[seq]['error']})")
            continue
        metrics, anchored = anchor_and_eval(seq, ratios)
        results[seq] = metrics
        np.savetxt(out_dir / f"{seq}_anchored.tum", anchored,
                   header="t tx ty tz qx qy qz qw", comments="")
        print(f"[anchor] {seq}: s={metrics['anchor_scale_global']:.3f} "
              f"(win spread {metrics['anchor_scale_window_spread']:.3f}) "
              f"residual scale {metrics['residual_scale_after_anchor']:.3f} "
              f"SE3 ATE {metrics['ate_se3_rmse']:.3f} m")

    json.dump({"source": args.source, "exp": exp_id, "results": results},
              open(out_dir / "anchor_metrics.json", "w"), indent=2)
    print(f"[anchor] -> {out_dir}")


if __name__ == "__main__":
    main()
