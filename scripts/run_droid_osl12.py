r"""
DROID-SLAM mono zero-shot on osl12 val sequences (Stage 9 Phase A, exp_173)
+ per-keyframe disparity dump for the depth-ratio scale anchor.

Differences vs run_droid_mclab.py: native pinhole (fx=fy=320, cx=320, cy=240,
640x480 RGB -- no undistortion); timestamps from tick filenames (tick/200);
GT from pose.tum; and we save DROID's internal keyframe disparities
(droid.video.disps, 1/8 res) + their frame indices -- the "blops" side of
  s = median( D_student / D_droid ).

Usage:
  python scripts/run_droid_osl12.py --seq seq_0009
  python scripts/run_droid_osl12.py --val          # all 3 val seqs
"""
import os, sys, json, time, argparse, warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM"))
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM" / "droid_slam"))

_torch_lib = Path(torch.__file__).parent / "lib"
if _torch_lib.exists():
    os.add_dll_directory(str(_torch_lib))
_cuda_bin = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin")
if _cuda_bin.exists():
    os.add_dll_directory(str(_cuda_bin))

from droid import Droid

from src.evaluation.metrics import compute_ate, compute_rpe
from src.utils.trajectory import quat_to_pose_matrix

DATASET = Path(r"E:/UW-SIM-OUTPUT/holoocean/osl12")
DROID_WEIGHTS = ROOT / "external" / "DROID-SLAM" / "checkpoints" / "droid.pth"
FX = FY = 320.0
CX, CY = 320.0, 240.0
W0, H0 = 640, 480
TICKS_PER_SEC = 200


def make_image_stream(image_files, stride=1):
    """(t, image, intrinsics) resized to 512x384 (divisible by 8)."""
    w1, h1 = 512, 384
    sx, sy = w1 / W0, h1 / H0
    intr = torch.as_tensor([FX * sx, FY * sy, CX * sx, CY * sy],
                           dtype=torch.float32)
    for t, f in enumerate(image_files[::stride]):
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (w1, h1))
        yield t, torch.as_tensor(img).permute(2, 0, 1)[None], intr


def make_droid_args(image_size):
    return SimpleNamespace(
        weights=str(DROID_WEIGHTS), buffer=768, image_size=image_size,
        disable_vis=True, beta=0.3, filter_thresh=2.4, warmup=8,
        keyframe_thresh=4.0, frontend_thresh=16.0, frontend_window=25,
        frontend_radius=2, frontend_nms=1, backend_thresh=22.0,
        backend_radius=2, backend_nms=3, upsample=False, stereo=False,
        asynchronous=False, frontend_device="cuda", backend_device="cuda",
    )


def run_seq(seq, stride, out_dir):
    seq_dir = DATASET / seq
    image_files = sorted((seq_dir / "cam_left").glob("*.png"))
    ticks = np.array([int(f.stem) for f in image_files])[::stride]
    stamps = ticks / TICKS_PER_SEC
    gt = np.loadtxt(seq_dir / "pose.tum")          # t x y z qx qy qz qw, 20 Hz
    gt_sub = gt[::stride]
    n = len(image_files[::stride])
    print(f"\n=== DROID on {seq} | {n} frames (stride={stride}) ===")

    stream = make_image_stream(image_files, stride)
    t0, im0, intr0 = next(stream)
    droid = Droid(make_droid_args([im0.shape[2], im0.shape[3]]))

    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    droid.track(t0, im0, intrinsics=intr0)
    for t, im, intr in stream:
        droid.track(t, im, intrinsics=intr)
        if (t + 1) % 1000 == 0:
            print(f"  frame {t + 1}/{n} | {(t + 1) / (time.time() - t_start):.1f} fps")
            sys.stdout.flush()

    # keyframe disparities BEFORE terminate (terminate may shift buffers)
    n_kf = int(droid.video.counter.value)
    kf_tstamps = droid.video.tstamp[:n_kf].cpu().numpy().astype(int)   # frame idx
    kf_disps = droid.video.disps[:n_kf].cpu().numpy()                  # (n_kf, h/8, w/8)

    traj = np.asarray(droid.terminate(make_image_stream(image_files, stride)))
    elapsed = time.time() - t_start
    print(f"  done in {elapsed:.1f}s ({n / elapsed:.1f} fps) | keyframes {n_kf}")

    m = min(len(traj), len(stamps), len(gt_sub))
    pred_xyz, pred_quat = traj[:m, :3], traj[:m, 3:7]
    gt_xyz, gt_quat = gt_sub[:m, 1:4], gt_sub[:m, 4:8]

    ate_sim3 = compute_ate(pred_xyz, gt_xyz, align=True, scale_align=True)
    ate_se3 = compute_ate(pred_xyz, gt_xyz, align=True, scale_align=False)
    pred_T = [quat_to_pose_matrix(*r) for r in np.concatenate([pred_xyz, pred_quat], 1)]
    gt_T = [quat_to_pose_matrix(*r) for r in np.concatenate([gt_xyz, gt_quat], 1)]
    rpe = compute_rpe(pred_T, gt_T)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_tum = np.column_stack([stamps[:m], pred_xyz, pred_quat])
    np.savetxt(out_dir / "pred.tum", pred_tum,
               header="t tx ty tz qx qy qz qw", comments="")
    np.save(out_dir / "kf_disps.npy", kf_disps)
    np.save(out_dir / "kf_frame_idx.npy", kf_tstamps)
    np.save(out_dir / "kf_timestamps.npy", stamps[np.clip(kf_tstamps, 0, m - 1)])

    metrics = {
        "sequence": seq, "model": "DROID-SLAM", "exp": "exp_173",
        "n_frames": int(n), "n_keyframes": n_kf, "stride": stride,
        "ate_sim3_rmse": float(ate_sim3["rmse"]),
        "ate_se3_rmse": float(ate_se3["rmse"]),
        "scale": float(ate_sim3["scale"]),
        "rpe_trans_rmse": float(rpe["trans_rmse"]),
        "rpe_rot_rmse_deg": float(rpe["rot_rmse"]),
        "fps": float(n / elapsed),
        "gpu_mem_peak_mb": float(torch.cuda.max_memory_allocated() / 1e6),
    }
    json.dump(metrics, open(out_dir / "metrics.json", "w"), indent=2)
    print(f"  Sim3 ATE {metrics['ate_sim3_rmse']:.3f} m | "
          f"SE3 ATE {metrics['ate_se3_rmse']:.3f} m | "
          f"scale {metrics['scale']:.3f}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=None)
    ap.add_argument("--val", action="store_true", help="all val sequences")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    man = json.load(open(DATASET / "dataset_manifest.json"))
    if args.val:
        seqs = [s["name"] for s in man["sequences"]
                if s["status"] == "ok" and s["split"] == "val"]
    else:
        seqs = [args.seq]

    out_root = ROOT / "results" / "distill_poc" / "exp_173_droid_raw"
    for seq in seqs:
        run_seq(seq, args.stride, out_root / seq)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
