"""
Qualitative figures for the JIRS manuscript (v1.1+). Reads only stored trajectories, the canonical CSV and
the dataset images; writes paper_assets/jirs/figures/{image_streams,trajectories_raw,trajectories_best,failure_asymmetry}.{pdf,png}

    python scripts/make_paper_figures.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from src.evaluation.metrics import umeyama_alignment  # noqa: E402
from src.utils.enhance import ENHANCERS  # noqa: E402
from src.utils.paths import ntnu_data_root  # noqa: E402
from src.utils.undistort import build_undistort_maps, undistort_image  # noqa: E402
import rescore_benchmark as rb  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGS = PROJECT_ROOT / "paper_assets" / "jirs" / "figures"
CSV = PROJECT_ROOT / "results" / "canonical" / "benchmark_rescored.csv"
SEQS = ["mclab_1", "mclab_2"]
SEQ_TEX = {"mclab_1": "MC-1", "mclab_2": "MC-2"}
# Okabe-Ito palette (distinguishable with impaired colour vision)
COLORS = {"TartanVO (scale-free)": "#6b6b6b", "DPVO": "#0072B2", "DROID-SLAM": "#009E73",
          "ORB-SLAM3 mono-inertial": "#D55E00", "VINS-Fusion mono-inertial": "#CC79A7"}
SHORT = {"TartanVO (scale-free)": "TartanVO", "DPVO": "DPVO", "DROID-SLAM": "DROID-SLAM",
         "ORB-SLAM3 mono-inertial": "ORB-SLAM3 (MI)", "VINS-Fusion mono-inertial": "VINS-Fusion (MI)"}


# ------------------------------------------------------------------ trajectories (Sim(3)-aligned, top-down)
def _aligned_xy(cell, seq, gt):
    """Return (pred_aligned_xy, gt_xy, scale, status) for one cell using the same loaders as the re-scorer."""
    d = rb.RESULTS / cell["dir"]
    if cell["fmt"] == "A":
        pf, gf = d / seq / "pred_poses.txt", d / seq / "gt_poses_matched.txt"
        if not pf.exists():
            return None
        pred = np.loadtxt(pf, skiprows=1)[:, :3]; g = np.loadtxt(gf, skiprows=1)[:, :3]
    elif cell["fmt"] == "B":
        arr = rb._read_pred_B(d / seq)
        if arr is None or gt is None:
            return None
        j, ok = rb._associate(arr[:, 0], gt)
        pred = arr[ok, 1:4]; g = gt[j[ok], 1:4]
    elif cell["fmt"] == "C":
        pf, tf = d / seq / "pred_poses.txt", d / seq / "timestamps.txt"
        if not pf.exists() or gt is None:
            return None
        pred = np.loadtxt(pf); ts = np.loadtxt(tf); n = min(len(ts), len(pred))
        j, ok = rb._associate(ts[:n], gt)
        pred = pred[:n][ok, :3]; g = gt[j[ok], 1:4]
    else:
        return None
    if len(pred) < 10:
        return None
    s, R, t, al = umeyama_alignment(pred, g)
    return al[:, :2], g[:, :2], s


def _cells_by(method, enh):
    return [c for c in rb._cells() if c["method"] == method and c["enh"] == enh][0]


def _status(rows, method, enh_label, seq):
    for r in rows:
        if r["method"] == method and r["enhancement"] == enh_label and r["seq"] == seq:
            return r
    return None


def fig_trajectories(rows, gts, which, fname, title_fn):
    """which: list of (method, enh_key, enh_label). One column per entry, one row per sequence."""
    n = len(which)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4), squeeze=False)
    for i, seq in enumerate(SEQS):
        for j, (m, ek, el) in enumerate(which):
            ax = axes[i, j]
            r = _status(rows, m, el, seq)
            res = _aligned_xy(_cells_by(m, ek), seq, gts[seq])
            if res is None or r is None or r["status"] in ("FAIL_CRASH", "NO_DATA", "NO_GT"):
                ax.text(0.5, 0.5, "no trajectory\n(" + (r["status"] if r else "n/a") + ")", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
            else:
                al, g, s = res
                ax.plot(g[:, 0], g[:, 1], color="k", lw=0.9, label="pGT")
                ax.plot(al[:, 0], al[:, 1], color=COLORS[m], lw=0.8, alpha=0.9, label="estimate (Sim(3)-aligned)")
                ax.set_aspect("equal")
                tag = r["status"]
                sub = (f"ATE$_{{Sim3}}$ {float(r['ate_sim3_rmse']):.2f} m, $\\hat s$={float(r['scale']):.2f}"
                       if r.get("ate_sim3_rmse") not in (None, "") else "")
                if tag.startswith("FAIL"):
                    sub = f"FAIL ({tag.split('_')[1].lower()}); " + sub
                ax.set_title(f"{title_fn(m, el)}\n{sub}", fontsize=7.5)
            ax.tick_params(labelsize=6); ax.grid(True, alpha=0.25)
            if j == 0:
                ax.set_ylabel(f"{SEQ_TEX[seq]}   y [m]", fontsize=8)
            if i == 1:
                ax.set_xlabel("x [m]", fontsize=8)
    axes[0, 0].legend(fontsize=6, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / f"{fname}.pdf", bbox_inches="tight"); fig.savefig(FIGS / f"{fname}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ image streams
def fig_image_streams(seq="mclab_1", frame_idx=3000):
    root = ntnu_data_root() / seq
    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "paths.yaml"))["ntnu_mclab_intrinsics_underwater"]
    K = np.array([[cfg["fx"], 0, cfg["cx"]], [0, cfg["fy"], cfg["cy"]], [0, 0, 1]], dtype=np.float64)
    D = np.array(cfg["distortion_coeffs"], dtype=np.float64)
    _, m1, m2 = build_undistort_maps(K, D, (cfg["width"], cfg["height"]))
    raw_files = sorted((root / "images").glob("*.png"))
    fname = raw_files[frame_idx].name
    raw = cv2.imread(str(raw_files[frame_idx]), cv2.IMREAD_GRAYSCALE)
    und = undistort_image(raw, m1, m2)
    panels = [("raw", und)]
    for key, label in (("clahe", "CLAHE"), ("he_denoise", "HE+Denoise"), ("clahe_sharpen", "CLAHE+Sharpen")):
        panels.append((label, ENHANCERS[key](und)))
    for sub, label in (("images_funiegan", "FUnIE-GAN"), ("images_ushape", "U-Shape"), ("images_semiuir", "Semi-UIR")):
        p = root / sub / fname
        if not p.exists():
            cands = sorted((root / sub).glob("*.png"))
            p = cands[frame_idx] if frame_idx < len(cands) else None
        if p is None:
            continue
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        panels.append((label, undistort_image(im, m1, m2)))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.1 * len(panels), 2.0))
    for ax, (label, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(label, fontsize=8); ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "image_streams.pdf", bbox_inches="tight"); fig.savefig(FIGS / "image_streams.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(CSV)))
    gts = {s: rb._load_gt(s) for s in SEQS}
    # Fig: raw baselines, all five systems
    fig_trajectories(rows, gts, [("TartanVO (scale-free)", "raw", "raw"), ("DPVO", "raw", "raw"), ("DROID-SLAM", "raw", "raw"),
                                 ("ORB-SLAM3 mono-inertial", "raw", "raw"), ("VINS-Fusion mono-inertial", "raw", "raw")],
                     "trajectories_raw", lambda m, e: SHORT[m] + ", raw")
    # Fig: best-passing enhancement cell per system (chosen by the tables) + the collapse asymmetry
    fig_trajectories(rows, gts, [("DROID-SLAM", "semiuir", "Semi-UIR"), ("DPVO", "ushape", "U-Shape"),
                                 ("ORB-SLAM3 mono-inertial", "clahe_sharpen", "CLAHE+Sharpen"),
                                 ("VINS-Fusion mono-inertial", "clahe", "CLAHE")],
                     "trajectories_best", lambda m, e: f"{SHORT[m]} + {e}")
    fig_trajectories(rows, gts, [("ORB-SLAM3 mono-inertial", "clahe", "CLAHE"), ("ORB-SLAM3 mono-inertial", "semiuir", "Semi-UIR"),
                                 ("VINS-Fusion mono-inertial", "clahe_sharpen", "CLAHE+Sharpen"),
                                 ("VINS-Fusion mono-inertial", "semiuir", "Semi-UIR")],
                     "failure_asymmetry", lambda m, e: f"{SHORT[m]} + {e}")
    fname = fig_image_streams()
    print("figures written; image-stream frame:", fname)


if __name__ == "__main__":
    main()
