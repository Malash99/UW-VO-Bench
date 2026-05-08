"""Depth-foundation-model scale anchor for monocular VO (Stage 6).

Uses per-frame metric depth estimates from Depth Anything V2 (or any other
foundation depth model) to recover the absolute scale of a monocular VO
trajectory — without requiring IMU or GT.

Core formula (global scale, no GT used):

    s_global = Σ_i (|t_vo_i| × D_i)  /  Σ_i |t_vo_i|

where:
  - t_vo_i  = per-frame relative translation from VO (step i→i+1), in VO units
  - D_i     = median metric depth for frame i from DA-V2 (metres)

This is the depth-weighted mean of scene depths, weighted by VO motion magnitude.
Rationale: |t_metric_i| ≈ |t_vo_i| × D_i (scene depth × normalized VO translation
= metric camera displacement), so the global scale that converts VO to metric is
the motion-weighted average of per-frame scene depths.

Reference: "scale = scene depth" derivation for monocular VO with normalised
image-coordinate outputs (e.g. TartanVO trained on TartanAir).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.fusion.io import VOTrajectory


@dataclass
class DA2ScaleResult:
    scale_global: float          # depth-weighted mean scene depth (metres)
    scale_median: float          # simple median as sanity check
    n_frames: int
    depth_min: float
    depth_max: float
    depth_mean: float
    motion_weights: np.ndarray   # (N-1,) per-step VO translation norms


def load_da2_depths(depths_csv: str | Path) -> np.ndarray:
    """Load per-frame DA-V2 depths CSV → structured (N, 2) array [timestamp, median_depth].

    The CSV is produced by scripts/run_da2_inference.py and has columns:
      timestamp, frame_idx, median_depth_m, p25_m, p75_m, median_center_m, valid_pixels
    """
    df = pd.read_csv(depths_csv, usecols=["timestamp", "median_depth_m"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df[["timestamp", "median_depth_m"]].to_numpy(dtype=np.float64)


def _align_depths_to_vo(vo: VOTrajectory, da2: np.ndarray,
                         max_dt: float = 0.10) -> np.ndarray:
    """Match each VO frame timestamp to the nearest DA-V2 depth sample.

    Returns (N,) array of median depths aligned to vo.timestamps.
    Unmatched frames get NaN.
    """
    da2_ts = da2[:, 0]
    da2_vals = da2[:, 1]
    aligned = np.full(len(vo.timestamps), np.nan)
    for i, t in enumerate(vo.timestamps):
        idx = int(np.argmin(np.abs(da2_ts - t)))
        if np.abs(da2_ts[idx] - t) <= max_dt:
            aligned[i] = da2_vals[idx]
    return aligned


def estimate_scale_da2(vo: VOTrajectory, da2_depths: np.ndarray,
                        max_dt: float = 0.10,
                        min_motion: float = 1e-4,
                        k_bias: float = 1.0) -> DA2ScaleResult:
    """Estimate global scale: s such that t_metric = s * t_vo.

    Args:
        vo           : VO trajectory (timestamps + poses)
        da2_depths   : (N, 2) [timestamp, depth_m] from load_da2_depths()
        max_dt       : max timestamp gap for depth–frame matching (s)
        min_motion   : skip VO steps with |t_vo| < min_motion (near-static)
        k_bias       : optional correction factor if rangefinder validation showed
                       DA-V2 is off by known scale k (set to 1/k to correct).
                       Default 1.0 = use DA-V2 depths as-is.

    Returns:
        DA2ScaleResult with scale_global (use this to scale VO trajectory)
    """
    depths_aligned = _align_depths_to_vo(vo, da2_depths, max_dt)

    # per-step VO translation magnitudes
    dp = np.diff(vo.poses[:, :3], axis=0)          # (N-1, 3)
    t_norms = np.linalg.norm(dp, axis=1)            # (N-1,)

    # use depth at step start (frame i)
    d_start = depths_aligned[:-1]                   # (N-1,)

    valid = (
        np.isfinite(d_start) &
        (d_start > 0.05) &
        (d_start < 20.0) &
        (t_norms >= min_motion)
    )

    if valid.sum() < 10:
        raise RuntimeError(
            f"Too few valid depth-motion pairs: {valid.sum()} / {len(valid)}. "
            "Check that DA-V2 depths CSV covers the same sequence."
        )

    w = t_norms[valid]
    d = d_start[valid] * k_bias
    scale_global = float(np.dot(w, d) / w.sum())
    scale_median = float(np.median(d))

    return DA2ScaleResult(
        scale_global=scale_global,
        scale_median=scale_median,
        n_frames=int(valid.sum()),
        depth_min=float(d.min()),
        depth_max=float(d.max()),
        depth_mean=float(d.mean()),
        motion_weights=w,
    )


def apply_scale_da2(vo: VOTrajectory, scale: float) -> np.ndarray:
    """Apply a global scale factor to VO positions.

    Returns (N, 8) TUM array: [timestamp, tx, ty, tz, qx, qy, qz, qw]
    Only the translation is scaled; quaternions are unchanged.
    """
    out = np.zeros((len(vo.timestamps), 8))
    out[:, 0] = vo.timestamps
    out[:, 1:4] = vo.poses[:, :3] * scale
    out[:, 4:8] = vo.poses[:, 3:7]
    return out


def apply_scale_da2_perwindow(vo: VOTrajectory, da2_depths: np.ndarray,
                               window_frames: int = 50,
                               max_dt: float = 0.10,
                               min_motion: float = 1e-4,
                               k_bias: float = 1.0) -> np.ndarray:
    """Per-window causal scale re-accumulation (experimental, for exp_142+).

    Within each window of `window_frames` VO steps, estimate a local scale from
    DA-V2 depths, then causal-accumulate with that window's scale. Mirrors the
    EMA approach tried in exp_004e but uses per-frame DA-V2 depth instead of
    barometer Z-axis only.

    Returns (N, 8) TUM array.
    """
    depths_aligned = _align_depths_to_vo(vo, da2_depths, max_dt)
    dp = np.diff(vo.poses[:, :3], axis=0)
    t_norms = np.linalg.norm(dp, axis=1)

    N = len(vo.timestamps)
    scales = np.ones(N - 1)

    for i0 in range(0, N - 1, window_frames):
        i1 = min(i0 + window_frames, N - 1)
        d_win = depths_aligned[i0:i1] * k_bias
        w_win = t_norms[i0:i1]
        valid = (
            np.isfinite(d_win) & (d_win > 0.05) & (d_win < 20.0) &
            (w_win >= min_motion)
        )
        if valid.sum() >= 3:
            s_win = float(np.dot(w_win[valid], d_win[valid]) / w_win[valid].sum())
            scales[i0:i1] = s_win

    # causal re-accumulation from frame 0
    pos_out = np.zeros((N, 3))
    pos_out[0] = vo.poses[0, :3]
    for i in range(N - 1):
        pos_out[i + 1] = pos_out[i] + dp[i] * scales[i]

    out = np.zeros((N, 8))
    out[:, 0] = vo.timestamps
    out[:, 1:4] = pos_out
    out[:, 4:8] = vo.poses[:, 3:7]
    return out
