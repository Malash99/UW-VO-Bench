"""
Sensor fusion dependency analysis for NTNU MCLab sequences.

Runs 4 lightweight tests to determine which sensors are worth fusing
with TartanVO outputs:

  Test 1 - Timestamp alignment:   do sensors temporally cover the images?
  Test 2 - Barometer depth:       does pressure track GT Z?
  Test 3 - Rangefinder altitude:  does floor distance track GT Z?
  Test 4 - IMU gyro integration:  how fast does gyro drift vs GT rotation?

Outputs:
  results/fusion_analysis/dependency_report.json
  results/fusion_analysis/{seq}_barometer_depth.png
  results/fusion_analysis/{seq}_rangefinder_alt.png
  results/fusion_analysis/{seq}_imu_integration.png

Usage:
    python scripts/analyze_sensor_fusion.py
    python scripts/analyze_sensor_fusion.py --seq mclab_1
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.paths import ntnu_data_root

DATA_ROOT   = str(ntnu_data_root())
OUT_DIR     = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/fusion_analysis"
IMU_TIME_OFFSET = 0.0017656238  # camera timestamp = IMU timestamp + offset (Kalibr)


# ──────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────

def load_image_timestamps(seq: str) -> np.ndarray:
    path = f"{DATA_ROOT}/{seq}/timestamps.txt"
    data = np.loadtxt(path, usecols=0)
    return data


def load_gt_tum(seq: str):
    """Returns (N,8) array: timestamp x y z qx qy qz qw"""
    path = f"{DATA_ROOT}/{seq}/groundtruth.tum"
    return np.loadtxt(path)


def load_imu(seq: str):
    """Returns (N,8) array: timestamp ax ay az wx wy wz (orientation dropped)"""
    path = f"{DATA_ROOT}/{seq}/imu_alphasense.csv"
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(8))
    return data  # cols: ts, ax, ay, az, wx, wy, wz, (extra cols ignored)


def load_barometer(seq: str):
    """Returns (N,2) array: timestamp pressure_pa"""
    path = f"{DATA_ROOT}/{seq}/barometer.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1))


def load_rangefinder(seq: str):
    """Returns (N,2) array: timestamp range_m"""
    path = f"{DATA_ROOT}/{seq}/rangefinder.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1))


def interp_to_timestamps(sensor_ts: np.ndarray, sensor_vals: np.ndarray,
                          target_ts: np.ndarray) -> np.ndarray:
    """Linear interpolation of sensor values to target timestamps (within sensor range)."""
    mask = (target_ts >= sensor_ts[0]) & (target_ts <= sensor_ts[-1])
    f = interp1d(sensor_ts, sensor_vals, axis=0, kind="linear", fill_value=np.nan,
                 bounds_error=False)
    result = np.full((len(target_ts),) + sensor_vals.shape[1:], np.nan) \
             if sensor_vals.ndim > 1 else np.full(len(target_ts), np.nan)
    result[mask] = f(target_ts[mask])
    return result


def gt_interp_to_image_ts(gt: np.ndarray, img_ts: np.ndarray):
    """Interpolate GT positions and quaternions to image timestamps."""
    gt_ts   = gt[:, 0]
    gt_xyz  = gt[:, 1:4]
    gt_quat = gt[:, 4:8]  # qx qy qz qw

    mask = (img_ts >= gt_ts[0]) & (img_ts <= gt_ts[-1])
    xyz_interp  = interp_to_timestamps(gt_ts, gt_xyz,  img_ts)
    quat_interp = interp_to_timestamps(gt_ts, gt_quat, img_ts)
    # Re-normalise quaternions after linear interp
    norms = np.linalg.norm(quat_interp, axis=1, keepdims=True)
    norms[norms < 1e-6] = 1.0
    quat_interp /= norms
    return xyz_interp, quat_interp, mask


# ──────────────────────────────────────────────
# Test 1 — Timestamp alignment
# ──────────────────────────────────────────────

def test_timestamp_alignment(img_ts: np.ndarray, sensor_ts: np.ndarray,
                              sensor_name: str, time_offset: float = 0.0):
    """
    For each image timestamp, find nearest sensor reading.
    Reports % within 5 ms and 10 ms.
    """
    corrected = sensor_ts + time_offset  # apply camera-sensor time offset
    diffs = np.abs(img_ts[:, None] - corrected[None, :]).min(axis=1) * 1000  # ms

    pct_5ms  = float(np.mean(diffs < 5.0)  * 100)
    pct_10ms = float(np.mean(diffs < 10.0) * 100)
    mean_gap = float(diffs.mean())
    max_gap  = float(diffs.max())
    passed   = pct_10ms > 95.0

    print(f"  [{sensor_name}] within 5ms: {pct_5ms:.1f}%  within 10ms: {pct_10ms:.1f}%  "
          f"mean gap: {mean_gap:.2f}ms  max gap: {max_gap:.1f}ms  -> {'PASS' if passed else 'FAIL'}")

    return {
        "pct_within_5ms":  pct_5ms,
        "pct_within_10ms": pct_10ms,
        "mean_gap_ms":     mean_gap,
        "max_gap_ms":      max_gap,
        "passed":          passed,
    }


# ──────────────────────────────────────────────
# Test 2 — Barometer depth vs GT Z
# ──────────────────────────────────────────────

def test_barometer_depth(seq: str, img_ts: np.ndarray, gt: np.ndarray, out_dir: str):
    baro = load_barometer(seq)
    baro_ts, baro_pa = baro[:, 0], baro[:, 1]

    # Interpolate barometer pressure to image timestamps
    baro_at_img = interp_to_timestamps(baro_ts, baro_pa, img_ts)

    # Convert gauge pressure to depth (seawater density 1025 kg/m3)
    depth_m = baro_at_img / (1025.0 * 9.81)

    # GT Z interpolated to image timestamps
    gt_xyz, _, mask = gt_interp_to_image_ts(gt, img_ts)
    gt_z = gt_xyz[:, 2]

    # Use only frames where both are valid
    valid = mask & np.isfinite(baro_at_img) & np.isfinite(gt_z)
    n_valid = valid.sum()

    if n_valid < 10:
        print(f"  [Barometer] too few valid samples ({n_valid}) -> FAIL")
        return {"passed": False, "n_valid": int(n_valid), "correlation": None}

    d = depth_m[valid]
    z = gt_z[valid]

    # Try both signs (convention may differ)
    r_pos, _ = pearsonr(d, z)
    r_neg, _ = pearsonr(d, -z)
    r_best   = r_pos if abs(r_pos) > abs(r_neg) else r_neg
    sign     = 1 if abs(r_pos) > abs(r_neg) else -1

    # RMSE after linear regression alignment
    p = np.polyfit(d, z, 1)
    z_pred = np.polyval(p, d)
    rmse = float(np.sqrt(np.mean((z_pred - z) ** 2)))

    passed = abs(r_best) > 0.7

    print(f"  [Barometer] r={r_best:.3f}  rmse_aligned={rmse:.3f}m  "
          f"n={n_valid}  sign={'+' if sign > 0 else '-'}  -> {'PASS' if passed else 'FAIL'}")
    print(f"    pressure range: {baro_pa.min():.1f} - {baro_pa.max():.1f} Pa  "
          f"  depth range: {depth_m[valid].min():.3f} - {depth_m[valid].max():.3f} m")
    print(f"    GT Z range: {z.min():.3f} - {z.max():.3f} m")

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=False)

    t_rel = img_ts[valid] - img_ts[valid][0]
    ax1.plot(t_rel, z,   "b-",  lw=1, label="GT Z (m)")
    ax1_r = ax1.twinx()
    ax1_r.plot(t_rel, d, "r--", lw=1, label="Baro depth (m)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("GT Z (m)", color="b")
    ax1_r.set_ylabel("Barometer depth (m)", color="r")
    ax1.set_title(f"{seq} — Barometer depth vs GT Z  (r={r_best:.3f})")
    ax1.grid(True, alpha=0.3)

    ax2.scatter(d, z, s=1, alpha=0.3, c="steelblue")
    xx = np.linspace(d.min(), d.max(), 100)
    ax2.plot(xx, np.polyval(p, xx), "r-", lw=2, label=f"linear fit (slope={p[0]:.2f})")
    ax2.set_xlabel("Barometer depth (m)")
    ax2.set_ylabel("GT Z (m)")
    ax2.set_title(f"Scatter: r={r_best:.3f}, RMSE={rmse:.3f}m")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{out_dir}/{seq}_barometer_depth.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {path}")

    return {
        "passed": passed,
        "correlation": float(r_best),
        "sign": sign,
        "rmse_aligned_m": rmse,
        "n_valid": int(n_valid),
        "pressure_min_pa": float(baro_pa.min()),
        "pressure_max_pa": float(baro_pa.max()),
        "depth_min_m": float(depth_m[valid].min()),
        "depth_max_m": float(depth_m[valid].max()),
        "gt_z_min_m": float(z.min()),
        "gt_z_max_m": float(z.max()),
        "linear_fit_slope": float(p[0]),
        "linear_fit_intercept": float(p[1]),
    }


# ──────────────────────────────────────────────
# Test 3 — Rangefinder vs GT altitude
# ──────────────────────────────────────────────

def test_rangefinder(seq: str, img_ts: np.ndarray, gt: np.ndarray, out_dir: str):
    rng = load_rangefinder(seq)
    rng_ts, rng_m = rng[:, 0], rng[:, 1]

    # Clamp obviously bad readings (0 or > 50m in a pool)
    rng_m = np.where((rng_m <= 0) | (rng_m > 50), np.nan, rng_m)

    rng_at_img = interp_to_timestamps(rng_ts, rng_m, img_ts)

    gt_xyz, _, mask = gt_interp_to_image_ts(gt, img_ts)
    gt_z = gt_xyz[:, 2]

    valid = mask & np.isfinite(rng_at_img) & np.isfinite(gt_z)
    n_valid = valid.sum()

    if n_valid < 10:
        print(f"  [Rangefinder] too few valid samples ({n_valid}) -> FAIL")
        return {"passed": False, "n_valid": int(n_valid), "correlation": None}

    r_vals = rng_at_img[valid]
    z = gt_z[valid]

    r_pos, _ = pearsonr(r_vals, z)
    r_neg, _ = pearsonr(r_vals, -z)
    r_best   = r_pos if abs(r_pos) > abs(r_neg) else r_neg
    sign     = 1 if abs(r_pos) > abs(r_neg) else -1

    p = np.polyfit(r_vals, z, 1)
    z_pred = np.polyval(p, r_vals)
    rmse = float(np.sqrt(np.mean((z_pred - z) ** 2)))

    passed = abs(r_best) > 0.7

    print(f"  [Rangefinder] r={r_best:.3f}  rmse_aligned={rmse:.3f}m  "
          f"n={n_valid}  sign={'+' if sign > 0 else '-'}  -> {'PASS' if passed else 'FAIL'}")
    print(f"    range values: {r_vals.min():.3f} - {r_vals.max():.3f} m")

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))

    t_rel = img_ts[valid] - img_ts[valid][0]
    ax1.plot(t_rel, z,      "b-",  lw=1, label="GT Z (m)")
    ax1_r = ax1.twinx()
    ax1_r.plot(t_rel, r_vals, "g--", lw=1, label="Rangefinder (m)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("GT Z (m)", color="b")
    ax1_r.set_ylabel("Range (m)", color="g")
    ax1.set_title(f"{seq} — Rangefinder vs GT Z  (r={r_best:.3f})")
    ax1.grid(True, alpha=0.3)

    ax2.scatter(r_vals, z, s=1, alpha=0.3, c="seagreen")
    xx = np.linspace(r_vals.min(), r_vals.max(), 100)
    ax2.plot(xx, np.polyval(p, xx), "r-", lw=2, label=f"fit (slope={p[0]:.2f})")
    ax2.set_xlabel("Rangefinder (m)")
    ax2.set_ylabel("GT Z (m)")
    ax2.set_title(f"Scatter: r={r_best:.3f}, RMSE={rmse:.3f}m")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{out_dir}/{seq}_rangefinder_alt.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {path}")

    return {
        "passed": passed,
        "correlation": float(r_best),
        "sign": sign,
        "rmse_aligned_m": rmse,
        "n_valid": int(n_valid),
        "range_min_m": float(r_vals.min()),
        "range_max_m": float(r_vals.max()),
    }


# ──────────────────────────────────────────────
# Test 4 — IMU gyro integration
# ──────────────────────────────────────────────

def test_imu_integration(seq: str, img_ts: np.ndarray, gt: np.ndarray, out_dir: str,
                          n_windows: int = 10, window_sec: float = 1.0):
    """
    For N random 1-second windows, integrate IMU gyro and compare
    rotation to GT orientation change.
    Reports mean and max rotation error (degrees) per second.
    """
    imu = load_imu(seq)
    imu_ts = imu[:, 0] + IMU_TIME_OFFSET  # apply time offset
    imu_wx = imu[:, 4]
    imu_wy = imu[:, 5]
    imu_wz = imu[:, 6]

    gt_ts   = gt[:, 0]
    gt_quat = gt[:, 4:8]  # qx qy qz qw

    # Only consider windows fully within GT and IMU coverage
    t_start = max(gt_ts[0],  imu_ts[0],  img_ts[0])
    t_end   = min(gt_ts[-1], imu_ts[-1], img_ts[-1]) - window_sec

    if t_end <= t_start:
        print("  [IMU gyro] insufficient overlap -> FAIL")
        return {"passed": False, "mean_rot_error_deg_per_s": None}

    rng = np.random.default_rng(42)
    starts = rng.uniform(t_start, t_end, n_windows)
    starts.sort()

    rot_errors_deg = []

    for t0 in starts:
        t1 = t0 + window_sec

        # IMU samples in window
        idx = np.where((imu_ts >= t0) & (imu_ts <= t1))[0]
        if len(idx) < 2:
            continue

        ts_w  = imu_ts[idx]
        wx_w  = imu_wx[idx]
        wy_w  = imu_wy[idx]
        wz_w  = imu_wz[idx]

        # Integrate gyro with midpoint rule
        R = np.eye(3)
        for k in range(len(ts_w) - 1):
            dt  = ts_w[k + 1] - ts_w[k]
            omg = np.array([wx_w[k], wy_w[k], wz_w[k]])
            angle = np.linalg.norm(omg) * dt
            if angle > 1e-9:
                axis  = omg / np.linalg.norm(omg)
                dR    = Rotation.from_rotvec(angle * axis).as_matrix()
                R     = R @ dR

        # GT rotation change over same window
        gt_q0 = interp_to_timestamps(gt_ts, gt_quat, np.array([t0]))[0]
        gt_q1 = interp_to_timestamps(gt_ts, gt_quat, np.array([t1]))[0]
        if not (np.isfinite(gt_q0).all() and np.isfinite(gt_q1).all()):
            continue

        R_gt0 = Rotation.from_quat(gt_q0).as_matrix()
        R_gt1 = Rotation.from_quat(gt_q1).as_matrix()
        R_gt_rel = R_gt0.T @ R_gt1

        # Rotation error: R_err = R_integrated^T @ R_gt_rel
        R_err = R.T @ R_gt_rel
        angle_err = np.degrees(np.linalg.norm(Rotation.from_matrix(R_err).as_rotvec()))
        rot_errors_deg.append(angle_err / window_sec)

    if not rot_errors_deg:
        print("  [IMU gyro] no valid windows -> FAIL")
        return {"passed": False, "mean_rot_error_deg_per_s": None}

    rot_errors_deg = np.array(rot_errors_deg)
    mean_err = float(rot_errors_deg.mean())
    max_err  = float(rot_errors_deg.max())
    passed   = mean_err < 2.0  # deg/s

    print(f"  [IMU gyro] mean rot error: {mean_err:.3f} deg/s  "
          f"max: {max_err:.3f} deg/s  n={len(rot_errors_deg)}  -> {'PASS' if passed else 'FAIL'}")

    # Plot distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(range(len(rot_errors_deg)), rot_errors_deg, color="steelblue", alpha=0.8)
    ax1.axhline(2.0, color="red", linestyle="--", label="Threshold 2 deg/s")
    ax1.axhline(mean_err, color="orange", linestyle="--", label=f"Mean {mean_err:.2f} deg/s")
    ax1.set_xlabel("Window index")
    ax1.set_ylabel("Rotation error (deg/s)")
    ax1.set_title(f"{seq} — IMU gyro integration error ({n_windows} x {window_sec}s windows)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Also plot IMU angular velocity over time for one example window
    t0_ex = starts[0]
    t1_ex = t0_ex + window_sec
    idx_ex = np.where((imu_ts >= t0_ex) & (imu_ts <= t1_ex))[0]
    t_ex = imu_ts[idx_ex] - t0_ex
    ax2.plot(t_ex, np.degrees(imu_wx[idx_ex - int(IMU_TIME_OFFSET / 0.005)]), label="wx")
    ax2.plot(t_ex, np.degrees(imu_wy[idx_ex - int(IMU_TIME_OFFSET / 0.005)]), label="wy")
    ax2.plot(t_ex, np.degrees(imu_wz[idx_ex - int(IMU_TIME_OFFSET / 0.005)]), label="wz")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Angular velocity (deg/s)")
    ax2.set_title("Example IMU window — angular velocity")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{out_dir}/{seq}_imu_integration.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {path}")

    return {
        "passed": passed,
        "mean_rot_error_deg_per_s": mean_err,
        "max_rot_error_deg_per_s":  max_err,
        "n_windows": len(rot_errors_deg),
        "window_sec": window_sec,
    }


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def analyze_sequence(seq: str, out_dir: str) -> dict:
    print(f"\n{'='*60}")
    print(f"Analyzing: {seq}")
    print(f"{'='*60}")

    img_ts = load_image_timestamps(seq)
    gt     = load_gt_tum(seq)
    imu    = load_imu(seq)
    baro   = load_barometer(seq)
    rng    = load_rangefinder(seq)

    print(f"Images:      {len(img_ts)} frames  "
          f"[{img_ts[0]:.3f} - {img_ts[-1]:.3f}]  "
          f"duration={img_ts[-1]-img_ts[0]:.1f}s")
    print(f"GT poses:    {len(gt)} rows")
    print(f"IMU:         {len(imu)} rows @ ~{len(imu)/(imu[-1,0]-imu[0,0]):.0f} Hz")
    print(f"Barometer:   {len(baro)} rows @ ~{len(baro)/(baro[-1,0]-baro[0,0]):.0f} Hz")
    print(f"Rangefinder: {len(rng)} rows @ ~{len(rng)/(rng[-1,0]-rng[0,0]):.0f} Hz")

    results = {"seq": seq}

    # Test 1 — Timestamp alignment
    print("\n-- Test 1: Timestamp alignment --")
    results["timestamp_alignment"] = {
        "imu_alphasense": test_timestamp_alignment(
            img_ts, imu[:, 0], "IMU alphasense", IMU_TIME_OFFSET),
        "barometer":      test_timestamp_alignment(
            img_ts, baro[:, 0], "Barometer", 0.0),
        "rangefinder":    test_timestamp_alignment(
            img_ts, rng[:, 0], "Rangefinder", 0.0),
    }

    # Test 2 — Barometer depth
    print("\n-- Test 2: Barometer depth correlation --")
    results["barometer_depth"] = test_barometer_depth(seq, img_ts, gt, out_dir)

    # Test 3 — Rangefinder altitude
    print("\n-- Test 3: Rangefinder altitude correlation --")
    results["rangefinder_altitude"] = test_rangefinder(seq, img_ts, gt, out_dir)

    # Test 4 — IMU gyro integration
    print("\n-- Test 4: IMU gyro integration --")
    results["imu_integration"] = test_imu_integration(seq, img_ts, gt, out_dir)

    # Summary
    print(f"\n-- Summary for {seq} --")
    checks = {
        "IMU timestamp alignment":   results["timestamp_alignment"]["imu_alphasense"]["passed"],
        "Baro timestamp alignment":  results["timestamp_alignment"]["barometer"]["passed"],
        "Range timestamp alignment": results["timestamp_alignment"]["rangefinder"]["passed"],
        "Barometer depth":           results["barometer_depth"]["passed"],
        "Rangefinder altitude":      results["rangefinder_altitude"]["passed"],
        "IMU gyro integration":      results["imu_integration"]["passed"],
    }
    for name, passed in checks.items():
        print(f"  {'[PASS]' if passed else '[FAIL]'} {name}")

    results["summary"] = {k: bool(v) for k, v in checks.items()}
    return results


def main():
    parser = argparse.ArgumentParser(description="Sensor fusion dependency analysis")
    parser.add_argument("--seq", choices=["mclab_1", "mclab_2", "all"], default="all")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    all_results = {}

    for seq in seqs:
        all_results[seq] = analyze_sequence(seq, OUT_DIR)

    class _Enc(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.bool_, np.integer)):
                return o.item()
            if isinstance(o, np.floating):
                return float(o)
            return super().default(o)

    report_path = f"{OUT_DIR}/dependency_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2, cls=_Enc)
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
