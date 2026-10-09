"""
Canonical re-scoring of every benchmark cell from STORED trajectories.

Why this exists (see paper_assets/reports/audit_2026-08-27.md):
  * legacy runners stored Sim(3) ATE only for DROID/DPVO/TartanVO (scale divided out);
  * untracked frames were silently dropped (exp_044/045: 30 poses -> "ATE 0.006 m");
  * "tracking %" mixed two denominators;
  * RPE was per matched pose on unaligned predictions, at pose rates differing 4x;
  * generate_paper_assets.py wrote the mean into every per-sequence row.

This script recomputes, for every (experiment, sequence) cell, from the trajectory files on disk:
  ate_sim3_rmse, ate_se3_rmse, scale (Umeyama, pred->pGT), gt_coverage, pose_yield,
  eval_traj_len_m, rpe_trans_1s / rpe_rot_1s (fixed dt = 1 s on the Sim(3)-aligned trajectory),
  pose_rate_hz, and a gate status: OK | FAIL_YIELD | FAIL_SCALE | FAIL_CRASH | NO_DATA | NO_GT.

Output: results/canonical/benchmark_rescored.{csv,json}  (single source of truth for the paper)

Usage:
    python scripts/rescore_benchmark.py            # all cells
    python scripts/rescore_benchmark.py --only exp_010 exp_040
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.evaluation.metrics import umeyama_alignment, umeyama_alignment_se3, trajectory_length  # noqa: E402
from src.utils.paths import ntnu_data_root  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
OUT_DIR = RESULTS / "canonical"
LOG_PATH = RESULTS / "experiment_log.json"

MAX_DT_ASSOC = 0.05      # s, nearest-neighbour association tolerance (same as all runners)
RPE_DT = 1.0             # s
RPE_DT_TOL = 0.10        # s
YIELD_MIN = 0.50         # time_yield gate (fraction of sequence duration covered by poses, gaps <= GAP_MAX)
GAP_MAX = 1.0            # s, a gap longer than this between emitted poses counts as uncovered time
SCALE_RANGE = (0.1, 10.0)   # outside -> SCALEOUT (reported, flagged) unless collapsed
COLLAPSE_REL = 0.9          # Sim(3) ATE >= COLLAPSE_REL * pGT spatial spread  => trajectory ~ a point => FAIL_SCALE
COLLAPSE_S = 0.01           # or |scale| below this
CAM_HZ = 20.0            # Alphasense cam0 nominal rate (used only when timestamps are absent)

# Input frame counts per sequence (extracted PNGs; from scripts/extract_ntnu_mclab.py output).
# Overridden by <ntnu_data_root>/<seq>/timestamps.txt when the data drive is mounted.
N_INPUT_FRAMES_FALLBACK = {"mclab_1": 7886, "mclab_2": 7642}

SEQS = ["mclab_1", "mclab_2"]
ENH = ["raw", "clahe", "he_denoise", "clahe_sharpen", "funiegan", "ushape", "semiuir"]
ENH_LABEL = {"raw": "raw", "clahe": "CLAHE", "he_denoise": "HE+Denoise",
             "clahe_sharpen": "CLAHE+Sharpen", "funiegan": "FUnIE-GAN",
             "ushape": "U-Shape", "semiuir": "Semi-UIR", "resample": "Resample-only"}


# ---------------------------------------------------------------------------------------------
# Cell registry.  fmt:
#   A = matched pred_poses.txt (tx..qw) + gt_poses_matched.txt, no timestamps (DROID/DPVO)
#   B = pred_poses.txt "ts x y z qx qy qz qw" (all emitted poses), needs groundtruth.tum
#   C = pred_poses.txt (tx..qw, one row per fed frame) + timestamps.txt (TartanVO scale-free, all frames)
#   T = TUM file "ts x y z qx qy qz qw" (fused trajectories), needs groundtruth.tum
# ---------------------------------------------------------------------------------------------
def _cells():
    cells = []
    droid_dirs = dict(zip(ENH, ["droid_slam_mclab", "droid_slam_mclab_clahe", "droid_slam_mclab_he_denoise",
                               "droid_slam_mclab_clahe_sharpen", "droid_slam_mclab_funiegan",
                               "droid_slam_mclab_ushape", "droid_slam_mclab_semiuir"]))
    dpvo_dirs = {k: v.replace("droid_slam", "dpvo") for k, v in droid_dirs.items()}
    orb_dirs = dict(zip(ENH, ["orbslam3_mclab_raw", "orbslam3_mclab_clahe", "orbslam3_mclab_hedenoise",
                             "orbslam3_mclab_clahesharpen", "orbslam3_mclab_funiegan",
                             "orbslam3_mclab_ushape", "orbslam3_mclab_semiuir"]))
    vins_dirs = {k: v.replace("orbslam3", "vinsfusion") for k, v in orb_dirs.items()}
    # TartanVO scale-free, ALL frames fed (re-run 2026-09-02 after audit finding M3: the earlier
    # tartanvo_sf_mclab_* runs iterated only the pGT-matched frames, so their yield was a runner artefact).
    tsf_dirs = dict(zip(ENH, ["tartanvo_sfall_mclab_raw", "tartanvo_sfall_mclab_clahe", "tartanvo_sfall_mclab_he_denoise",
                             "tartanvo_sfall_mclab_clahe_sharpen", "tartanvo_sfall_mclab_funiegan",
                             "tartanvo_sfall_mclab_ushape", "tartanvo_sfall_mclab_semiuir"]))
    for i, e in enumerate(ENH):
        cells.append(dict(exp=f"exp_{10+i:03d}", method="DROID-SLAM", family="mono VO (learned)",
                          enh=e, fmt="A", dir=droid_dirs[e], platform="GPU"))
        cells.append(dict(exp=f"exp_{20+i:03d}", method="DPVO", family="mono VO (learned)",
                          enh=e, fmt="A", dir=dpvo_dirs[e], platform="GPU"))
        cells.append(dict(exp=f"exp_{40+i:03d}", method="ORB-SLAM3 mono-inertial", family="mono VIO (classical)",
                          enh=e, fmt="B", dir=orb_dirs[e], platform="CPU-Docker"))
        cells.append(dict(exp=f"exp_{50+i:03d}", method="VINS-Fusion mono-inertial", family="mono VIO (classical)",
                          enh=e, fmt="B", dir=vins_dirs[e], platform="CPU-Docker"))
        cells.append(dict(exp=f"exp_{190+i:03d}", method="TartanVO (scale-free)", family="mono VO (learned)",
                          enh=e, fmt="C", dir=tsf_dirs[e], platform="GPU"))
    # Resample-only CONTROL stream (raw -> 256x256 -> 720x540, no network): exp_047 ORB-SLAM3, exp_057 VINS-Fusion.
    # Not part of the 70-cell grid (make_paper_tables filters on ENH_ORDER); reported in its own table.
    cells.append(dict(exp="exp_047", method="ORB-SLAM3 mono-inertial", family="mono VIO (classical)", enh="resample",
                      fmt="B", dir="orbslam3_mclab_resample", platform="CPU-Docker"))
    cells.append(dict(exp="exp_057", method="VINS-Fusion mono-inertial", family="mono VIO (classical)", enh="resample",
                      fmt="B", dir="vinsfusion_mclab_resample", platform="CPU-Docker"))
    # Fusion / anchoring cells (post-hoc on stored VO)
    # LEGACY (exp_122-125, 147-148): depth written into column z of the VO's own OpenCV frame = FORWARD axis
    # (audit 2026-08-27 finding 15). Scored for the record, family "legacy-anchor", excluded from paper tables.
    for exp, base, name in [("exp_122", "DPVO", "DPVO + barometer-Z anchor (legacy axis)"),
                            ("exp_124", "DROID-SLAM", "DROID-SLAM + barometer-Z anchor (legacy axis)"),
                            ("exp_123", "DPVO", "DPVO + barometer-Z + gyro-yaw (legacy axis)"),
                            ("exp_125", "DROID-SLAM", "DROID-SLAM + barometer-Z + gyro-yaw (legacy axis)")]:
        cells.append(dict(exp=exp, method=name, family="legacy-anchor", enh="raw", fmt="T",
                          dir=f"depth_anchor/{exp}", platform="CPU", base=base))
    for exp, base, name in [("exp_147", "DPVO", "DPVO + rangefinder-Z anchor (legacy axis)"),
                            ("exp_148", "DROID-SLAM", "DROID-SLAM + rangefinder-Z anchor (legacy axis)")]:
        cells.append(dict(exp=exp, method=name, family="legacy-anchor", enh="raw", fmt="T",
                          dir=f"rangefinder_anchor/{exp}", platform="CPU", base=base))
    # exp_197-199 (gravity-aligned anchoring): INVALID -- audit 2026-09-01 finding C1. barometer.csv::pressure_pa is
    # NOT in Pa of water column (~245 units/m, not rho*g = 10055 Pa/m), so the substituted "depth" spanned ~1.7 cm
    # instead of ~0.7 m. Kept for traceability, excluded from all paper tables (family/note below).
    for exp, base, name in [("exp_197", "TartanVO (scale-free)", "TartanVO (scale-free) + barometer-Z anchor (INVALID unit)"),
                            ("exp_198", "DPVO", "DPVO + barometer-Z anchor (INVALID unit)"),
                            ("exp_199", "DROID-SLAM", "DROID-SLAM + barometer-Z anchor (INVALID unit)")]:
        cells.append(dict(exp=exp, method=name, family="legacy-anchor (invalid barometer unit)", enh="raw", fmt="T",
                          dir=f"depth_anchor/{exp}", platform="CPU", base=base))
    return cells


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def _load_gt(seq):
    p = ntnu_data_root() / seq / "groundtruth.tum"
    if not p.exists():
        return None
    arr = np.loadtxt(p)
    return arr  # ts x y z qx qy qz qw


def _n_input_frames(seq):
    p = ntnu_data_root() / seq / "timestamps.txt"
    if p.exists():
        n = sum(1 for line in open(p) if line.strip())
        return n, "timestamps.txt"
    return N_INPUT_FRAMES_FALLBACK[seq], "fallback-constant"


def _seq_duration(seq):
    """Image-stream duration [s] from <ntnu_data_root>/<seq>/timestamps.txt (first col), else n/20 Hz."""
    p = ntnu_data_root() / seq / "timestamps.txt"
    if p.exists():
        ts = np.loadtxt(p, usecols=0)
        return float(ts[-1] - ts[0])
    return N_INPUT_FRAMES_FALLBACK[seq] / CAM_HZ


def _time_yield(ts_emitted, seq_dur):
    """Fraction of the sequence duration covered by emitted poses (gaps > GAP_MAX are uncovered)."""
    if len(ts_emitted) < 2 or seq_dur <= 0:
        return 0.0
    d = np.diff(np.sort(ts_emitted))
    return float(min(1.0, np.sum(d[d <= GAP_MAX]) / seq_dur))


def _read_pred_B(d: Path):
    """All EMITTED poses of a classical system, as "ts x y z qx qy qz qw" (seconds).

    Preference order matters: the runners' pred_poses.txt holds only the pGT-MATCHED subset, so reading it
    first would make gt_coverage == 1 and pose_yield == matched/input for those cells while other cells
    (read from the raw dump) use emitted/input.  The raw dumps are therefore read first:
      ORB-SLAM3  -> f_mclab.txt   (SaveTrajectoryEuRoC, per-frame, timestamps in ns)
      VINS-Fusion-> vio.csv       (Estimator::printStatistics, ts(ns) x y z qw qx qy qz ...)
    pred_poses.txt is the fallback only.
    """
    f = d / "f_mclab.txt"
    if f.exists() and f.stat().st_size > 0:
        a = np.loadtxt(f)
        a = a if a.ndim == 2 else a[None, :]
        a[:, 0] /= 1e9
        return a
    vio = d / "vio.csv"
    if vio.exists() and vio.stat().st_size > 0:
        rows = []
        for line in vio.read_text(errors="ignore").splitlines():
            parts = line.strip().rstrip(",").split(",")
            if len(parts) < 8:
                continue
            try:
                rows.append([float(x) for x in parts[:8]])
            except ValueError:
                continue
        if rows:
            a = np.array(rows)
            a[:, 0] /= 1e9
            return np.column_stack([a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 5], a[:, 6], a[:, 7], a[:, 4]])
    p = d / "pred_poses.txt"          # fallback: pGT-matched subset only (coverage will read 1.0)
    if p.exists():
        arr = np.loadtxt(p, skiprows=1)
        return arr if arr.ndim == 2 else arr[None, :]
    return None


def _associate(pred_ts, gt):
    gt_ts = gt[:, 0]
    idx = np.searchsorted(gt_ts, pred_ts)
    idx = np.clip(idx, 1, len(gt_ts) - 1)
    left, right = idx - 1, idx
    choose_left = np.abs(gt_ts[left] - pred_ts) <= np.abs(gt_ts[right] - pred_ts)
    j = np.where(choose_left, left, right)
    ok = np.abs(gt_ts[j] - pred_ts) <= MAX_DT_ASSOC
    return j, ok


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def _rpe_dt(ts, pred_xyz_al, pred_R_al, gt_xyz, gt_R, dt=RPE_DT, tol=RPE_DT_TOL):
    """Relative pose error at a fixed time delta.

    Translation: drift of the Sim(3)-aligned prediction over dt, measured in the aligned WORLD frame
    (frame-convention agnostic).  Rotation: angle of rel_gt^-1 * rel_pred after removing the constant
    body<->camera extrinsic offset C (estimated as the chordal mean of R_gt_i^T R_pred_i; the pGT is
    expressed in the vehicle/IMU frame, the VO systems in the camera frame).
    Returns RMSE (m), RMSE (deg), n pairs, median (m), median (deg), |C| (deg).
    """
    # constant orientation offset between pGT body frame and (aligned) prediction frame
    C = Rotation.from_matrix(np.einsum("nji,njk->nik", gt_R, pred_R_al)).mean().as_matrix()
    pred_R_c = np.einsum("nij,kj->nik", pred_R_al, C)          # R_pred_al @ C^T
    off_deg = float(np.degrees(Rotation.from_matrix(C).magnitude()))
    t_err, r_err = [], []
    j = 0
    n = len(ts)
    for i in range(n):
        target = ts[i] + dt
        while j < n and ts[j] < target:
            j += 1
        if j >= n:
            break
        if abs(ts[j] - target) > tol:
            continue
        t_err.append(np.linalg.norm((gt_xyz[j] - gt_xyz[i]) - (pred_xyz_al[j] - pred_xyz_al[i])))
        dR = (gt_R[i].T @ gt_R[j]).T @ (pred_R_c[i].T @ pred_R_c[j])
        r_err.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    if not t_err:
        return float("nan"), float("nan"), 0, float("nan"), float("nan"), off_deg
    t_err, r_err = np.asarray(t_err), np.asarray(r_err)
    return (float(np.sqrt(np.mean(t_err ** 2))), float(np.sqrt(np.mean(r_err ** 2))), len(t_err),
            float(np.median(t_err)), float(np.median(r_err)), off_deg)


def _score(ts, pred, gt7, n_emitted, n_input, ts_source, ts_emitted=None, seq_dur=None):
    """pred: (N,7) tx..qw ; gt7: (N,7) matched pGT ; ts: (N,) seconds (or synthetic).
    ts_emitted: timestamps of ALL emitted poses (for time coverage); defaults to ts."""
    pred_xyz, gt_xyz = pred[:, :3], gt7[:, :3]
    n = len(pred_xyz)
    te = ts if ts_emitted is None else ts_emitted
    sd = seq_dur if seq_dur else (te[-1] - te[0] if len(te) > 1 else 0.0)
    out = dict(n_matched=n, n_emitted=n_emitted, n_input_frames=n_input,
               gt_coverage=n / n_emitted if n_emitted else 0.0,
               pose_yield=n_emitted / n_input if n_input else 0.0,
               time_yield=_time_yield(np.asarray(te), sd), seq_duration_s=float(sd), ts_source=ts_source)
    if n < 10:
        out.update(status="FAIL_YIELD", note="fewer than 10 matched poses")
        return out
    s, R, t, al_sim3 = umeyama_alignment(pred_xyz, gt_xyz)
    _, R3, t3, al_se3 = umeyama_alignment_se3(pred_xyz, gt_xyz)
    e_sim3 = np.linalg.norm(al_sim3 - gt_xyz, axis=1)
    e_se3 = np.linalg.norm(al_se3 - gt_xyz, axis=1)
    out.update(ate_sim3_rmse=float(np.sqrt(np.mean(e_sim3 ** 2))), ate_sim3_median=float(np.median(e_sim3)),
               ate_se3_rmse=float(np.sqrt(np.mean(e_se3 ** 2))), ate_se3_median=float(np.median(e_se3)),
               scale=float(s), eval_traj_len_m=float(trajectory_length(gt_xyz)),
               eval_duration_s=float(ts[-1] - ts[0]),
               pose_rate_hz=float((n - 1) / (ts[-1] - ts[0])) if ts[-1] > ts[0] else float("nan"))
    out["ate_sim3_rel_pct"] = 100 * out["ate_sim3_rmse"] / out["eval_traj_len_m"]
    spread = float(np.sqrt(np.mean(np.sum((gt_xyz - gt_xyz.mean(0)) ** 2, axis=1))))   # RMS distance to centroid
    out["gt_spread_m"] = spread
    out["ate_sim3_over_spread"] = out["ate_sim3_rmse"] / spread if spread > 0 else float("nan")
    # RPE at fixed dt on Sim(3)-aligned prediction
    pred_R = Rotation.from_quat(pred[:, 3:7]).as_matrix()
    gt_R = Rotation.from_quat(gt7[:, 3:7]).as_matrix()
    pred_R_al = np.einsum("ij,njk->nik", R, pred_R)
    rt, rr, npairs, rtm, rrm, off = _rpe_dt(ts, al_sim3, pred_R_al, gt_xyz, gt_R)
    out.update(rpe_trans_1s=rt, rpe_rot_1s=rr, rpe_pairs=npairs, rpe_trans_1s_median=rtm,
               rpe_rot_1s_median=rrm, cam_body_offset_deg=off)
    # gates
    if out["time_yield"] < YIELD_MIN:
        out["status"] = "FAIL_YIELD"
    elif s < COLLAPSE_S or out["ate_sim3_over_spread"] >= COLLAPSE_REL:
        out["status"] = "FAIL_SCALE"          # collapsed: alignment no better than a single point
    elif not (SCALE_RANGE[0] <= s <= SCALE_RANGE[1]):
        out["status"] = "SCALEOUT"            # shape intact, scale grossly wrong: reported with a flag
    else:
        out["status"] = "OK"
    return out


# ---------------------------------------------------------------------------------------------
def _score_cell(cell, seq, gt, log_entry):
    d = RESULTS / cell["dir"]
    row = dict(exp_id=cell["exp"], method=cell["method"], family=cell["family"], enhancement=ENH_LABEL[cell["enh"]],
               seq=seq, platform=cell["platform"], fmt=cell["fmt"], source_file="", status="NO_DATA", note="")
    n_input, n_input_src = _n_input_frames(seq)
    row["n_input_src"] = n_input_src
    # crash flag from log
    if log_entry:
        s = log_entry.get("summary", {})
        for k in (f"docker_exit_{seq.replace('_', '')}", f"docker_exit_{seq}"):
            if k in s and s[k] not in (0, None):
                row["note"] = f"docker exit {s[k]}"
        st = s.get(f"{seq}_status")
        if st:
            row["note"] = (row["note"] + "; " + str(st)).strip("; ")

    try:
        if cell["fmt"] == "A":
            pf, gf = d / seq / "pred_poses.txt", d / seq / "gt_poses_matched.txt"
            if not pf.exists():
                return row
            pred = np.loadtxt(pf, skiprows=1); gt7 = np.loadtxt(gf, skiprows=1)
            m = json.load(open(d / seq / "metrics.json")) if (d / seq / "metrics.json").exists() else {}
            n_emitted = int(m.get("n_frames", n_input))
            # timestamps: real ones require the data drive; otherwise synthetic 20 Hz index time
            tsf = ntnu_data_root() / seq / "timestamps.txt"
            if tsf.exists() and gt is not None:
                img_ts = np.loadtxt(tsf, usecols=0) if os.path.getsize(tsf) else None
                img_ts = img_ts[:n_emitted]
                j, ok = _associate(img_ts, gt)
                if ok.sum() == len(pred):
                    ts, ts_source = img_ts[ok], "timestamps.txt"
                else:
                    ts, ts_source = np.arange(len(pred)) / CAM_HZ, f"index/{CAM_HZ:.0f}Hz (assoc mismatch)"
            else:
                ts, ts_source = np.arange(len(pred)) / CAM_HZ, f"index/{CAM_HZ:.0f}Hz"
            row["source_file"] = str(pf.relative_to(PROJECT_ROOT))
            row.update(_score(ts, pred, gt7, n_emitted, n_input, ts_source,
                              ts_emitted=np.arange(n_emitted) / CAM_HZ if "index" in ts_source else img_ts,
                              seq_dur=_seq_duration(seq)))
        elif cell["fmt"] in ("B", "T"):
            if cell["fmt"] == "B":
                arr = _read_pred_B(d / seq)
                src = d / seq
            else:
                p = d / f"{seq}_fused.tum"
                arr = np.loadtxt(p) if p.exists() else None
                src = p
            if arr is None or len(arr) == 0:
                n = row["note"].lower()
                row["status"] = ("FAIL_SCALE" if "collapse" in n else "FAIL_CRASH") if row["note"] else "NO_DATA"
                return row
            row["source_file"] = str(src.relative_to(PROJECT_ROOT))
            if gt is None:
                row["status"] = "NO_GT"; row["note"] = "groundtruth.tum not mounted"
                return row
            j, ok = _associate(arr[:, 0], gt)
            pred = arr[ok, 1:8]; gt7 = gt[j[ok], 1:8]; ts = arr[ok, 0]
            row.update(_score(ts, pred, gt7, len(arr), n_input, "pred timestamps",
                              ts_emitted=arr[:, 0], seq_dur=_seq_duration(seq)))
        elif cell["fmt"] == "C":
            pf, tf = d / seq / "pred_poses.txt", d / seq / "timestamps.txt"
            if not pf.exists():
                return row
            pred = np.loadtxt(pf)
            row["source_file"] = str(pf.relative_to(PROJECT_ROOT))
            if gt is None:
                row["status"] = "NO_GT"; return row
            ts = np.loadtxt(tf) if tf.exists() else None
            if ts is None:
                row["status"] = "NO_DATA"; row["note"] = "timestamps.txt missing"; return row
            n = min(len(ts), len(pred)); ts, pred = ts[:n], pred[:n]
            j, ok = _associate(ts, gt)
            row.update(_score(ts[ok], pred[ok], gt[j[ok], 1:8], n, n_input, "timestamps.txt",
                              ts_emitted=ts, seq_dur=_seq_duration(seq)))
    except Exception as ex:  # keep going; record the failure
        row["status"] = "ERROR"; row["note"] = f"{type(ex).__name__}: {ex}"
    return row


def _log_sim3(log_entry, seq):
    if not log_entry:
        return None
    s = log_entry.get("summary", {})
    for k in (f"ate_sim3_rmse_{seq.replace('_', '')}", f"ate_sim3_rmse_{seq}",
              f"ate_rmse_{seq.replace('_', '')}", f"ate_rmse_{seq}"):
        if k in s:
            return s[k]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    log = json.load(open(LOG_PATH))
    log = log if isinstance(log, list) else log["experiments"]
    by_id = {e["id"]: e for e in log}
    gts = {seq: _load_gt(seq) for seq in SEQS}
    print("pGT mounted:", {k: v is not None for k, v in gts.items()})

    rows = []
    for cell in _cells():
        if args.only and cell["exp"] not in args.only:
            continue
        for seq in SEQS:
            r = _score_cell(cell, seq, gts[seq], by_id.get(cell["exp"]))
            r["log_ate_sim3"] = _log_sim3(by_id.get(cell["exp"]), seq)
            if r.get("ate_sim3_rmse") is not None and r["log_ate_sim3"] is not None:
                r["log_consistency"] = "match" if abs(r["ate_sim3_rmse"] - r["log_ate_sim3"]) < 5e-3 else \
                    f"DRIFT {r['ate_sim3_rmse']:.3f} vs log {r['log_ate_sim3']:.3f}"
            rows.append(r)
            st = r["status"]
            v = f"Sim3 {r.get('ate_sim3_rmse', float('nan')):.3f}  SE3 {r.get('ate_se3_rmse', float('nan')):.3f}  " \
                f"s {r.get('scale', float('nan')):.3f}  tyield {r.get('time_yield', 0):.2f} rate {r.get('pose_rate_hz', 0):.1f}" if st in ("OK", "SCALEOUT", "FAIL_SCALE", "FAIL_YIELD") and "scale" in r else r["note"]
            print(f"{r['exp_id']:8s} {r['method'][:28]:28s} {r['enhancement']:14s} {seq}  {st:10s} {v}")

    OUT_DIR.mkdir(exist_ok=True)
    if args.only and (OUT_DIR / "benchmark_rescored.json").exists():
        # --only: MERGE into the existing canonical file instead of overwriting it (bug found 2026-09-27)
        old = json.load(open(OUT_DIR / "benchmark_rescored.json"))
        new_keys = {(r["exp_id"], r["seq"]) for r in rows}
        order = [c["exp"] for c in _cells()]
        merged = [r for r in old if (r["exp_id"], r["seq"]) not in new_keys] + rows
        merged.sort(key=lambda r: (order.index(r["exp_id"]) if r["exp_id"] in order else 999, r["seq"]))
        rows = merged
    fields = ["exp_id", "method", "family", "enhancement", "seq", "platform", "status", "ate_sim3_rmse", "ate_se3_rmse",
              "scale", "ate_sim3_median", "ate_se3_median", "ate_sim3_rel_pct", "rpe_trans_1s", "rpe_rot_1s",
              "rpe_pairs", "rpe_trans_1s_median", "rpe_rot_1s_median", "cam_body_offset_deg", "time_yield", "seq_duration_s", "pose_yield", "gt_coverage", "n_input_frames", "n_emitted", "n_matched", "pose_rate_hz",
              "eval_traj_len_m", "eval_duration_s", "gt_spread_m", "ate_sim3_over_spread", "ts_source", "n_input_src", "log_ate_sim3", "log_consistency",
              "source_file", "fmt", "note"]
    with open(OUT_DIR / "benchmark_rescored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(rows, open(OUT_DIR / "benchmark_rescored.json", "w"), indent=1, default=float)
    n_ok = sum(r["status"] in ("OK", "SCALEOUT") for r in rows)
    print(f"\nwrote {len(rows)} rows -> {OUT_DIR / 'benchmark_rescored.csv'}   OK={n_ok}  "
          f"{ {s: sum(r['status']==s for r in rows) for s in set(r['status'] for r in rows)} }")


if __name__ == "__main__":
    main()
