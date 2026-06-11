r"""
Validate an OSL-replay HoloOcean dataset (UW-VO-Bench Stage 9).

For every seq_* with meta.json motion=osl_replay:
  - reconstruct the transformed RECORDED trajectory (source CSV + stored
    yaw rotation / z offset -- the fit is deterministic given those),
  - overlay recorded vs realized (pose.tum) in XY, z(t), and speed(t),
  - print a per-seq fidelity table (xy/z RMSE, speed RMSE, stereo health).

Runs on host python (numpy/matplotlib only -- no holoocean import).

Usage:
  python scripts/holoocean_validate_replay.py E:/UW-SIM-OUTPUT/holoocean/osl_smoke
  python scripts/holoocean_validate_replay.py E:/UW-SIM-OUTPUT/holoocean/osl12
"""

import os, sys, json, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OSL_DIR = r"E:/sim-tools/osl_bluerov_traj/dataset"


def load_osl_run(csv_path):
    cols = {k: [] for k in ("x", "y", "z", "qx", "qy", "qz", "qw", "Bu", "Bv", "Bw")}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    pos = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
    spd = np.linalg.norm(np.stack([cols["Bu"], cols["Bv"], cols["Bw"]], axis=1), axis=1)
    dpos = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    moving = spd[:-1] > 0.05
    dt = float(np.median(dpos[moving] / spd[:-1][moving]))
    t = np.arange(len(pos)) * dt
    return pos, spd, t


def reconstruct_transform(pos, meta):
    """Re-apply the rigid fit stored in meta (deterministic: theta + offsets)."""
    tf = meta["applied_transform"]
    theta = tf["yaw_rotation_rad"]
    c, s = math.cos(theta), math.sin(theta)
    out = pos.copy()
    xy = out[:, :2] - out[:, :2].mean(axis=0)
    out[:, :2] = xy @ np.array([[c, -s], [s, c]]).T
    for ax, off in enumerate(tf.get("xy_offsets_m", [0.0, 0.0])):
        out[:, ax] += off
    out[:, 2] += tf["z_offset_to"] - float(np.median(out[:, 2]))
    return out


def load_tum(path):
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1:4]


def load_realized_speed(seq_dir):
    """(t, |v|) from VelocitySensor columns of sensors.csv (50 Hz rows)."""
    ts, sp = [], []
    with open(os.path.join(seq_dir, "sensors.csv"), newline="") as f:
        for row in csv.DictReader(f):
            v0 = row.get("VelocitySensor_0", "")
            if v0 not in ("", None):
                v = [float(row[f"VelocitySensor_{i}"]) for i in range(3)]
                ts.append(float(row["sim_time"]))
                sp.append(float(np.linalg.norm(v)))
    return np.asarray(ts), np.asarray(sp)


def plot_seq(seq_dir, meta, out_png):
    pos_rec, spd_rec, t_rec = load_osl_run(os.path.join(OSL_DIR, meta["source_csv"]))
    pos_rec = reconstruct_transform(pos_rec, meta)
    t_rl, pos_rl = load_tum(os.path.join(seq_dir, "pose.tum"))
    t_v, spd_rl = load_realized_speed(seq_dir)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    ax.plot(pos_rec[:, 0], pos_rec[:, 1], "k-", lw=1.0, label="recorded (OSL)")
    ax.plot(pos_rl[:, 0], pos_rl[:, 1], "r-", lw=0.8, alpha=0.8, label="realized (sim GT)")
    ax.set_title(f"{os.path.basename(seq_dir)}  XY  ({meta['source_csv']})")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.axis("equal"); ax.legend()

    ax = axes[1]
    ax.plot(t_rec, pos_rec[:, 2], "k-", lw=1.0, label="recorded z")
    ax.plot(t_rl, pos_rl[:, 2], "r-", lw=0.8, alpha=0.8, label="realized z")
    ax.set_title("depth profile"); ax.set_xlabel("t [s]"); ax.set_ylabel("z [m]")
    ax.legend()

    ax = axes[2]
    ax.plot(t_rec, spd_rec, "k-", lw=0.8, label="recorded speed")
    if len(t_v):
        ax.plot(t_v, spd_rl, "r-", lw=0.6, alpha=0.7, label="realized speed")
    ax.set_title("speed profile (must be time-varying!)")
    ax.set_xlabel("t [s]"); ax.set_ylabel("m/s"); ax.legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else r"E:/UW-SIM-OUTPUT/holoocean/osl_smoke"
    plots = os.path.join(ds, "_plots")
    os.makedirs(plots, exist_ok=True)
    man_path = os.path.join(ds, "dataset_manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else None

    rows = []
    for seq in sorted(d for d in os.listdir(ds) if d.startswith("seq_")):
        seq_dir = os.path.join(ds, seq)
        meta_p = os.path.join(seq_dir, "meta.json")
        if not os.path.exists(meta_p):
            continue
        meta = json.load(open(meta_p))
        if meta.get("motion") != "osl_replay":
            continue
        plot_seq(seq_dir, meta, os.path.join(plots, f"{seq}_overlay.png"))
        tr = meta.get("track_fidelity", {})
        rows.append([seq, meta["source_csv"], meta["duration_s"],
                     meta["recorded_median_speed_m_s"],
                     meta["realized_median_speed_m_s"],
                     meta.get("realized_vs_recorded_speed_rmse"),
                     tr.get("rmse_xy_m"), tr.get("rmse_z_m"),
                     meta.get("stereo_health"),
                     meta["frame_counts"]["LeftCamera"]])

    hdr = ["seq", "source", "dur_s", "v_rec", "v_real", "v_rmse",
           "xy_rmse", "z_rmse", "stereo", "frames"]
    w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(str(v).ljust(w[i]) for i, v in enumerate(r)))

    if manifest:
        splits = {}
        for s in manifest["sequences"]:
            splits.setdefault(s.get("split", "?"), []).append(
                (s["name"], s.get("status")))
        print("\nsplits:")
        for k, v in splits.items():
            print(f"  {k}: {[n for n, _ in v]}")
        bad = [s["name"] for s in manifest["sequences"] if s.get("status") != "ok"]
        print(f"non-ok sequences: {bad if bad else 'none'}")
    print(f"\nplots -> {plots}")


if __name__ == "__main__":
    main()
