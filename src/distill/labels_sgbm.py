r"""
Privileged metric-depth labels from osl12 stereo pairs (Stage 9 Phase A).

SGBM stereo matching on the simulated stereo rig (parallel cameras, pure
0.30 m lateral baseline, fx=fy=320 from the 90-degree FOV at 640x480 ->
already rectified):  Z = fx * B / disparity = 96.0 / disp  [m].

These labels are the PRIVILEGED signal: they exist only at training time
(the student sees one camera at test time). Pure geometry, no learning.

Outputs per sequence (every 5th camera frame; 20 Hz is redundant at ~2.5 cm
per frame):
  E:/UW-SIM-OUTPUT/holoocean/osl12/_depth_sgbm/<seq>/<tick>.png   uint16, mm
  E:/UW-SIM-OUTPUT/holoocean/osl12/_depth_sgbm/<seq>/index.json   stats per frame

Sanity checks (frames failing -> excluded from index):
  - valid-disparity fraction >= 30 %
  - physics cross-check vs the DOWNWARD RangeFinder: with a 90-deg FOV and
    level pitch the bottom image rows view the floor at ~45 deg, so their
    median depth should be ~= sqrt(2) * altitude. (The DVL/rangefinder look
    DOWN while SGBM looks FORWARD -- the Stage 6 lesson -- so only the
    bottom-row band is geometrically comparable.) Reported as a per-seq
    ratio distribution; loose acceptance, it guards gross calibration bugs.

Usage:
  python -m src.distill.labels_sgbm                    # all seqs
  python -m src.distill.labels_sgbm --seq seq_0009     # one seq
  python -m src.distill.labels_sgbm --viz 5            # also dump N color vizes per seq
"""

import os, json, csv, argparse
import numpy as np
import cv2

DATASET = r"E:/UW-SIM-OUTPUT/holoocean/osl12"
OUT_NAME = "_depth_sgbm"
FX = 320.0
BASELINE_M = 0.30
FXB = FX * BASELINE_M              # 96.0 -> Z = FXB / disp
FRAME_STRIDE = 5                   # every 5th camera frame (4 Hz labels)
DEPTH_MIN_M, DEPTH_MAX_M = 0.3, 20.0
VALID_FRAC_MIN = 0.30
BOTTOM_BAND = 0.20                 # bottom 20 % rows for the floor cross-check
TICKS_PER_SEC = 200


def make_sgbm():
    block = 7
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=192,                 # depth >= 0.5 m
        blockSize=block,
        P1=8 * 3 * block * block,
        P2=32 * 3 * block * block,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def depth_from_pair(sgbm, left_bgr, right_bgr):
    lg = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    disp = sgbm.compute(lg, rg).astype(np.float32) / 16.0
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = FXB / disp
    valid = (disp > 0.5) & (depth >= DEPTH_MIN_M) & (depth <= DEPTH_MAX_M)
    depth[~valid] = 0.0
    return depth, valid


def load_rangefinder(seq_dir):
    """(t, altitude_m) from sensors.csv RangeFinderSensor_0 (20 Hz rows)."""
    ts, vals = [], []
    with open(os.path.join(seq_dir, "sensors.csv"), newline="") as f:
        for row in csv.DictReader(f):
            v = row.get("RangeFinderSensor_0", "")
            if v not in ("", None):
                ts.append(float(row["sim_time"]))
                vals.append(float(v))
    return np.asarray(ts), np.asarray(vals)


def process_seq(seq_dir, out_dir, viz_n=0):
    os.makedirs(out_dir, exist_ok=True)
    left_dir = os.path.join(seq_dir, "cam_left")
    right_dir = os.path.join(seq_dir, "cam_right")
    names = sorted(os.listdir(left_dir))[::FRAME_STRIDE]
    rf_t, rf_v = load_rangefinder(seq_dir)
    sgbm = make_sgbm()

    index, ratios, n_reject = [], [], 0
    viz_every = max(1, len(names) // viz_n) if viz_n else 0
    for i, nm in enumerate(names):
        l = cv2.imread(os.path.join(left_dir, nm))
        r = cv2.imread(os.path.join(right_dir, nm))
        if l is None or r is None:
            continue
        depth, valid = depth_from_pair(sgbm, l, r)
        frac = float(valid.mean())
        if frac < VALID_FRAC_MIN:
            n_reject += 1
            continue
        tick = int(os.path.splitext(nm)[0])
        t = tick / TICKS_PER_SEC

        # floor cross-check: bottom rows vs sqrt(2) * rangefinder altitude
        band = depth[int(depth.shape[0] * (1 - BOTTOM_BAND)):, :]
        band_v = band[band > 0]
        ratio = None
        if len(band_v) > 200 and len(rf_t):
            alt = float(np.interp(t, rf_t, rf_v))
            if alt > 0.2:
                ratio = float(np.median(band_v) / (np.sqrt(2.0) * alt))
                ratios.append(ratio)

        cv2.imwrite(os.path.join(out_dir, f"{tick:06d}.png"),
                    (depth * 1000.0).astype(np.uint16))
        index.append({"tick": tick, "t": round(t, 4), "file": f"{tick:06d}.png",
                      "valid_frac": round(frac, 3),
                      "median_depth_m": round(float(np.median(depth[valid])), 3),
                      "floor_ratio": None if ratio is None else round(ratio, 3)})
        if viz_n and i % viz_every == 0:
            d8 = np.clip(depth / 8.0 * 255, 0, 255).astype(np.uint8)
            viz = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
            viz[depth == 0] = 0
            cv2.imwrite(os.path.join(out_dir, f"_viz_{tick:06d}.png"),
                        np.hstack([l, viz]))

    summary = {
        "n_labels": len(index), "n_rejected": n_reject,
        "frame_stride": FRAME_STRIDE, "fx": FX, "baseline_m": BASELINE_M,
        "valid_frac_median": round(float(np.median([e["valid_frac"] for e in index])), 3) if index else 0,
        "median_depth_m": round(float(np.median([e["median_depth_m"] for e in index])), 3) if index else 0,
        "floor_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "floor_ratio_iqr": [round(float(np.percentile(ratios, q)), 3) for q in (25, 75)] if ratios else None,
    }
    json.dump({"summary": summary, "frames": index},
              open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=None, help="single sequence (e.g. seq_0009)")
    ap.add_argument("--viz", type=int, default=0, help="dump N colormapped vizes per seq")
    args = ap.parse_args()

    man = json.load(open(os.path.join(DATASET, "dataset_manifest.json")))
    seqs = [s["name"] for s in man["sequences"] if s["status"] == "ok"]
    if args.seq:
        seqs = [args.seq]

    for seq in seqs:
        out_dir = os.path.join(DATASET, OUT_NAME, seq)
        s = process_seq(os.path.join(DATASET, seq), out_dir, viz_n=args.viz)
        print(f"[sgbm] {seq}: {s['n_labels']} labels ({s['n_rejected']} rejected) "
              f"valid~{s['valid_frac_median']} depth~{s['median_depth_m']}m "
              f"floor_ratio~{s['floor_ratio_median']} IQR={s['floor_ratio_iqr']}")


if __name__ == "__main__":
    main()
