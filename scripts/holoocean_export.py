"""
HoloOcean multi-sensor export SPIKE  (UW-VO-Bench Step 1)
---------------------------------------------------------
Goal: prove HoloOcean can export SYNCHRONIZED stereo + IMU + pressure(depth)
+ DVL + ground-truth pose for a scripted trajectory, headless, to E:.

Run (with the dedicated venv):
  E:/sim-tools/holoocean-venv/Scripts/python.exe E:/sim-tools/holoocean_export_spike.py

Outputs -> E:/UW-SIM-OUTPUT/holoocean/spike_run/
  cam_left/000001.png, cam_right/000001.png, ...
  sensors.csv   (tick, sim_time + flattened IMU/DVL/Depth/Velocity/RangeFinder)
  pose.tum      (timestamp tx ty tz qx qy qz qw  -- ground truth)
  meta.json     (scenario + per-sensor frame counts -> the success proof)
"""

import os, sys, json, csv, traceback

# Redirect HoloOcean's data/worlds to E: (the variable IS 'HOLODECKPATH', confirmed in util.py)
os.environ.setdefault("HOLODECKPATH", r"E:/sim-tools/holoocean-data")

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import holoocean

OUT = r"E:/UW-SIM-OUTPUT/holoocean/spike_run"
WORLD = sys.argv[1] if len(sys.argv) > 1 else "OpenWater"  # Ocean-package world
PACKAGE = "Ocean"
TICKS_PER_SEC = 50
N_TICKS = 300            # ~6 s of data -- enough to prove sync, fast to run
CAM_W, CAM_H = 640, 480

SCENARIO = {
    "name": "uwvo_spike",
    "package_name": PACKAGE,
    "world": WORLD,
    "main_agent": "auv0",
    "ticks_per_sec": TICKS_PER_SEC,
    "agents": [{
        "agent_name": "auv0",
        "agent_type": "HoveringAUV",      # BlueROV2 -- has native stereo sockets
        "sensors": [
            {"sensor_type": "RGBCamera", "sensor_name": "LeftCamera",
             "socket": "CameraLeftSocket",
             "configuration": {"CaptureWidth": CAM_W, "CaptureHeight": CAM_H}},
            {"sensor_type": "RGBCamera", "sensor_name": "RightCamera",
             "socket": "CameraRightSocket",
             "configuration": {"CaptureWidth": CAM_W, "CaptureHeight": CAM_H}},
            {"sensor_type": "IMUSensor",       "socket": "IMUSocket"},
            {"sensor_type": "DepthSensor",     "socket": "DepthSocket"},   # pressure/depth
            {"sensor_type": "DVLSensor",       "socket": "DVLSocket"},
            {"sensor_type": "RangeFinderSensor", "socket": "DVLSocket"},
            {"sensor_type": "VelocitySensor"},
            {"sensor_type": "PoseSensor"},     # 4x4 ground-truth pose
        ],
        "control_scheme": 0,                   # 8 thruster values
        "location": [0, 0, -5],
        "rotation": [0, 0, 0],
    }],
}

SCALAR_SENSORS = ["IMUSensor", "DepthSensor", "DVLSensor",
                  "RangeFinderSensor", "VelocitySensor"]


def make_dirs():
    for sub in ("cam_left", "cam_right"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)


def list_worlds_hint():
    """If the chosen world is invalid, print what's actually installed."""
    cfg = os.path.join(os.environ["HOLODECKPATH"], holoocean.__version__,
                       PACKAGE, "config.json")
    try:
        with open(cfg) as f:
            data = json.load(f)
        worlds = [w.get("name") for w in data.get("worlds", [])]
        print(f"[hint] Worlds available in '{PACKAGE}': {worlds}", file=sys.stderr)
    except Exception as e:
        print(f"[hint] could not read package config ({cfg}): {e}", file=sys.stderr)


def save_image(arr, path):
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] >= 3:
        Image.fromarray(a[:, :, :3].astype(np.uint8)).save(path)
        return True
    return False


def pose_to_tum(t, T):
    T = np.asarray(T).reshape(4, 4)
    tx, ty, tz = T[:3, 3]
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x y z w
    return f"{t:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"


def main():
    make_dirs()
    counts = {k: 0 for k in
              ["LeftCamera", "RightCamera", "PoseSensor"] + SCALAR_SENSORS}

    print(f"[spike] launching HoloOcean headless: {PACKAGE}/{WORLD} "
          f"@ {TICKS_PER_SEC}Hz for {N_TICKS} ticks ...")
    try:
        env = holoocean.make(scenario_cfg=SCENARIO, show_viewport=False,
                             ticks_per_sec=TICKS_PER_SEC, verbose=False)
    except Exception:
        traceback.print_exc()
        list_worlds_hint()
        sys.exit(2)

    command = np.array([0, 0, 0, 0, 10, 10, 10, 10])  # gentle forward
    sensors_csv = open(os.path.join(OUT, "sensors.csv"), "w", newline="")
    pose_tum = open(os.path.join(OUT, "pose.tum"), "w")
    writer = None

    with env:
        for tick in range(1, N_TICKS + 1):
            state = env.step(command)
            t = tick / TICKS_PER_SEC
            row = {"tick": tick, "sim_time": round(t, 6)}

            if "LeftCamera" in state and save_image(
                    state["LeftCamera"], os.path.join(OUT, "cam_left", f"{tick:06d}.png")):
                counts["LeftCamera"] += 1
            if "RightCamera" in state and save_image(
                    state["RightCamera"], os.path.join(OUT, "cam_right", f"{tick:06d}.png")):
                counts["RightCamera"] += 1

            if "PoseSensor" in state:
                pose_tum.write(pose_to_tum(t, state["PoseSensor"]))
                counts["PoseSensor"] += 1

            for s in SCALAR_SENSORS:
                if s in state:
                    flat = np.asarray(state[s]).flatten()
                    for i, v in enumerate(flat):
                        row[f"{s}_{i}"] = float(v)
                    counts[s] += 1

            if writer is None:
                writer = csv.DictWriter(sensors_csv, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)

    sensors_csv.close()
    pose_tum.close()

    meta = {"scenario": SCENARIO, "n_ticks": N_TICKS,
            "ticks_per_sec": TICKS_PER_SEC, "frame_counts": counts,
            "output_dir": OUT}
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("[spike] DONE. Frame counts:")
    for k, v in counts.items():
        print(f"    {k:18s}: {v}")
    print(f"[spike] outputs in {OUT}")


if __name__ == "__main__":
    main()
