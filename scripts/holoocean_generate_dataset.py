r"""
HoloOcean multi-sensor dataset GENERATOR  (UW-VO-Bench Stage 9, Step 2)
=======================================================================
Config-driven generator for the privileged-sensor teacher->student arc.
Produces synchronized stereo + IMU + DVL + depth(pressure) + rangefinder
+ velocity + ground-truth pose, with REALISTIC motion and sensor noise.

REALISM (regenerated 2026-05-31, grounded in real BlueROV2 data):
- Motion is driven by WAYPOINT shapes followed via a carrot / pure-pursuit
  pacer through the BlueROV2 PID controller (control_scheme 1). This yields
  organic overshoot/settling dynamics and valid IMU -- NOT analytic curves.
- Speed is capped at ~0.5 m/s and curvature is gentle, matching the Ocean
  Systems Lab (Heriot-Watt) real BlueROV2 tank dataset
  (E:/sim-tools/osl_bluerov_traj; 39 runs: median 0.52 m/s, path 80-405 m,
  z-range ~3.5 m, heading change ~0.047 rad/step). We MATCH these statistics;
  we do NOT replay the real paths (the real NTNU set stays held-out, and OSL
  is not our benchmark, so no test-set leakage).
- Vibration lives in the SENSORS (PID dynamics + time-varying currents ->
  realistic IMU/image jitter), NOT in the ground-truth pose track (real GT is
  smooth/filtered; faking pose wobble would corrupt the clean labels).

Vehicle: BlueROV2. Stereo = two RGBCameras at a manual agent-frame baseline
(BlueROV2 has only one CameraSocket).

Run (dedicated venv; HOLODECKPATH points to the worlds on E:):
  set HOLODECKPATH=E:\sim-tools\holoocean-data
  E:\sim-tools\holoocean-venv\Scripts\python.exe scripts\holoocean_generate_dataset.py --stage real16

Stages:
  smoke   : 3 short pool sequences                      (debug pipeline)
  real16  : 16 seqs, mostly ~100 m + a few ~300 m, OSL-grounded (PoC dataset)
  full    : larger, only after PoC shows signal

Output (NOT in repo -- too large):
  E:\UW-SIM-OUTPUT\holoocean\<name>\seq_XXXX\
     cam_left/000001.png ... cam_right/000001.png ...
     sensors.csv   (per-tick IMU/DVL/Depth/RangeFinder/Velocity, flattened)
     pose.tum      (timestamp tx ty tz qx qy qz qw  -- clean GT)
     meta.json     (scenario + motion spec + DR + RNG seed + realized stats)
  Plus dataset_manifest.json listing every sequence + split.
"""

import os, sys, json, csv, argparse, math

os.environ.setdefault("HOLODECKPATH", r"E:/sim-tools/holoocean-data")

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import holoocean

# --------------------------------------------------------------------------
OUT_ROOT = r"E:/UW-SIM-OUTPUT/holoocean"
PACKAGE = "Ocean"
TICKS_PER_SEC = 200
DT = 1.0 / TICKS_PER_SEC
CAM_W, CAM_H = 640, 480
STEREO_BASELINE_M = 0.30
CAM_FORWARD_OFFSET_M = 0.20

# Motion realism (matched to OSL real BlueROV2 stats)
DES_SPEED = 0.5          # m/s cruise (OSL median 0.52)
LOOKAHEAD = 0.8          # m carrot look-ahead for pure-pursuit
WP_SPACING = 2.5         # m nominal spacing between generated waypoints

HZ = {"cam": 20, "imu": 200, "depth": 100, "dvl": 10, "range": 20, "vel": 50, "pose": 20}

NOISE = {
    "imu":   {"AccelSigma": 0.00277, "AngVelSigma": 0.00123,
              "AccelBiasSigma": 0.00141, "AngVelBiasSigma": 0.00388, "ReturnBias": True},
    "dvl":   {"Elevation": 22.5, "VelSigma": 0.02626, "RangeSigma": 0.1,
              "ReturnRange": True, "MaxRange": 50},
    "depth": {"Sigma": 0.255},
    "range": {"LaserMaxDistance": 50, "LaserCount": 1, "LaserAngle": -90},
}
SCALAR_SENSORS = ["IMUSensor", "DepthSensor", "DVLSensor",
                  "RangeFinderSensor", "VelocitySensor"]

# Per-world spatial box (half-extent, depth-center, 3D depth amplitude).
# Patterns are space-filling/looping so long paths fit a bounded volume
# (mirrors OSL: 230 m paths inside a small tank by looping).
WORLD_BOX = {
    "SimpleUnderwater": dict(half=22.0, zc=-6.0, zamp=1.6),   # enclosed pool analog
    "PierHarbor":       dict(half=40.0, zc=-10.0, zamp=1.8),  # open w/ structure
    "OpenWater":        dict(half=45.0, zc=-12.0, zamp=2.0),
}


# --------------------------------------------------------------------------
# Scenario (PID control scheme 1: command [des_x,des_y,des_z, roll,pitch,yaw])
# --------------------------------------------------------------------------
def build_scenario(world, start_loc, start_rot, clean=False):
    def noise(key):
        return {} if clean else NOISE.get(key, {})
    half_b = STEREO_BASELINE_M / 2.0
    fwd = CAM_FORWARD_OFFSET_M
    sensors = [
        {"sensor_type": "RGBCamera", "sensor_name": "LeftCamera",
         "location": [fwd, half_b, 0.0], "Hz": HZ["cam"],
         "configuration": {"CaptureWidth": CAM_W, "CaptureHeight": CAM_H}},
        {"sensor_type": "RGBCamera", "sensor_name": "RightCamera",
         "location": [fwd, -half_b, 0.0], "Hz": HZ["cam"],
         "configuration": {"CaptureWidth": CAM_W, "CaptureHeight": CAM_H}},
        {"sensor_type": "IMUSensor", "socket": "IMUSocket", "Hz": HZ["imu"],
         "configuration": noise("imu")},
        {"sensor_type": "DepthSensor", "socket": "DepthSocket", "Hz": HZ["depth"],
         "configuration": noise("depth")},
        {"sensor_type": "DVLSensor", "socket": "DVLSocket", "Hz": HZ["dvl"],
         "configuration": noise("dvl")},
        {"sensor_type": "RangeFinderSensor", "socket": "DVLSocket", "Hz": HZ["range"],
         "configuration": NOISE["range"]},
        {"sensor_type": "VelocitySensor", "socket": "COM", "Hz": HZ["vel"]},
        {"sensor_type": "PoseSensor", "socket": "COM", "Hz": HZ["pose"]},
    ]
    return {
        "name": "uwvo_gen", "package_name": PACKAGE, "world": world,
        "main_agent": "auv0", "ticks_per_sec": TICKS_PER_SEC,
        "current": {"vehicle_debugging": False},
        "agents": [{
            "agent_name": "auv0", "agent_type": "BlueROV2",
            "sensors": sensors,
            "control_scheme": 1,            # PID to desired global pose
            "location": list(start_loc), "rotation": list(start_rot),
        }],
    }


# --------------------------------------------------------------------------
# Waypoint shape generators -> Nx3 polyline of arc length >= target_len.
# Space-filling/looping so long paths fit a bounded box. `planar` keeps z flat;
# otherwise z is modulated with cumulative arc length (3D motion).
# --------------------------------------------------------------------------
def _zfun(planar, zc, zamp, period):
    if planar:
        return lambda s: zc
    return lambda s: zc + zamp * math.sin(2 * math.pi * s / period)

def _finish(pts, target_len):
    """Trim/extend a point list to ~target_len arc length."""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] <= target_len:
        return pts
    # truncate at target_len
    i = int(np.searchsorted(cum, target_len))
    return pts[:i + 1]

def wp_lawnmower(rng, L, box, planar):
    half, zc, zamp = box["half"], box["zc"], box["zamp"]
    lane = rng.uniform(3.0, 6.0)
    zf = _zfun(planar, zc, zamp, period=max(20.0, L / 4))
    pts, x, s, up = [], -half * 0.8, 0.0, True
    prev = None
    while s < L * 1.2 and x < half * 0.85:
        y0, y1 = (-half * 0.8, half * 0.8) if up else (half * 0.8, -half * 0.8)
        for y in (y0, y1):
            p = [x, y, zf(s)]
            if prev is not None:
                s += math.hypot(p[0] - prev[0], p[1] - prev[1])
            pts.append(p); prev = p
        x += lane; up = not up
    return _finish(pts, L)

def wp_spiral(rng, L, box, planar):
    half, zc, zamp = box["half"], box["zc"], box["zamp"]
    zf = _zfun(planar, zc, zamp, period=max(20.0, L / 5))
    pts, s, prev = [], 0.0, None
    a = rng.uniform(0.25, 0.45)          # radial growth per radian
    th = 0.0
    grow = True
    while s < L * 1.2:
        r = a * th
        if r > half * 0.85:
            grow = False
        if not grow:
            r = max(0.5, a * th)
            th -= 0.25
            if th <= 0:
                grow = True
        else:
            th += 0.25
        p = [r * math.cos(th), r * math.sin(th), zf(s)]
        if prev is not None:
            s += math.hypot(p[0] - prev[0], p[1] - prev[1])
        pts.append(p); prev = p
        if len(pts) > 5000:
            break
    return _finish(pts, L)

def wp_loops(rng, L, box, planar):
    half, zc, zamp = box["half"], box["zc"], box["zamp"]
    zf = _zfun(planar, zc, zamp, period=max(15.0, L / 6))
    rx, ry = rng.uniform(8, half * 0.8), rng.uniform(8, half * 0.8)
    cx, cy = rng.uniform(-5, 5), rng.uniform(-5, 5)
    pts, s, prev, th = [], 0.0, None, 0.0
    while s < L * 1.05:
        p = [cx + rx * math.cos(th), cy + ry * math.sin(th), zf(s)]
        if prev is not None:
            s += math.hypot(p[0] - prev[0], p[1] - prev[1])
        pts.append(p); prev = p
        th += 0.2
        if len(pts) > 5000:
            break
    return _finish(pts, L)

def wp_serpentine(rng, L, box, planar):
    half, zc, zamp = box["half"], box["zc"], box["zamp"]
    zf = _zfun(planar, zc, zamp, period=max(15.0, L / 5))
    amp = rng.uniform(half * 0.4, half * 0.7)
    k = rng.uniform(0.15, 0.3)
    pts, s, prev, x, up = [], 0.0, None, -half * 0.8, 1
    while s < L * 1.1:
        y = up * amp * math.sin(k * (x + half))
        p = [x, y, zf(s)]
        if prev is not None:
            s += math.hypot(p[0] - prev[0], p[1] - prev[1])
        pts.append(p); prev = p
        x += 1.5
        if x > half * 0.8:
            x = -half * 0.8; up *= -1
        if len(pts) > 5000:
            break
    return _finish(pts, L)

def wp_random_survey(rng, L, box, planar):
    half, zc, zamp = box["half"], box["zc"], box["zamp"]
    zf = _zfun(planar, zc, zamp, period=max(15.0, L / 6))
    pts, s, prev = [], 0.0, None
    cur = np.array([rng.uniform(-half*.6, half*.6), rng.uniform(-half*.6, half*.6)])
    heading = rng.uniform(0, 2*math.pi)
    while s < L * 1.05:
        heading += rng.uniform(-0.5, 0.5)           # gentle turns
        step = rng.uniform(3, 7)
        nxt = cur + step * np.array([math.cos(heading), math.sin(heading)])
        nxt = np.clip(nxt, -half*0.85, half*0.85)
        p = [nxt[0], nxt[1], zf(s)]
        if prev is not None:
            s += math.hypot(p[0]-prev[0], p[1]-prev[1])
        pts.append(p); prev = p; cur = nxt
        if len(pts) > 5000:
            break
    return _finish(pts, L)

def wp_helix(rng, L, box, planar):
    # always 3D: spiral in XY + monotonic depth ramp then back
    half, zc, zamp = box["half"], box["zc"], box["zamp"]
    r = rng.uniform(6, half * 0.6)
    pts, s, prev, th = [], 0.0, None, 0.0
    zspan = 3.0
    while s < L * 1.05:
        frac = (s / L)
        z = zc - zspan * (1 - abs(1 - 2*frac))      # down then up
        p = [r*math.cos(th), r*math.sin(th), z]
        if prev is not None:
            s += math.hypot(p[0]-prev[0], p[1]-prev[1])
        pts.append(p); prev = p; th += 0.2
        if len(pts) > 5000:
            break
    return _finish(pts, L)

SHAPES = {
    "lawnmower": wp_lawnmower, "spiral": wp_spiral, "loops": wp_loops,
    "serpentine": wp_serpentine, "random_survey": wp_random_survey, "helix": wp_helix,
}
# planar vs 3D is a per-sequence flag (except helix which is intrinsically 3D)
PLANAR_SHAPES = ["lawnmower", "spiral", "loops", "serpentine", "random_survey"]
THREED_SHAPES = ["helix", "spiral", "serpentine", "random_survey", "loops"]


# --------------------------------------------------------------------------
# Carrot / pure-pursuit pacing along a polyline at fixed speed
# --------------------------------------------------------------------------
def arclen(pts):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(seg)])

def carrot(pts, cum, s):
    s = np.clip(s, 0, cum[-1])
    i = int(np.searchsorted(cum, s)) - 1
    i = int(np.clip(i, 0, len(pts) - 2))
    seg = cum[i + 1] - cum[i]
    frac = 0.0 if seg < 1e-9 else (s - cum[i]) / seg
    pos = pts[i] + frac * (pts[i + 1] - pts[i])
    tang = pts[i + 1] - pts[i]
    yaw = math.degrees(math.atan2(tang[1], tang[0]))
    return pos, yaw


# --------------------------------------------------------------------------
# Domain randomization
# --------------------------------------------------------------------------
def sample_dr(rng):
    return {
        # Cap fog density: density>~2 washes BOTH stereo views into uniform haze
        # and destroys L-R parallax (the teacher's only real-rig-aligned privileged
        # signal). 0.4-1.8 still varies turbidity meaningfully while preserving stereo.
        "fog_density": round(float(rng.uniform(0.4, 1.8)), 3),
        "fog_depth":   round(float(rng.uniform(3.0, 8.0)), 3),
        "water_rgb":   [round(float(rng.uniform(0.1, 0.5)), 3),
                        round(float(rng.uniform(0.4, 0.8)), 3),
                        round(float(rng.uniform(0.6, 1.0)), 3)],
        "time_of_day": int(rng.integers(6, 19)),
        "current_base": [round(float(rng.uniform(-0.15, 0.15)), 3) for _ in range(3)],
        "current_amp":  round(float(rng.uniform(0.05, 0.20)), 3),
    }

def apply_dr_static(env, dr):
    env.water_fog(dr["fog_density"], dr["fog_depth"], *dr["water_rgb"])
    env.water_color(*dr["water_rgb"])
    try:
        env.change_time_of_day(dr["time_of_day"])
    except Exception:
        pass

def current_at(dr, t):
    """Time-varying current => realistic disturbance/vibration in the sensors."""
    if dr is None:
        return [0.0, 0.0, 0.0]
    b, a = dr["current_base"], dr["current_amp"]
    return [b[0] + a * math.sin(t / 2.3),
            b[1] + a * math.cos(t / 3.1),
            b[2] + 0.4 * a * math.sin(t / 1.7)]


# --------------------------------------------------------------------------
# IO helpers
# --------------------------------------------------------------------------
def save_image(arr, path):
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] >= 3:
        Image.fromarray(a[:, :, :3].astype(np.uint8)).save(path)
        return True
    return False

def pose_to_tum(t, T):
    T = np.asarray(T).reshape(4, 4)
    R = T[:3, :3]
    if abs(np.linalg.det(R)) < 1e-6:
        return None
    tx, ty, tz = T[:3, 3]
    q = Rotation.from_matrix(R).as_quat()
    return f"{t:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"


# --------------------------------------------------------------------------
# One sequence (carrot-paced PID waypoint following)
# --------------------------------------------------------------------------
def generate_sequence(seq_dir, world, shape, planar, target_len, seed,
                      do_dr=True, clean_noise=False):
    os.makedirs(os.path.join(seq_dir, "cam_left"), exist_ok=True)
    os.makedirs(os.path.join(seq_dir, "cam_right"), exist_ok=True)
    rng = np.random.default_rng(seed)
    dr = sample_dr(rng) if do_dr else None
    box = WORLD_BOX[world]

    pts = SHAPES[shape](rng, target_len, box, planar)
    cum = arclen(pts)
    total = float(cum[-1])
    start_loc = list(pts[0])
    _, start_yaw = carrot(pts, cum, LOOKAHEAD)

    scenario = build_scenario(world, start_loc, [0, 0, start_yaw], clean=clean_noise)

    counts = {k: 0 for k in ["LeftCamera", "RightCamera", "PoseSensor"] + SCALAR_SENSORS}
    sensors_csv = open(os.path.join(seq_dir, "sensors.csv"), "w", newline="")
    pose_tum = open(os.path.join(seq_dir, "pose.tum"), "w")
    writer = None

    max_ticks = int(total / DES_SPEED * TICKS_PER_SEC) + 600
    realized_speeds = []
    env = holoocean.make(scenario_cfg=scenario, show_viewport=False,
                         ticks_per_sec=TICKS_PER_SEC, verbose=False)
    s_travel = 0.0
    with env:
        if dr is not None:
            apply_dr_static(env, dr)
        for tick in range(1, max_ticks + 1):
            t = tick / TICKS_PER_SEC
            env.set_ocean_currents("auv0", current_at(dr, t))
            s_travel += DES_SPEED * DT
            tgt, yaw = carrot(pts, cum, s_travel + LOOKAHEAD)
            cmd = np.array([tgt[0], tgt[1], tgt[2], 0.0, 0.0, yaw], dtype=float)
            state = env.step(cmd)
            row = {"tick": tick, "sim_time": round(t, 6)}

            if "LeftCamera" in state and save_image(
                    state["LeftCamera"], os.path.join(seq_dir, "cam_left", f"{tick:06d}.png")):
                counts["LeftCamera"] += 1
            if "RightCamera" in state and save_image(
                    state["RightCamera"], os.path.join(seq_dir, "cam_right", f"{tick:06d}.png")):
                counts["RightCamera"] += 1
            if "PoseSensor" in state:
                line = pose_to_tum(t, state["PoseSensor"])
                if line is not None:
                    pose_tum.write(line); counts["PoseSensor"] += 1
            for s in SCALAR_SENSORS:
                if s in state:
                    flat = np.asarray(state[s]).flatten()
                    for i, v in enumerate(flat):
                        row[f"{s}_{i}"] = float(v)
                    counts[s] += 1
            if "VelocitySensor" in state:
                realized_speeds.append(float(np.linalg.norm(np.asarray(state["VelocitySensor"]))))
            if writer is None:
                writer = csv.DictWriter(sensors_csv, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            if s_travel >= total:
                break

    sensors_csv.close(); pose_tum.close()
    med_speed = float(np.median(realized_speeds)) if realized_speeds else 0.0
    meta = {
        "world": world, "shape": shape, "planar": planar, "agent": "BlueROV2",
        "target_path_len_m": target_len, "polyline_len_m": round(total, 2),
        "des_speed_m_s": DES_SPEED, "realized_median_speed_m_s": round(med_speed, 3),
        "ticks_run": counts["IMUSensor"], "ticks_per_sec": TICKS_PER_SEC,
        "stereo_baseline_m": STEREO_BASELINE_M, "cam_resolution": [CAM_W, CAM_H],
        "sensor_rates_hz": HZ, "noise_profile": ("clean" if clean_noise else NOISE),
        "domain_randomization": dr, "rng_seed": int(seed), "frame_counts": counts,
    }
    json.dump(meta, open(os.path.join(seq_dir, "meta.json"), "w"), indent=2)
    return counts, meta


# --------------------------------------------------------------------------
# Stage plans
# --------------------------------------------------------------------------
def _mk(world, shape, planar, length):
    return dict(world=world, shape=shape, planar=planar, length=length)

def stage_plan(stage):
    if stage == "smoke":
        return [_mk("SimpleUnderwater", "loops", True, 25),
                _mk("SimpleUnderwater", "helix", False, 25),
                _mk("PierHarbor", "serpentine", True, 25)]
    if stage == "real16":
        # 16 seqs: mostly ~100 m + a few ~300 m; 50/50 planar/3D; 2 envs;
        # all 6 shapes represented. Length pattern: indices 3,9,14 -> 300 m.
        envs = ["SimpleUnderwater", "PierHarbor"]
        plan = []
        for k in range(16):
            world = envs[k % 2]
            planar = (k % 2 == 0)                       # alternate planar / 3D
            if planar:
                shape = PLANAR_SHAPES[(k // 2) % len(PLANAR_SHAPES)]
            else:
                shape = THREED_SHAPES[(k // 2) % len(THREED_SHAPES)]
            length = 300 if k in (3, 9, 14) else 100
            plan.append(_mk(world, shape, planar, length))
        return plan
    if stage == "full":
        envs = ["SimpleUnderwater", "PierHarbor", "OpenWater"]
        plan = []
        for k in range(48):
            world = envs[k % 3]
            planar = (k % 2 == 0)
            shape = (PLANAR_SHAPES if planar else THREED_SHAPES)[(k // 2) % 5]
            length = 300 if k % 6 == 5 else 120
            plan.append(_mk(world, shape, planar, length))
        return plan
    raise ValueError(f"unknown stage {stage}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "real16", "full"], default="smoke")
    ap.add_argument("--name", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--clean-noise", action="store_true")
    args = ap.parse_args()

    name = args.name or args.stage
    dataset_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(dataset_dir, exist_ok=True)
    plan = stage_plan(args.stage)
    if args.limit:
        plan = plan[:args.limit]

    print(f"[gen] stage={args.stage} dataset='{name}' sequences={len(plan)} -> {dataset_dir}")
    manifest = {"stage": args.stage, "name": name, "n_sequences": len(plan),
                "ticks_per_sec": TICKS_PER_SEC, "des_speed_m_s": DES_SPEED, "sequences": []}

    for idx, spec in enumerate(plan):
        seq_name = f"seq_{idx:04d}"
        seq_dir = os.path.join(dataset_dir, seq_name)
        seed = 2000 + idx
        kind = "planar" if spec["planar"] else "3D"
        print(f"[gen] {seq_name}: {spec['world']} {spec['shape']}({kind}) "
              f"len~{spec['length']}m seed={seed}")
        try:
            counts, meta = generate_sequence(
                seq_dir, spec["world"], spec["shape"], spec["planar"],
                spec["length"], seed, do_dr=True, clean_noise=args.clean_noise)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[gen] !! {seq_name} FAILED: {e}")
            manifest["sequences"].append({"name": seq_name, "status": "failed",
                                          "error": str(e), **spec})
            continue
        split = "val" if idx % 5 == 4 else "train"
        manifest["sequences"].append({
            "name": seq_name, "status": "ok", "split": split,
            "world": spec["world"], "shape": spec["shape"], "planar": spec["planar"],
            "target_len_m": spec["length"], "polyline_len_m": meta["polyline_len_m"],
            "realized_median_speed_m_s": meta["realized_median_speed_m_s"],
            "frame_counts": counts})
        print(f"[gen]    -> L/R {counts['LeftCamera']}/{counts['RightCamera']} "
              f"pose {counts['PoseSensor']} len={meta['polyline_len_m']}m "
              f"v~{meta['realized_median_speed_m_s']} [{split}]")

    json.dump(manifest, open(os.path.join(dataset_dir, "dataset_manifest.json"), "w"), indent=2)
    ok = sum(1 for s in manifest["sequences"] if s.get("status") == "ok")
    print(f"[gen] DONE: {ok}/{len(plan)} sequences ok. manifest -> "
          f"{os.path.join(dataset_dir, 'dataset_manifest.json')}")


if __name__ == "__main__":
    main()
