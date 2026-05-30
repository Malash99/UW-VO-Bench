r"""
HoloOcean multi-sensor dataset GENERATOR  (UW-VO-Bench Stage 9, Step 2)
=======================================================================
Config-driven generator for the privileged-sensor teacher->student arc.
Produces synchronized stereo + IMU + DVL + depth(pressure) + rangefinder
+ velocity + ground-truth pose, with realistic sensor noise and per-sequence
domain randomization (turbidity / lighting / currents), across multiple
worlds and scripted trajectories.

Vehicle: BlueROV2 (the real Blue Robotics platform). BlueROV2 exposes a single
`CameraSocket`, so STEREO is built by mounting two RGBCameras at a manual
left/right offset (`STEREO_BASELINE_M`) on the COM socket -- this lets us match
a real stereo baseline.

Run (dedicated venv; HOLODECKPATH must point to the worlds on E:):
  set HOLODECKPATH=E:\sim-tools\holoocean-data
  E:\sim-tools\holoocean-venv\Scripts\python.exe scripts\holoocean_generate_dataset.py --stage smoke

Stages (see plan ~/.claude/plans/so-look-the-needed-lexical-sky.md, Step 2F):
  smoke  : 4 traj x Tank, short                              (debug pipeline)
  pilot  : 32 traj x {Tank,PierHarbor} xDR, ~300 frames/side (GO/NO-GO gate)
  full   : 120 traj x {Tank,PierHarbor,OpenWater} (after pilot shows signal)

Output (NOT in repo -- too large):
  E:\UW-SIM-OUTPUT\holoocean\<dataset_name>\seq_XXXX\
     cam_left/000001.png ... cam_right/000001.png ...
     sensors.csv   (per-tick IMU/DVL/Depth/RangeFinder/Velocity, flattened)
     pose.tum      (timestamp tx ty tz qx qy qz qw  -- clean GT, no noise)
     meta.json     (full scenario + DR params + RNG seed + frame counts)
  Plus a top-level dataset_manifest.json listing every sequence + split.
"""

import os, sys, json, csv, argparse, math

# Worlds/data live on E: -- the env var is HOLODECKPATH (confirmed in util.py).
os.environ.setdefault("HOLODECKPATH", r"E:/sim-tools/holoocean-data")

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import holoocean

# --------------------------------------------------------------------------
# Constants aligned to the intended real platform (BlueROV2 + NTNU-like rig)
# --------------------------------------------------------------------------
OUT_ROOT = r"E:/UW-SIM-OUTPUT/holoocean"
PACKAGE = "Ocean"
TICKS_PER_SEC = 200            # IMU 200, depth 100, cam 20, DVL 10 all divide it
CAM_W, CAM_H = 640, 480        # close to NTNU cam0 aspect; exact match deferred to Step 3
STEREO_BASELINE_M = 0.30       # full baseline; +/- half applied each side (realistic ROV rig)
CAM_FORWARD_OFFSET_M = 0.20    # cameras mounted forward of the agent origin

# Per-sensor rates (Hz). Each must divide TICKS_PER_SEC.
HZ = {"cam": 20, "imu": 200, "depth": 100, "dvl": 10, "range": 20, "vel": 50, "pose": 20}

# Realistic noise profile -- HoloOcean's own documented sigmas (sensors.py + docs).
NOISE = {
    "imu":   {"AccelSigma": 0.00277, "AngVelSigma": 0.00123,
              "AccelBiasSigma": 0.00141, "AngVelBiasSigma": 0.00388, "ReturnBias": True},
    "dvl":   {"Elevation": 22.5, "VelSigma": 0.02626, "RangeSigma": 0.1,
              "ReturnRange": True, "MaxRange": 50},
    "depth": {"Sigma": 0.255},
    "range": {"LaserMaxDistance": 50, "LaserCount": 1, "LaserAngle": -90},  # downward altimeter
}

# Scalar sensors flattened into sensors.csv (cameras + pose handled separately).
SCALAR_SENSORS = ["IMUSensor", "DepthSensor", "DVLSensor",
                  "RangeFinderSensor", "VelocitySensor"]

# --------------------------------------------------------------------------
# Scenario construction
# --------------------------------------------------------------------------
def build_scenario(world, start_loc, start_rot, clean=False):
    """Build a BlueROV2 scenario with a manual stereo pair + privileged sensors.

    clean=True disables sensor noise (used to sanity-check the noise model).
    """
    def noise(key):
        return {} if clean else NOISE.get(key, {})

    half_b = STEREO_BASELINE_M / 2.0
    fwd = CAM_FORWARD_OFFSET_M
    sensors = [
        # Stereo pair: agent-frame location offset (NWU: +y = left). BlueROV2 has only
        # one CameraSocket, so we mount both cameras directly in the agent frame with a
        # manual baseline -- verified to produce genuine L-R parallax. No socket (socket
        # would re-anchor and can suppress the lateral offset).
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
        {"sensor_type": "PoseSensor", "socket": "COM", "Hz": HZ["pose"]},  # clean GT
    ]
    return {
        "name": "uwvo_gen",
        "package_name": PACKAGE,
        "world": world,
        "main_agent": "auv0",
        "ticks_per_sec": TICKS_PER_SEC,
        "agents": [{
            "agent_name": "auv0",
            "agent_type": "BlueROV2",
            "sensors": sensors,
            "control_scheme": 0,           # 8 thruster forces
            "location": list(start_loc),
            "rotation": list(start_rot),
        }],
    }


# --------------------------------------------------------------------------
# Trajectory command generators (control_scheme 0: 8 thrusters)
# Thruster layout: [0:4] vertical, [4:8] angled/horizontal.
# Depth-keeping = zero net vertical, horizontal thrust on -> the regime that
# breaks monocular scale on the real AUV (Martinelli). We also add varied 3D
# motion so the TEACHER's scale stays observable from stereo/DVL.
# --------------------------------------------------------------------------
# Thruster index convention (BlueROV2, control_scheme 0):
#   V = vertical thrusters [0:4]  (positive -> ascend)
#   H = angled/horizontal  [4:8]  (uniform -> surge forward; differential -> yaw)
def _cmd(vert=0.0, surge=0.0, yaw=0.0):
    """Compose an 8-thruster command from intuitive vertical/surge/yaw demands."""
    v = float(vert)
    return np.array([v, v, v, v,
                     surge + yaw, surge - yaw, surge - yaw, surge + yaw], dtype=float)

# --- Depth-keeping family (the regime that breaks monocular scale on the real AUV) ---
def traj_straight(t, n):            # constant forward, constant depth
    return _cmd(surge=10)

def traj_yaw_cruise(t, n):          # forward + steady gentle yaw (long arc)
    return _cmd(surge=11, yaw=3)

def traj_serpentine(t, n):          # forward + sinusoidal yaw (S-weaving survey)
    return _cmd(surge=10, yaw=6 * math.sin(2 * math.pi * t / (n / 4.0)))

def traj_circle(t, n):              # tight constant-curvature loop
    return _cmd(surge=9, yaw=7)

def traj_figure_eight(t, n):        # yaw sign flips each half -> figure-8
    phase = math.sin(2 * math.pi * t / (n / 2.0))
    return _cmd(surge=10, yaw=7 * phase)

def traj_lawnmower(t, n):           # boustrophedon: straight legs + alternating 90deg turns
    leg = n / 6.0
    seg = int(t / leg)
    turning = (t % leg) > (leg * 0.8)          # turn in last 20% of each leg
    yaw = (8 if seg % 2 == 0 else -8) if turning else 0
    return _cmd(surge=10, yaw=yaw)

def traj_accel_decel(t, n):         # speed ramps up then down (varying surge magnitude)
    s = 4 + 8 * math.sin(math.pi * t / n)
    return _cmd(surge=s, yaw=2)

# --- 3D-motion family (gives the TEACHER vertical excitation -> observable scale) ---
def traj_sinusoid_depth(t, n):      # forward while oscillating depth
    return _cmd(vert=6 * math.sin(2 * math.pi * t / (n / 3.0)), surge=10)

def traj_descend_turn(t, n):        # descend, then level forward turn
    if t < n // 3:
        return _cmd(vert=-8, surge=6)
    return _cmd(surge=12, yaw=4)

def traj_ascend_cruise(t, n):       # gentle climb while cruising forward
    return _cmd(vert=3, surge=10, yaw=2)

def traj_helix(t, n):               # circle + steady descent -> 3D helix
    return _cmd(vert=-4, surge=9, yaw=7)

def traj_random_walk(t, n):         # smoothly-varying pseudo-random surge/yaw/vert
    a = 2 * math.pi * t
    surge = 8 + 3 * math.sin(a / 53.0)
    yaw = 6 * math.sin(a / 31.0 + 1.3)
    vert = 4 * math.sin(a / 89.0 + 0.7)
    return _cmd(vert=vert, surge=surge, yaw=yaw)

TRAJECTORIES = {
    # depth-keeping (planar) shapes
    "straight":      traj_straight,
    "yaw_cruise":    traj_yaw_cruise,
    "serpentine":    traj_serpentine,
    "circle":        traj_circle,
    "figure_eight":  traj_figure_eight,
    "lawnmower":     traj_lawnmower,
    "accel_decel":   traj_accel_decel,
    # 3D shapes (vertical excitation present)
    "sinusoid_depth": traj_sinusoid_depth,
    "descend_turn":   traj_descend_turn,
    "ascend_cruise":  traj_ascend_cruise,
    "helix":          traj_helix,
    "random_walk":    traj_random_walk,
}

# Trajectory families, so a stage can balance planar vs 3D motion deliberately.
PLANAR_TRAJ = ["straight", "yaw_cruise", "serpentine", "circle",
               "figure_eight", "lawnmower", "accel_decel"]
THREED_TRAJ = ["sinusoid_depth", "descend_turn", "ascend_cruise", "helix", "random_walk"]


# --------------------------------------------------------------------------
# Domain randomization (deterministic from a per-sequence RNG)
# --------------------------------------------------------------------------
def sample_dr(rng):
    """Sample turbidity / water tint / lighting / current for one sequence."""
    return {
        "fog_density": round(float(rng.uniform(0.5, 4.0)), 3),   # turbidity
        "fog_depth":   round(float(rng.uniform(2.0, 8.0)), 3),
        "water_rgb":   [round(float(rng.uniform(0.1, 0.5)), 3),  # greenish-blue tints
                        round(float(rng.uniform(0.4, 0.8)), 3),
                        round(float(rng.uniform(0.6, 1.0)), 3)],
        "time_of_day": int(rng.integers(6, 19)),                 # daylight hours
        "current":     [round(float(rng.uniform(-0.3, 0.3)), 3) for _ in range(3)],
    }


def apply_dr(env, dr):
    env.water_fog(dr["fog_density"], dr["fog_depth"],
                  dr["water_rgb"][0], dr["water_rgb"][1], dr["water_rgb"][2])
    env.water_color(dr["water_rgb"][0], dr["water_rgb"][1], dr["water_rgb"][2])
    try:
        env.change_time_of_day(dr["time_of_day"])
    except Exception:
        pass  # not all worlds support time-of-day; non-fatal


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
    """Convert a 4x4 pose to a TUM line. Returns None for a degenerate/uninitialized
    pose (the engine emits an all-zero rotation on the first tick or two)."""
    T = np.asarray(T).reshape(4, 4)
    R = T[:3, :3]
    if abs(np.linalg.det(R)) < 1e-6:          # uninitialized / null frame -> skip
        return None
    tx, ty, tz = T[:3, 3]
    q = Rotation.from_matrix(R).as_quat()      # x y z w
    return f"{t:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"


# --------------------------------------------------------------------------
# One sequence
# --------------------------------------------------------------------------
def generate_sequence(seq_dir, world, traj_name, start_loc, start_rot,
                      n_ticks, seed, do_dr=True, clean_noise=False):
    os.makedirs(os.path.join(seq_dir, "cam_left"), exist_ok=True)
    os.makedirs(os.path.join(seq_dir, "cam_right"), exist_ok=True)
    rng = np.random.default_rng(seed)
    dr = sample_dr(rng) if do_dr else None

    scenario = build_scenario(world, start_loc, start_rot, clean=clean_noise)
    traj_fn = TRAJECTORIES[traj_name]

    counts = {k: 0 for k in ["LeftCamera", "RightCamera", "PoseSensor"] + SCALAR_SENSORS}
    sensors_csv = open(os.path.join(seq_dir, "sensors.csv"), "w", newline="")
    pose_tum = open(os.path.join(seq_dir, "pose.tum"), "w")
    writer = None

    env = holoocean.make(scenario_cfg=scenario, show_viewport=False,
                         ticks_per_sec=TICKS_PER_SEC, verbose=False)
    with env:
        if dr is not None:
            apply_dr(env, dr)
        for tick in range(1, n_ticks + 1):
            if dr is not None:
                env.set_ocean_currents("auv0", dr["current"])
            state = env.step(traj_fn(tick, n_ticks))
            t = tick / TICKS_PER_SEC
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
                    pose_tum.write(line)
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

    meta = {
        "world": world, "trajectory": traj_name, "agent": "BlueROV2",
        "start_location": list(start_loc), "start_rotation": list(start_rot),
        "n_ticks": n_ticks, "ticks_per_sec": TICKS_PER_SEC,
        "stereo_baseline_m": STEREO_BASELINE_M, "cam_resolution": [CAM_W, CAM_H],
        "sensor_rates_hz": HZ, "noise_profile": ("clean" if clean_noise else NOISE),
        "domain_randomization": dr, "rng_seed": int(seed),
        "frame_counts": counts,
    }
    with open(os.path.join(seq_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return counts, meta


# --------------------------------------------------------------------------
# Stage plans  (world, trajectory, start_loc, start_rot[, no-DR override])
# --------------------------------------------------------------------------
def _loc_for(world, k):
    """Spread start positions so sequences don't all begin in the same spot.
    SimpleUnderwater is an enclosed walled scene (our NTNU-pool analog): stay near
    the middle at moderate depth. Open worlds (PierHarbor/OpenWater): spread wide."""
    if world == "SimpleUnderwater":
        return [float(((k * 3) % 20) - 10), float(((k * 2) % 20) - 10), -5.0]
    return [float(((k * 7) % 60) - 30), float(((k * 5) % 60) - 30), -10.0]


def _interleave_trajectories(count):
    """Alternate planar and 3D families so BOTH are well represented and every
    distinct shape appears, cycling through all 12 trajectory types."""
    seq = []
    pi = ti = 0
    for k in range(count):
        if k % 2 == 0:
            seq.append(PLANAR_TRAJ[pi % len(PLANAR_TRAJ)]); pi += 1
        else:
            seq.append(THREED_TRAJ[ti % len(THREED_TRAJ)]); ti += 1
    return seq


def stage_plan(stage):
    """Reasonable lengths so evaluated trajectories cover real distance.
    At 200 ticks/s with cameras @20 Hz: cam frames per seq = n_ticks/10.
    BlueROV2 cruise ~0.7 m/s -> distance(m) ~= n_ticks/200 * 0.7.
      smoke  n_ticks=600   -> ~3 s? no: 600/200=3 s ... (smoke stays short, debug only)
      pilot  n_ticks=3000  -> 15 s, ~10 m, 300 cam frames/side  (good VO eval length)
      full   n_ticks=4000  -> 20 s, ~14 m, 400 cam frames/side
    """
    if stage == "smoke":
        # 4 short enclosed-pool sequences spanning planar + 3D shapes (debug only).
        smoke_trajs = ["straight", "circle", "sinusoid_depth", "helix"]
        return [dict(world="SimpleUnderwater", traj=tr, loc=_loc_for("SimpleUnderwater", i),
                     rot=[0, 0, (i * 45) % 360], n_ticks=600, do_dr=(i > 0))
                for i, tr in enumerate(smoke_trajs)]
    if stage == "pilot":
        envs = ["SimpleUnderwater", "PierHarbor"]
        trajs = _interleave_trajectories(32)       # 32 seqs, all 12 shapes recur
        return [dict(world=envs[k % len(envs)], traj=trajs[k],
                     loc=_loc_for(envs[k % len(envs)], k),
                     rot=[0, 0, (k * 37) % 360], n_ticks=3000, do_dr=True)
                for k in range(32)]                # ~32*300 = ~9.6k cam frames/side -> ~19k total
    if stage == "full":
        envs = ["SimpleUnderwater", "PierHarbor", "OpenWater"]
        trajs = _interleave_trajectories(120)
        return [dict(world=envs[k % len(envs)], traj=trajs[k],
                     loc=_loc_for(envs[k % len(envs)], k),
                     rot=[0, 0, (k * 37) % 360], n_ticks=4000, do_dr=True)
                for k in range(120)]
    raise ValueError(f"unknown stage {stage}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "pilot", "full"], default="smoke")
    ap.add_argument("--name", default=None, help="dataset folder name (default = stage)")
    ap.add_argument("--limit", type=int, default=None, help="cap number of sequences (debug)")
    ap.add_argument("--clean-noise", action="store_true", help="disable sensor noise")
    args = ap.parse_args()

    name = args.name or args.stage
    dataset_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(dataset_dir, exist_ok=True)
    plan = stage_plan(args.stage)
    if args.limit:
        plan = plan[:args.limit]

    print(f"[gen] stage={args.stage} dataset='{name}' sequences={len(plan)} "
          f"-> {dataset_dir}")
    manifest = {"stage": args.stage, "name": name, "n_sequences": len(plan),
                "ticks_per_sec": TICKS_PER_SEC, "sequences": []}

    for idx, spec in enumerate(plan):
        seq_name = f"seq_{idx:04d}"
        seq_dir = os.path.join(dataset_dir, seq_name)
        seed = 1000 + idx
        print(f"[gen] {seq_name}: world={spec['world']} traj={spec['traj']} "
              f"ticks={spec['n_ticks']} seed={seed}")
        try:
            counts, meta = generate_sequence(
                seq_dir, spec["world"], spec["traj"], spec["loc"], spec["rot"],
                spec["n_ticks"], seed, do_dr=spec.get("do_dr", True),
                clean_noise=args.clean_noise)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[gen] !! {seq_name} FAILED: {e}")
            manifest["sequences"].append({"name": seq_name, "status": "failed",
                                          "error": str(e), **spec})
            continue
        # held-out split: last env's sequences -> 'test_env'; every 5th -> 'val'.
        split = ("val" if idx % 5 == 4 else "train")
        manifest["sequences"].append({
            "name": seq_name, "status": "ok", "split": split,
            "world": spec["world"], "trajectory": spec["traj"],
            "frame_counts": counts})
        print(f"[gen]    -> L/R {counts['LeftCamera']}/{counts['RightCamera']} "
              f"pose {counts['PoseSensor']} [{split}]")

    with open(os.path.join(dataset_dir, "dataset_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    ok = sum(1 for s in manifest["sequences"] if s.get("status") == "ok")
    print(f"[gen] DONE: {ok}/{len(plan)} sequences ok. manifest -> "
          f"{os.path.join(dataset_dir, 'dataset_manifest.json')}")


if __name__ == "__main__":
    main()
