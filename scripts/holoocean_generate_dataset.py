r"""
HoloOcean multi-sensor dataset GENERATOR  (UW-VO-Bench Stage 9, Step 2)
=======================================================================
Config-driven generator for the privileged-sensor teacher->student arc.
Produces synchronized stereo + IMU + DVL + depth(pressure) + rangefinder
+ velocity + ground-truth pose, with REALISTIC motion and sensor noise.

REALISM (OSL REPLAY, approved 2026-06-06 -- supersedes the older
"match statistics, do not replay" policy below):
- The `osl_*` stages REPLAY the real Ocean Systems Lab (Heriot-Watt) BlueROV2
  tank runs (E:/sim-tools/osl_bluerov_traj; 39 runs at ~10 Hz odometry).
  The recorded path is followed as a TIME-PARAMETERIZED PID target
  (control_scheme 1), so the sim inherits the real time-varying speeds
  (medians 0.24-0.75 m/s, transients to ~2 m/s), real depth changes
  (z-span 1.7-4.4 m) and real heading behaviour (recorded yaw incl. crabbing).
  OSL is training-legal: NTNU MCLab + AQUALOC remain untouched held-out test
  sets, so there is no leakage. Paths are rigidly translated/rotated into the
  world (NEVER scaled -- scaling would corrupt the metric speeds).
- Legacy synthetic stages (smoke/real16/full): WAYPOINT shapes via a carrot /
  pure-pursuit pacer at constant ~0.5 m/s. SUPERSEDED by OSL replay for
  training data (constant speed/depth was deemed unrealistically clean).
- Vibration lives in the SENSORS (PID dynamics + time-varying currents ->
  realistic IMU/image jitter), NOT in the ground-truth pose track (real GT is
  smooth/filtered; faking pose wobble would corrupt the clean labels).

Vehicle: BlueROV2. Stereo = two RGBCameras at a manual agent-frame baseline
(BlueROV2 has only one CameraSocket).

Run (dedicated venv; HOLODECKPATH points to the worlds on E:):
  set HOLODECKPATH=E:\sim-tools\holoocean-data
  E:\sim-tools\holoocean-venv\Scripts\python.exe scripts\holoocean_generate_dataset.py --stage osl12

Stages:
  osl_smoke : 2 replayed OSL runs (shortest + largest z-span)  (validate replay)
  osl12     : 12-run OSL-replay pilot, 9 train / 3 val
              (val = 1 unseen run from a train day + 2 runs from the fully
               held-out recording day 19-02-2024)
  osl_full  : all usable OSL runs (post-GO scale-up only)
  smoke / real16 / full : LEGACY synthetic-waypoint stages (superseded)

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

# Motion realism (legacy synthetic stages; OSL replay stages ignore DES_SPEED)
DES_SPEED = 0.5          # m/s cruise (OSL median 0.52)
LOOKAHEAD = 0.8          # m carrot look-ahead for pure-pursuit
WP_SPACING = 2.5         # m nominal spacing between generated waypoints

# OSL trajectory replay (real recorded BlueROV2 runs, ~10 Hz odometry)
OSL_DIR = r"E:/sim-tools/osl_bluerov_traj/dataset"
REPLAY_LOOKAHEAD_T = 0.5   # s time-domain look-ahead for the PID pose target
# Post-sequence health thresholds (initial values; recalibrate after osl_smoke)
STEREO_HEALTH_MIN = 1.0    # mean L-R abs-diff; healthy SimpleUnderwater is 1.3-4.9
TRACK_RMSE_XY_MAX = 2.0    # m realized-vs-recorded XY RMSE (PID lag is ~0.3 m)
TRACK_RMSE_Z_MAX = 0.8     # m realized-vs-recorded Z RMSE (floor strike tripwire)
# Placement probe: SimpleUnderwater is open rocky TERRAIN (not an enclosed
# pool); local texture varies across the map, so candidate placements are
# stereo-probed by teleporting along the path BEFORE paying for the full run.
PROBE_FRACS = [0.1, 0.4, 0.6, 0.9]   # path fractions sampled per candidate
PROBE_MIN = 1.0                       # mean L-R abs-diff to accept a placement
MAX_PLACEMENTS = 4                    # candidate placements tried per DR draw
MAX_DR_TRIES = 3                      # DR redraws if all placements probe dead
# (verified in smoke: a dawn time_of_day + short fog_depth draw kills stereo at
#  the SAME location where another draw scores 2.2 -- DR, like placement, must
#  be rejection-sampled against the probe so it never destroys the privileged
#  signal. Same principle as the fog-density cap.)
# Survey ALTITUDE control (added 2026-06-12 after the first osl12 was found
# cruising 20-31 m above the terrain): a 0.30 m stereo baseline at 30-50 m
# range yields ~2 px disparity -- texture is VISIBLE (probe passes) but metric
# parallax is starved, and no survey ROV flies 28 m off the bottom (real OSL
# tank altitude was 1-3 m). The probe now reads the downward RangeFinder at
# each probe pose and auto-lowers the path so the ROV holds survey altitude.
TARGET_ALT_M = 2.5                    # desired median altitude above terrain
ALT_MIN_M = 1.2                       # hard floor-clearance for the lowest point
ALT_BAND = (1.5, 4.5)                 # accepted band for the median altitude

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
# OSL trajectory replay: load a real recorded run, rigidly fit it into the
# world (translate + rotate ONLY -- never scale), follow it as a
# time-parameterized PID pose target with the RECORDED yaw (keeps crabbing).
# --------------------------------------------------------------------------
def load_osl_run(csv_path):
    """Parse one OSL odometry CSV -> time-parameterized trajectory.
    The CSVs carry no time column; dt is inferred as median(|dpos| / |v_body|)
    over moving samples (verified ~0.099 s == ~10 Hz across all 39 runs)."""
    cols = {k: [] for k in ("x", "y", "z", "qx", "qy", "qz", "qw", "Bu", "Bv", "Bw")}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    pos = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
    quat = np.stack([cols["qx"], cols["qy"], cols["qz"], cols["qw"]], axis=1)
    spd = np.linalg.norm(np.stack([cols["Bu"], cols["Bv"], cols["Bw"]], axis=1), axis=1)
    dpos = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    moving = spd[:-1] > 0.05
    if moving.sum() < 50:
        raise ValueError(f"{csv_path}: too few moving samples to infer dt")
    dt = float(np.median(dpos[moving] / spd[:-1][moving]))
    yaw = np.unwrap(Rotation.from_quat(quat).as_euler("ZYX")[:, 0])  # rad, continuous
    t = np.arange(len(pos)) * dt
    return {"pos": pos, "yaw": yaw, "speed": spd, "t": t,
            "dt": dt, "duration": float(t[-1])}

def fit_replay_to_world(run, box, rng):
    """Rigid fit (translate + random yaw rotation; NEVER scale) into the world box.

    XY placement is NEAR A RANDOM CORNER, not the pool center: the OSL paths are
    only ~10 m across while SimpleUnderwater is 44 m wide -- centered placement
    puts every wall beyond fog visibility and kills stereo parallax (verified in
    osl_smoke seq_0001: stereo 0.67 centered vs 3.2 near structure). Wall
    proximity also mirrors the real OSL tank, where walls were always close.
    Returns transformed copies + the transform record for meta.json."""
    pos, yaw = run["pos"].copy(), run["yaw"].copy()
    theta = float(rng.uniform(0, 2 * math.pi))
    c, s = math.cos(theta), math.sin(theta)
    xy = pos[:, :2] - pos[:, :2].mean(axis=0)
    pos[:, :2] = xy @ np.array([[c, -s], [s, c]]).T
    # corner placement: path bbox edge sits `margin` from each of two walls
    corner = [int(rng.integers(0, 2)) * 2 - 1, int(rng.integers(0, 2)) * 2 - 1]
    margins = [float(rng.uniform(2.5, 5.0)), float(rng.uniform(2.5, 5.0))]
    offsets = []
    for ax in range(2):
        ext_lo = float(pos[:, ax].min())
        ext_hi = float(pos[:, ax].max())
        if corner[ax] > 0:                      # hug the +wall
            off = (box["half"] - margins[ax]) - ext_hi
        else:                                   # hug the -wall
            off = (-box["half"] + margins[ax]) - ext_lo
        # don't push the far edge out of bounds on huge paths; recenter if so
        if max(abs(ext_lo + off), abs(ext_hi + off)) > box["half"] * 0.9:
            off = -0.5 * (ext_lo + ext_hi)
        pos[:, ax] += off
        offsets.append(round(off, 2))
    z_med = float(np.median(pos[:, 2]))
    pos[:, 2] += box["zc"] - z_med
    yaw = yaw + theta
    xy_max = float(np.abs(pos[:, :2]).max())
    if xy_max > box["half"] * 0.9:
        raise ValueError(f"replay path exceeds world XY bounds ({xy_max:.1f} m)")
    transform = {"yaw_rotation_rad": round(theta, 4),
                 "corner": corner, "wall_margins_m": [round(m, 2) for m in margins],
                 "xy_offsets_m": offsets, "z_offset_to": box["zc"],
                 "z_min": round(float(pos[:, 2].min()), 2),
                 "z_max": round(float(pos[:, 2].max()), 2)}
    return pos, yaw, transform

def replay_target(t_query, t, pos, yaw):
    """Interpolate the recorded trajectory at sim-time t_query (clamped)."""
    tq = min(max(t_query, 0.0), float(t[-1]))
    p = np.array([np.interp(tq, t, pos[:, k]) for k in range(3)])
    yw = math.degrees(np.interp(tq, t, yaw))
    yw = (yw + 180.0) % 360.0 - 180.0          # wrap for the PID yaw command
    return p, yw

def make_env_with_retry(scenario, tries=3, delay_s=10.0):
    """holoocean.make occasionally hits a Windows semaphore race when a new
    env is created right after closing the previous one (OpenSemaphore error
    2). Retry with a settle delay."""
    import time
    last = None
    for k in range(tries):
        try:
            return holoocean.make(scenario_cfg=scenario, show_viewport=False,
                                  ticks_per_sec=TICKS_PER_SEC, verbose=False)
        except Exception as e:
            last = e
            print(f"[gen]    env create failed (try {k + 1}/{tries}): {e}; "
                  f"retrying in {delay_s}s")
            time.sleep(delay_s)
    raise last


def probe_stereo_along(env, t_rec, pos, yaw, fracs=PROBE_FRACS):
    """Teleport along the candidate path; per pose grab one stereo pair and the
    downward RangeFinder reading. Returns (stereo_score, alt_median, alt_min):
    texture-parallax score + altitude-above-terrain stats for this placement."""
    scores, alts = [], []
    for fr in fracs:
        tq = fr * float(t_rec[-1])
        p, yw = replay_target(tq, t_rec, pos, yaw)
        env.agents["auv0"].teleport(np.asarray(p, dtype=float),
                                    np.array([0.0, 0.0, yw]))
        hold = np.array([p[0], p[1], p[2], 0.0, 0.0, yw], dtype=float)
        diff, alt = 0.0, None
        for _ in range(14):                     # cam + rangefinder fire @ 20 Hz
            state = env.step(hold)
            if alt is None and "RangeFinderSensor" in state:
                alt = float(np.asarray(state["RangeFinderSensor"]).flatten()[0])
            if "LeftCamera" in state and "RightCamera" in state:
                l = np.asarray(state["LeftCamera"])[:, :, :3].astype(float)
                r = np.asarray(state["RightCamera"])[:, :, :3].astype(float)
                diff = float(np.abs(l - r).mean())
                if alt is not None:
                    break
        scores.append(diff)
        if alt is not None and alt > 0:
            alts.append(alt)
    alt_med = float(np.median(alts)) if alts else float("nan")
    alt_min = float(np.min(alts)) if alts else float("nan")
    return float(np.mean(scores)), alt_med, alt_min


def stereo_health(seq_dir, n_samples=5):
    """Mean L-R abs-diff over sampled pairs. ~0 = dead parallax (textureless),
    healthy SimpleUnderwater reference band is 1.3-4.9."""
    left_dir = os.path.join(seq_dir, "cam_left")
    names = sorted(os.listdir(left_dir))
    if not names:
        return 0.0
    picks = [names[int(i)] for i in np.linspace(0, len(names) - 1, min(n_samples, len(names)))]
    diffs = []
    for nm in picks:
        rp = os.path.join(seq_dir, "cam_right", nm)
        lp = os.path.join(left_dir, nm)
        if not os.path.exists(rp):
            continue
        l = np.asarray(Image.open(lp))[:, :, :3].astype(float)
        r = np.asarray(Image.open(rp))[:, :, :3].astype(float)
        diffs.append(float(np.abs(l - r).mean()))
    return round(float(np.mean(diffs)), 3) if diffs else 0.0


# --------------------------------------------------------------------------
# Domain randomization
# --------------------------------------------------------------------------
def sample_dr(rng):
    return {
        # Cap fog density: density>~2 washes BOTH stereo views into uniform haze
        # and destroys L-R parallax (the teacher's only real-rig-aligned privileged
        # signal). 0.4-1.8 still varies turbidity meaningfully while preserving stereo.
        # fog_depth >= 4.5 and daylight hours: smoke-verified that fog_depth ~4 +
        # dawn light leaves NO visible texture anywhere on the map (probe 0.2-0.7).
        "fog_density": round(float(rng.uniform(0.4, 1.8)), 3),
        "fog_depth":   round(float(rng.uniform(4.5, 8.0)), 3),
        "water_rgb":   [round(float(rng.uniform(0.1, 0.5)), 3),
                        round(float(rng.uniform(0.4, 0.8)), 3),
                        round(float(rng.uniform(0.6, 1.0)), 3)],
        "time_of_day": int(rng.integers(8, 18)),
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
# One sequence -- OSL trajectory REPLAY (time-parameterized PID target)
# --------------------------------------------------------------------------
def generate_replay_sequence(seq_dir, world, csv_name, seed,
                             do_dr=True, clean_noise=False):
    os.makedirs(os.path.join(seq_dir, "cam_left"), exist_ok=True)
    os.makedirs(os.path.join(seq_dir, "cam_right"), exist_ok=True)
    rng = np.random.default_rng(seed)
    dr = sample_dr(rng) if do_dr else None
    box = WORLD_BOX[world]

    csv_path = os.path.join(OSL_DIR, csv_name)
    run = load_osl_run(csv_path)
    t_rec, spd_rec, duration = run["t"], run["speed"], run["duration"]

    # --- placement + DR probe: rejection-sample until stereo is alive -------
    # Both the placement (local terrain texture) AND the DR draw (fog/light)
    # can kill stereo parallax; probe candidate (placement, DR) combos by
    # teleporting along the path before paying for the full run.
    candidates, chosen, probe_env = [], None, None
    try:
        for dr_try in range(MAX_DR_TRIES):
            if dr_try > 0 and do_dr:
                dr = sample_dr(rng)             # redraw fog/light/currents
            dr_applied = False
            for k in range(MAX_PLACEMENTS):
                pos_c, yaw_c, tf_c = fit_replay_to_world(run, box, rng)
                if probe_env is None:
                    sp, sy = replay_target(0.0, t_rec, pos_c, yaw_c)
                    probe_scn = build_scenario(world, list(sp), [0, 0, sy],
                                               clean=True)
                    probe_env = make_env_with_retry(probe_scn)
                    dr_applied = False
                if not dr_applied and dr is not None:
                    apply_dr_static(probe_env, dr)
                    dr_applied = True
                # pass 1: measure altitude above terrain at the initial z
                score, alt_med, alt_min = probe_stereo_along(
                    probe_env, t_rec, pos_c, yaw_c)
                dz = 0.0
                if np.isfinite(alt_med):
                    # lower the path to survey altitude, but keep the lowest
                    # point clear of the terrain
                    dz = min(alt_med - TARGET_ALT_M, alt_min - ALT_MIN_M)
                    if abs(dz) > 0.5:
                        pos_c = pos_c.copy()
                        pos_c[:, 2] -= dz
                        # pass 2: re-probe at survey altitude (stereo improves
                        # near terrain; altitude must land in band)
                        score, alt_med, alt_min = probe_stereo_along(
                            probe_env, t_rec, pos_c, yaw_c)
                tf_c = dict(tf_c)
                tf_c["z_alt_correction_m"] = round(dz, 2)
                tf_c["alt_median_m"] = round(alt_med, 2) if np.isfinite(alt_med) else None
                tf_c["alt_min_m"] = round(alt_min, 2) if np.isfinite(alt_min) else None
                tf_c["z_min"] = round(float(pos_c[:, 2].min()), 2)
                tf_c["z_max"] = round(float(pos_c[:, 2].max()), 2)
                alt_ok = (np.isfinite(alt_med)
                          and ALT_BAND[0] <= alt_med <= ALT_BAND[1]
                          and alt_min >= ALT_MIN_M)
                print(f"[gen]    probe dr{dr_try}/p{k}: corner={tf_c['corner']} "
                      f"offsets={tf_c['xy_offsets_m']} dz={dz:+.1f} "
                      f"alt={alt_med:.1f}/{alt_min:.1f} "
                      f"fog={dr['fog_depth'] if dr else '-'} "
                      f"tod={dr['time_of_day'] if dr else '-'} -> {score:.2f}"
                      f"{' ALT_BAD' if not alt_ok else ''}")
                candidates.append((score if alt_ok else -1.0,
                                   pos_c, yaw_c, tf_c, dr))
                if score >= PROBE_MIN and alt_ok:
                    chosen = candidates[-1]
                    break
            if chosen is not None:
                break
        if chosen is None:
            chosen = max(candidates, key=lambda c: c[0])
    finally:
        if probe_env is not None:
            probe_env.__exit__(None, None, None)
    probe_score, pos, yaw, transform, dr = chosen
    transform["placement_probe"] = round(probe_score, 3)
    transform["placements_tried"] = len(candidates)

    start_pos, start_yaw = replay_target(0.0, t_rec, pos, yaw)
    scenario = build_scenario(world, list(start_pos), [0, 0, start_yaw],
                              clean=clean_noise)

    counts = {k: 0 for k in ["LeftCamera", "RightCamera", "PoseSensor"] + SCALAR_SENSORS}
    sensors_csv = open(os.path.join(seq_dir, "sensors.csv"), "w", newline="")
    pose_tum = open(os.path.join(seq_dir, "pose.tum"), "w")
    writer = None

    max_ticks = int(duration * TICKS_PER_SEC)
    realized = []          # (t, x, y, z) from GT PoseSensor, for tracking metrics
    vel_samples = []       # (t, |v|) from VelocitySensor, for speed-profile RMSE
    env = make_env_with_retry(scenario)
    with env:
        if dr is not None:
            apply_dr_static(env, dr)
        for tick in range(1, max_ticks + 1):
            t = tick / TICKS_PER_SEC
            env.set_ocean_currents("auv0", current_at(dr, t))
            tgt, yw = replay_target(t + REPLAY_LOOKAHEAD_T, t_rec, pos, yaw)
            cmd = np.array([tgt[0], tgt[1], tgt[2], 0.0, 0.0, yw], dtype=float)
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
                    T = np.asarray(state["PoseSensor"]).reshape(4, 4)
                    realized.append((t, T[0, 3], T[1, 3], T[2, 3]))
            for s in SCALAR_SENSORS:
                if s in state:
                    flat = np.asarray(state[s]).flatten()
                    for i, v in enumerate(flat):
                        row[f"{s}_{i}"] = float(v)
                    counts[s] += 1
            if "VelocitySensor" in state:
                vel_samples.append(
                    (t, float(np.linalg.norm(np.asarray(state["VelocitySensor"])))))
            if writer is None:
                writer = csv.DictWriter(sensors_csv, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)

    sensors_csv.close(); pose_tum.close()

    # --- Fidelity metrics: realized vs recorded ---------------------------
    track = {}
    if realized:
        ra = np.asarray(realized)
        rec_at = np.stack([np.interp(ra[:, 0], t_rec, pos[:, k]) for k in range(3)], 1)
        err = ra[:, 1:4] - rec_at
        track["rmse_xy_m"] = round(float(np.sqrt((err[:, :2] ** 2).sum(1).mean())), 3)
        track["rmse_z_m"] = round(float(np.sqrt((err[:, 2] ** 2).mean())), 3)
        track["realized_z_min"] = round(float(ra[:, 3].min()), 2)
        track["realized_z_max"] = round(float(ra[:, 3].max()), 2)
    speed_rmse = None
    med_speed = 0.0
    if vel_samples:
        va = np.asarray(vel_samples)
        spd_at = np.interp(va[:, 0], t_rec, spd_rec)
        speed_rmse = round(float(np.sqrt(((va[:, 1] - spd_at) ** 2).mean())), 3)
        med_speed = float(np.median(va[:, 1]))
    s_health = stereo_health(seq_dir)

    meta = {
        "world": world, "agent": "BlueROV2", "motion": "osl_replay",
        "source_csv": csv_name, "inferred_dt": round(run["dt"], 4),
        "recording_day": csv_name.split("-run")[0].replace("odom-", ""),
        "duration_s": round(duration, 1),
        "recorded_median_speed_m_s": round(float(np.median(spd_rec)), 3),
        "realized_median_speed_m_s": round(med_speed, 3),
        "realized_vs_recorded_speed_rmse": speed_rmse,
        "track_fidelity": track,
        "stereo_health": s_health,
        "applied_transform": transform,
        "replay_lookahead_s": REPLAY_LOOKAHEAD_T,
        "ticks_run": counts["IMUSensor"], "ticks_per_sec": TICKS_PER_SEC,
        "stereo_baseline_m": STEREO_BASELINE_M, "cam_resolution": [CAM_W, CAM_H],
        "sensor_rates_hz": HZ, "noise_profile": ("clean" if clean_noise else NOISE),
        "domain_randomization": dr, "rng_seed": int(seed), "frame_counts": counts,
    }
    json.dump(meta, open(os.path.join(seq_dir, "meta.json"), "w"), indent=2)
    return counts, meta


def replay_status(meta):
    """Health verdict for a replayed sequence (thresholds tuned via osl_smoke)."""
    if meta["stereo_health"] < STEREO_HEALTH_MIN:
        return "stereo_dead"
    tr = meta.get("track_fidelity", {})
    if tr.get("rmse_xy_m", 99) > TRACK_RMSE_XY_MAX or \
       tr.get("rmse_z_m", 99) > TRACK_RMSE_Z_MAX:
        return "bad_track"
    alt = meta.get("applied_transform", {}).get("alt_median_m")
    if alt is None or not (ALT_BAND[0] <= alt <= ALT_BAND[1] + 1.5):
        return "bad_altitude"
    return "ok"


# --------------------------------------------------------------------------
# Stage plans
# --------------------------------------------------------------------------
def _mk(world, shape, planar, length):
    return dict(world=world, shape=shape, planar=planar, length=length)

def _osl(day, run, split):
    return dict(world="SimpleUnderwater", split=split,
                replay_csv=f"odom-{day}-run{run}.csv")

# osl12 selection (stats pass 2026-06-06, E:/sim-tools/osl_run_stats.json):
# spans 100-335 m paths, slow (0.24) to fast (0.75 m/s) medians, z-span
# 1.7-3.8 m. Val = 1 unseen run from a train day + the ENTIRE day 19-02-2024
# held out (tests unseen-run AND unseen-day generalization). run13 (12-01)
# excluded everywhere: median speed 0.07 m/s (mostly stationary).
OSL12_PLAN = [
    _osl("12-01-2024", 1,  "train"),   # 114 m, fast 0.58, z 3.1
    _osl("12-01-2024", 5,  "train"),   # 134 m, fastest 0.75, z 1.7
    _osl("12-01-2024", 10, "train"),   # 100 m, SLOW 0.24, z 3.1
    _osl("12-01-2024", 14, "train"),   # 231 m, 0.64, z 3.6
    _osl("14-02-2024", 3,  "train"),   # 287 m, 0.50, z 3.5
    _osl("14-02-2024", 4,  "train"),   # 335 m, 0.53, transients to 2.0 m/s
    _osl("14-02-2024", 6,  "train"),   # 231 m, 0.52, z 2.3
    _osl("16-02-2024", 3,  "train"),   # 199 m, slow 0.31, z 3.1
    _osl("16-02-2024", 7,  "train"),   # 304 m, 0.52, z 3.8
    _osl("12-01-2024", 12, "val"),     # unseen run, seen day
    _osl("19-02-2024", 2,  "val"),     # held-out day
    _osl("19-02-2024", 6,  "val"),     # held-out day
]

def stage_plan(stage):
    if stage == "osl_smoke":
        # shortest run (fast end-to-end check) + largest z-span (probes the
        # actual usable depth band of SimpleUnderwater empirically)
        return [_osl("16-02-2024", 1, "train"),    # 78 m, 152 s
                _osl("12-01-2024", 3, "train")]    # 131 m, z-span 4.2 m
    if stage == "osl12":
        return list(OSL12_PLAN)
    if stage == "osl_full":
        # all 39 runs except the near-stationary 12-01 run13; splits follow
        # the osl12 convention (day 19-02 entirely val). Post-GO only.
        plan = []
        for day, n_runs in [("12-01-2024", 16), ("14-02-2024", 9),
                            ("16-02-2024", 8), ("19-02-2024", 6)]:
            for r in range(1, n_runs + 1):
                if day == "12-01-2024" and r == 13:
                    continue
                split = "val" if (day == "19-02-2024" or (day, r) ==
                                  ("12-01-2024", 12)) else "train"
                plan.append(_osl(day, r, split))
        return plan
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
    ap.add_argument("--stage", choices=["osl_smoke", "osl12", "osl_full",
                                        "smoke", "real16", "full"],
                    default="osl_smoke")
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
        is_replay = "replay_csv" in spec
        if is_replay:
            print(f"[gen] {seq_name}: REPLAY {spec['replay_csv']} "
                  f"in {spec['world']} seed={seed}")
        else:
            kind = "planar" if spec["planar"] else "3D"
            print(f"[gen] {seq_name}: {spec['world']} {spec['shape']}({kind}) "
                  f"len~{spec['length']}m seed={seed}")
        try:
            if is_replay:
                counts, meta = generate_replay_sequence(
                    seq_dir, spec["world"], spec["replay_csv"], seed,
                    do_dr=True, clean_noise=args.clean_noise)
            else:
                counts, meta = generate_sequence(
                    seq_dir, spec["world"], spec["shape"], spec["planar"],
                    spec["length"], seed, do_dr=True, clean_noise=args.clean_noise)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[gen] !! {seq_name} FAILED: {e}")
            manifest["sequences"].append({"name": seq_name, "status": "failed",
                                          "error": str(e), **spec})
            continue
        if is_replay:
            status = replay_status(meta)
            split = spec["split"]
            manifest["sequences"].append({
                "name": seq_name, "status": status, "split": split,
                "world": spec["world"], "motion": "osl_replay",
                "source_csv": spec["replay_csv"],
                "recording_day": meta["recording_day"],
                "duration_s": meta["duration_s"],
                "recorded_median_speed_m_s": meta["recorded_median_speed_m_s"],
                "realized_median_speed_m_s": round(meta["realized_median_speed_m_s"], 3),
                "speed_rmse": meta["realized_vs_recorded_speed_rmse"],
                "track_fidelity": meta["track_fidelity"],
                "stereo_health": meta["stereo_health"],
                "frame_counts": counts})
            tr = meta["track_fidelity"]
            print(f"[gen]    -> L/R {counts['LeftCamera']}/{counts['RightCamera']} "
                  f"pose {counts['PoseSensor']} "
                  f"v~{meta['realized_median_speed_m_s']:.3f} "
                  f"(rec {meta['recorded_median_speed_m_s']}) "
                  f"xyRMSE={tr.get('rmse_xy_m')}m zRMSE={tr.get('rmse_z_m')}m "
                  f"stereo={meta['stereo_health']} [{split}] status={status}")
        else:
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
