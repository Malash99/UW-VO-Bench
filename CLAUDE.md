# CLAUDE.md — UW-VO-Bench: Underwater Visual Odometry Benchmark

## Project Overview

**Objective:** Systematically benchmark existing open-source Visual Odometry (VO) and Visual-Inertial Odometry (VIO) systems on underwater data. Build toward a journal paper with 4 layers of contribution: raw benchmark → image enhancement → IMU fusion → agentic adaptive selection.

**Target Venue:** IEEE RA-L or Ocean Engineering (journal paper)

**Hardware:** RTX 5060 Ti (16GB VRAM), Intel i5-14400F, Windows 11

**GitHub:** https://github.com/Malash99/UW-VO-Bench

**Related Project:** DINO-VO reimplementation in `../Operation-710/` (kept in parallel)

---

## ⚠️ STAGE STATUS — DO NOT REDO

| Stage | Status | Where to look |
|---|---|---|
| Stage 1 — Raw VO benchmark | **DONE** | exp_001–026; results in `paper_assets/reports/` |
| Stage 2 — Image enhancement | **DONE** | exp_006–016, 021–026, 041–046 |
| Stage 3 — Sensor fusion (Z-constraint, EKF retry, scale) | **DONE** | exp_004a–e, 030–034 |
| Stage VIO — ORB-SLAM3, VINS-Fusion (mono-inertial) | **DONE for raw + ORB-SLAM3 enhancement matrix; VINS enhancement matrix still pending** | exp_040–046, 050 |
| **Stage 5 — Post-hoc VO+IMU fusion** | **DONE 2026-05-08 — full IEEE paper section + 7 experiments + 5 figures.** Do NOT re-attempt RI-EKF / direct IMU scale on this dataset; both are structurally infeasible (Martinelli unobservability). Depth-anchored fusion (exp_120) is the only working method and is published. | `paper_assets/stage5_imu_fusion.md`; exp_100, 120–125 |
| **Stage 6 — Foundation-model depth anchor (Depth Anything V2 / Marigold)** | **PLANNED.** Use a metric monocular depth foundation model as a scale anchor for frozen VO. Avoids the Martinelli unobservability that killed Stage 5 because scale comes from learned per-frame depth, not from a kinematic argument. ID block: **exp_140–149** (raw + per-VO sweep, both seqs). Brainstormed angles in `paper_assets/stage6_depth_anything_brainstorm.md` (to be written). | not started |
| **Stage 7 — Stereo cam1 + stereo-inertial** | **PLAN APPROVED 2026-05-14.** Extract cam1 (~30 min, add `--camera` arg to `scripts/extract_ntnu_mclab.py`). Run 3 stereo systems (ORB-SLAM3 stereo-inertial, VINS-Fusion stereo-inertial, DROID stereo) on mclab_1+2 (raw + 2 classical enhancements). Headline metric: **SE(3) ATE + scale ratio**. ID block: **exp_150–154**. ~3 weeks. Full phased plan in `C:\Users\PC\.claude\plans\so-now-i-want-proud-shell.md`. | not started |
| **Stage 8 — Model-aided INS (PWM + battery + IMU + barometer)** | **PLAN APPROVED 2026-05-14. GATED on Stage 7.** Use `/mavros/rc/out` (thruster PWM, 20 Hz, 7906 msgs) + `/mavros/battery` (50 Hz) + IMU + barometer to compute metric velocity via Newton's second law; apply as scale anchor on mono VO outputs. Cross-seq parameter fit (m1↔m2). ID block: **exp_160–164**. ~2–3 weeks. **Risk:** depth-keeping motion gives same low-excitation regime that killed Stage 5; mitigated by explicit velocity-prediction RMSE gate (must be < 0.05 m/s on held-out seq, else report as negative result with diagnosis). Full plan in the plan file. | not started |
| **Stage 4 — Agentic adaptive selection** | **ORACLE-BOUND ANALYSIS DONE 2026-05-14. CEILING IS ONLY +13 % CROSS-SEQUENCE.** Adaptive-selection paper as standalone is NOT viable at flagship venues. Promoted to a section of the benchmark paper. See `paper_assets/reports/oracle_analysis.md` for full IEEE-format writeup. Do NOT spend further weeks building a learned selector — the ceiling does not justify it. Build selector ONLY if explicitly directed and only after AQUALOC validation tightens the bound. |
| **PAPER v1 — JIRS journal manuscript (first publication)** | **ACTIVE since 2026-08-27, branch `paper-jirs-v1`.** Venue: Journal of Intelligent & Robotic Systems (Springer; APC covered via Egypt STDF/EKB for an Ain Shams corresponding author). **A scientific audit (`paper_assets/reports/audit_2026-08-27.md`) found the old drafts unusable**: MCLab "GT" is ReAqROVIO VIO output → always call it **pseudo-GT**; exp_005 "ceiling" = file vs itself; **legacy TartanVO cells (exp_002–007d, 004*, 030, 034, 120/121, 146) had the GT per-frame speed injected via TartanVO's `motion` key → excluded; scale-free re-run = exp_190–197 (true scale ≈ 0.05)**; DROID/DPVO stored Sim(3) only; no gates; `generate_paper_assets.py` writes the mean into per-seq rows (do not use for the paper). **Paper numbers come ONLY from `results/canonical/benchmark_rescored.csv` (`scripts/rescore_benchmark.py`) → `scripts/make_paper_tables.py` → macros; `scripts/verify_manuscript_numbers.py` must exit 0.** Manuscript: `paper_assets/jirs/uwvo_jirs.tex` (+ DOI-verified `uwvo_jirs.bib`). Every cell is a single run — state architecture claims as hypotheses. Next after v1: 5× repeats of ORB/VINS cells, AQUALOC. | exp_190–197 |
| **Stage 9 — Sim→Real privileged-sensor teacher→student distillation** | **ACTIVE (started 2026-05-30).** New thesis arc per instructor Dr. M. Ibrahim. Train a TEACHER in simulation (HoloOcean) with privileged sensors (stereo + IMU + pressure (+DVL sim-only)) → distil into a MONOCULAR STUDENT that recovers metric scale at inference with one camera. Motivation = this project's own Martinelli scale-failure result. **Step 1 (simulator selection) DONE — HoloOcean selected & verified.** Step 2 dataset DONE 2026-06-12: **`osl12` = 12 seqs (~112k stereo pairs) REPLAYING real OSL BlueROV2 trajectories** (real time-varying speeds 0.22–0.75 m/s + real depth changes; 9 train / 3 val with day 19-02-2024 fully held out). Older `pilot`/`real16` (constant-velocity) DELETED. PoC design locked: 4-student sensor-ablation ladder (mono / mono+IMU / mono+pressure / stereo-ref) + scale-free control + staged oracle→sensor-net teacher; report scale-ratio + SE(3) ATE only. NEXT = Phase A-minimal PoC (mono student + control, GO/NO-GO). ID block: **exp_170–189**. Full plan: `C:\Users\PC\.claude\plans\so-look-the-needed-lexical-sky.md`. Detailed Step-2 log in the Stage 9 section below. | exp_170–189 (reserved) |

If a future session is asked to "fuse VO and IMU" or "recover monocular scale with IMU" on this dataset: the answer is *already documented* in `paper_assets/stage5_imu_fusion.md`. Read that report first; do not re-run RI-EKF or direct-scale variants — they are mathematically unobservable, not bugs.

---

## CRITICAL RULES

### Rule 1: NO MODIFICATIONS TO VO SYSTEMS (in benchmark phase)
- Run each model EXACTLY as published — no tuning, no tricks
- The point is to measure out-of-the-box performance
- Modifications come in later stages (enhancement, IMU, agent)

### Rule 2: ONE MODEL AT A TIME
- Fully set up, run, and evaluate one model before moving to the next
- Complete results must be saved before proceeding
- If a model fails to run, document WHY and move on

### Rule 3: CONSISTENT EVALUATION
- Every model is evaluated with the SAME metrics on the SAME sequences
- Use Sim(3) Umeyama alignment before computing ATE
- Save raw predicted poses AND aligned poses

### Rule 4: NO FAKE DATA
- All results must come from actual model inference
- Never fabricate, interpolate, or approximate results
- If a model fails on a sequence, report it as a failure

### Rule 5: DOCUMENT EVERYTHING
- Every run: command used, runtime, GPU memory, any errors
- Save logs, metrics, and plots for every experiment

### Rule 6: EXPERIMENT ID ALLOCATION (multi-agent safety)
Multiple Claude agents may run in parallel. Each model owns a 10-ID block; check the README "Experiment ID Allocation" table before claiming new IDs and update it in the same commit. **Never overwrite an existing ID** — `generate_paper_assets.py` keys by ID and collisions silently corrupt paper tables.

Currently reserved (see README for full table): 010–019 DROID-SLAM, 020–029 DPVO, 030–039 Stage 3 scale recovery, **040–049 ORB-SLAM3, 050–059 VINS-Fusion, 060–069 DM-VIO, 070–079 SVIn2, 080–089 DPV-SLAM++** (Stage VIO).

---

## Model Testing Order

| Priority | Model | Type | GitHub | IMU? | Setup | Status |
|----------|-------|------|--------|------|-------|--------|
| 1 | TartanVO | Learning VO | castacks/tartanvo | No | Easy (Python) | **DONE (exp_001–007d)** |
| 2 | DPVO | Learning VO | princeton-vl/DPVO | No | Medium (CUDA ext) | **DONE (exp_020–026)** |
| 3 | DROID-SLAM | Learning SLAM | princeton-vl/DROID-SLAM | No | Medium (CUDA ext) | **DONE (exp_010–016)** |
| 4 | LEAP-VO | Learning VO | chiaki530/leapvo | No | Medium (CUDA ext) | **UNBLOCKED — sm_120 + nvcc 12.8 verified 2026-05-07** |
| 5 | DPV-SLAM | Learning SLAM (loop closure) | princeton-vl/DPVO | No | Same as DPVO (`--opts LOOP_CLOSURE True`) | **UNBLOCKED — but NOT a VIO; lives inside DPVO repo, not a separate "DPV-SLAM++"** |
| 6 | MASt3R-SLAM | Foundation SLAM | rmurai0610/MASt3R-SLAM | No | Medium (CUDA ext) | **BLOCKED — Py3.11 required, host runs 3.13** |
| 7 | ORB-SLAM3 | Classical SLAM | UZ-SLAMLab/ORB_SLAM3 | Yes | Docker (CPU-only) | **NEXT — via Docker** |
| 8 | OpenVINS | Classical VIO | rpng/open_vins | Yes | Hard (ROS) | Pending |
| 9 | ReAqROVIO | UW-specific VIO | ntnu-arl/reaqrovio | Yes | Hard (ROS) | **DONE (exp_005, used as GT source — ceiling reference)** |
| 10 | SVIn2 | UW-specific VIO | uf-assl/SVIn2 | Yes | Hard (ROS) | Pending |

---

## Datasets

### TartanAir Ocean (synthetic underwater-like, available)
- **Path:** `D:/Operation Younas/4 dinoVo/Operation-710/data/tartanair/ocean/Easy/`
- **Trajectories:** P000-P013 (12 trajectories, ~300-1300 frames each)
- **Images:** 640x480 RGB PNG in `image_left/`
- **GT Poses:** `pose_left.txt` — 7 columns: x y z qx qy qz qw (NED frame)
- **Depth:** `depth_left/` (reference only, not used for monocular VO)
- **Intrinsics:** fx=fy=320, cx=320, cy=240 (pinhole, no distortion)

### Dataset Storage Convention (canonical)

**All extracted underwater datasets — and any future extracted dataset — live under `E:\NTNTU DATASET\`.** Raw `.bag` sources also live there (under `subset-mclab/`). Scripts read this root from `configs/paths.yaml::ntnu_data_root` via `src.utils.paths.ntnu_data_root()` — **never hardcode the path**. Moving the data to a different drive is a one-line yaml edit; no scripts need changing.

```
E:\NTNTU DATASET\
├── dumbbell\           # extracted Dumbbell images + GT + sensors
├── mclab_1\            # extracted MCLab seq 1 images + GT + sensors + enhanced variants
├── mclab_2\            # extracted MCLab seq 2 (same)
├── subset-mclab\       # raw .bag files + ReAqROVIO baseline .tum (input to extraction)
└── calibrations\       # Kalibr air + water intrinsics/extrinsics
```

### NTNU Underwater — Dumbbell (real underwater, extracted)
- **Raw source:** `D:/Operation Younas/0 Yonis Ops/younisOps/Dataset/Raw_Dataset/Dumbbell path/`
- **Extracted to:** `E:\NTNTU DATASET\dumbbell\` (6058 PNG frames, timestamps, GT)
- **Images:** 720x540 mono8 (grayscale), very dark, low texture
- **GT:** `qualisys_ariel_odom_traj_8_id6.tum` — TUM format, 10595 poses at 50Hz
- **Matched:** 4515 of 6058 images matched to GT within 50ms
- **Note:** This is from an older version of the NTNU dataset. Images are very dark — challenging even for humans.
- **Lighting issue:** Low external light + low onboard LED → poor feature extraction

### NTNU Underwater — MCLab Pool (real underwater, EXTRACTED)
- **Download location:** `E:\NTNTU DATASET\subset-mclab\` (raw .bags + baseline .tum)
- **Extracted to:** `E:\NTNTU DATASET\mclab_1\` and `E:\NTNTU DATASET\mclab_2\`

#### Per-camera extraction state (verified 2026-05-07)

| Camera | Calibration | Topic | Extracted? | Where |
|---|---|---|---|---|
| **cam0** (front, stereo-left) | air + water | `/alphasense_driver_ros/cam0` | **YES** (mono8 PNG) | `E:\NTNTU DATASET\<seq>\images\*.png` (used for ALL benchmarking) |
| **cam1** (front, stereo-right) | air + water | `/alphasense_driver_ros/cam1` | NO | still inside `.bag` on `E:\NTNTU DATASET\subset-mclab\<seq>\<seq>.bag`. Needed only for stereo-inertial fallback if mono-inertial fails. ~30 min extract via `scripts/extract_ntnu_mclab.py` (modify `CAMERA_TOPIC`). |
| **cam2** (top) | air only | — | NO | same .bag |
| **cam3** (right) | air only | — | NO | same .bag |
| **cam4** (left) | air only | — | NO | same .bag |

Pre-computed enhancement variants of cam0 also live alongside `images/`:
- `images_funiegan/`, `images_semiuir/`, `images_ushape/` — pre-applied learning enhancement (Stage 2)
- Classical enhancements (CLAHE, HE+denoise, CLAHE+sharpen) are applied at run-time in each VO/VIO wrapper, NOT pre-materialized (saves disk).

**Sensor data alongside cam0 (already extracted):** `imu_alphasense.csv` (200 Hz), `imu_pixhawk.csv` (50 Hz), `barometer.csv`, `rangefinder.csv`, `groundtruth.tum`.
- **Source:** HuggingFace `ntnu-arl/underwater-datasets` (subset-mclab)
- **Status:** Downloaded (29 GB) + extracted to PNG
- **Trajectories:**
  - mclab_1: 7886 frames, 7773 matched to GT, 134.3m trajectory, 390s
  - mclab_2: 7642 frames, 6063 matched to GT, 124.9m trajectory, 305s
- **Environment:** Indoor pool (Marine Cybernetics Lab at NTNU) — **better lighting** than Dumbbell
- **Image brightness:** mean 115-123 (vs Dumbbell 45) — 2.5x brighter
- **Sensors:** 5 cameras (20Hz, 540x720 mono8) + Alphasense IMU (200Hz) + Pixhawk IMU (50Hz) + pressure sensor
- **GT:** `_baseline.tum` — ReAqROVIO reference trajectory
- **Calibration:** Kalibr output in `calibrations/` folder (air + water intrinsics)
- **Extraction script:** `scripts/extract_ntnu_mclab.py`

#### CALIBRATION — CRITICAL FOR ALL NTNU MCLAB EXPERIMENTS
Camera model: `pinhole` + `equidistant` (Kannala-Brandt fisheye). Underwater refraction through the housing port shifts the focal length significantly.

| | Air intrinsics | Underwater intrinsics |
|--|--|--|
| fx | 346.93 | **460.12** (+33%) |
| fy | 347.04 | **460.44** |
| cx | 358.37 | 357.88 |
| cy | 267.95 | 266.44 |
| k1–k4 | small (≤0.03) | **large** (up to 0.47) |

**exp_003 used WRONG intrinsics** (air approximate fx=344.4, no undistortion).
**exp_003b and all future MCLab runs** must use underwater Kalibr calibration:
- Source of truth: `configs/paths.yaml` → `ntnu_mclab_intrinsics_underwater`
- Use `--undistort` flag: `python scripts/run_tartanvo_mclab.py --all --undistort`
- Undistortion: `cv2.fisheye.undistortImage()` (equidistant model, precomputed maps)
- After undistortion, new K from `estimateNewCameraMatrixForUndistortRectify` is the pinhole matrix

### NTNU Underwater — Fjord (real underwater, not yet downloaded)
- **Source:** HuggingFace `ntnu-arl/underwater-datasets` (subset-fjord)
- **Size:** ~118 GB, 6 trajectories (122-305m each)
- **Environment:** Trondheim Fjord — natural underwater, variable lighting
- **Download later** if needed for paper

### EuRoC (air baseline control)
- **Path:** `D:/Operation Younas/4 dinoVo/Operation-710/data/euroc/`
- Used to verify models work correctly before testing underwater

---

## Evaluation Protocol

For EVERY model on EVERY sequence:

1. **Run inference** → predicted relative poses (or absolute, model-dependent)
2. **Accumulate** relative poses to absolute trajectory (if needed)
3. **Sim(3) alignment** with GT using Umeyama method
4. **Compute metrics:**
   - ATE RMSE (m) — primary metric
   - ATE Mean (m)
   - ATE Median (m)
   - RPE translation (m/frame)
   - RPE rotation (deg/frame)
   - Tracking rate (% frames with valid pose)
   - Runtime (fps)
   - Peak GPU memory (MB)
5. **Save:**
   - `results/<model>/ocean_P000_metrics.json` — all metrics
   - `results/<model>/ocean_P000_pred_poses.txt` — raw predictions
   - `results/<model>/ocean_P000_trajectory.png` — 3D + top-down plot

---

## Paper Stages (build incrementally)

### Stage 1: Raw Benchmark (IN PROGRESS)
- Run all models on TartanAir ocean + NTNU underwater, no modifications
- Result: comparison table, failure analysis
- **TartanVO done.** Next: DPVO, DROID-SLAM, etc.

### Stage 2: Underwater Image Enhancement
- Apply CLAHE, white balance, dehazing
- Re-run all models, measure improvement
- Result: enhancement effectiveness analysis

### Stage 3: IMU Fusion
- Add IMU to best learning-based VO (loose-coupled EKF)
- Compare against classical VIO baselines
- Result: learning VO + IMU vs classical VIO underwater

### Stage 4: Agentic Adaptive Selection
- Agent selects best model+preprocessing per frame
- Requires results from Stages 1-3 to build decision policy
- Result: adaptive system outperforms any single model

---

## Project Structure

```
UW-VO-Bench/
├── CLAUDE.md                 # This file
├── README.md
├── requirements.txt
├── configs/
│   └── paths.yaml            # Dataset paths and intrinsics
├── external/                 # Cloned VO repos (gitignored)
│   └── tartanvo/             # Python3 branch, patched for modern scipy/cupy
├── scripts/
│   ├── run_tartanvo.py            # TartanVO on TartanAir ocean
│   ├── run_tartanvo_ntnu.py       # TartanVO on NTNU Dumbbell
│   ├── run_tartanvo_mclab.py      # TartanVO on NTNU MCLab (--undistort for exp_003b)
│   ├── extract_ntnu.py            # Extract images from NTNU CSV → PNG
│   ├── extract_ntnu_mclab.py      # Extract images from MCLab ROS bags → PNG
│   ├── show_results.py            # View/query experiment results
│   ├── generate_paper_assets.py   # Idempotent: figures + tables + README update
│   └── evaluate.py                # Unified evaluation (standalone)
├── src/
│   ├── datasets/
│   │   ├── tartanair_bench.py     # TartanAir sequence loader
│   │   └── ntnu_bench.py          # NTNU loader (intrinsics param for UW/air modes)
│   ├── evaluation/
│   │   └── metrics.py             # ATE, RPE, Umeyama Sim(3) alignment
│   └── utils/
│       ├── trajectory.py          # Pose conversion, accumulation, plotting
│       └── undistort.py           # Fisheye (equidistant) undistortion utility
├── paper_assets/              # Git-tracked paper outputs
│   ├── figures/               # Trajectory PNGs (populated by generate_paper_assets.py)
│   └── tables/                # results_summary.csv + results_summary.tex
├── data/                      # Extracted datasets (gitignored)
│   └── ntnu/
│       ├── dumbbell/          # 6058 extracted frames + GT
│       ├── mclab_1/           # 7886 extracted frames + GT
│       └── mclab_2/           # 7642 extracted frames + GT
├── results/                   # Per-model results (gitignored except experiment_log.json)
│   ├── experiment_log.json    # Master experiment tracker (GIT-TRACKED)
│   ├── tartanvo/              # TartanAir ocean results (12 trajectories)
│   ├── tartanvo_ntnu/         # NTNU Dumbbell results
│   ├── tartanvo_mclab/        # NTNU MCLab results, air intrinsics (exp_003)
│   └── tartanvo_mclab_undistorted/  # NTNU MCLab results, UW intrinsics (exp_003b)
└── figures/                   # Paper figures (gitignored)
```

---

## Completed Work

### TartanVO Setup (2026-04-13)

**Cloned:** `python3` branch from `castacks/tartanvo`
**Weights:** `tartanvo_1914.pkl` (~93.5 MB) downloaded from CMU Box

**Compatibility fixes applied:**
1. `Datasets/transformation.py` + `evaluator/transformation.py`: `as_dcm()`→`as_matrix()`, `from_dcm()`→`from_matrix()` (scipy ≥1.4 removed old API)
2. `Network/PWC/correlation.py`: `cupy.cuda.compile_with_cache()`→`cupy.RawModule()` (cupy 14.x breaking change)

**Dependencies installed:** `cupy-cuda12x==14.0.1`

### TartanVO Results — TartanAir Ocean (12 trajectories)

| Trajectory | Frames | ATE RMSE (m) | Scale | RPE Trans (m/f) | RPE Rot (deg/f) | FPS |
|-----------|--------|-------------|-------|-----------------|-----------------|-----|
| P000 | 1316 | 2.502 | 0.94 | 0.025 | 0.16 | 16.2 |
| P001 | 480 | 0.510 | 1.01 | 0.015 | 0.12 | 15.4 |
| P002 | 526 | 0.258 | 0.99 | 0.012 | 0.11 | 16.0 |
| P004 | 1111 | 2.026 | 0.97 | 0.040 | 0.18 | 15.5 |
| P005 | 440 | 0.546 | 0.98 | 0.032 | 0.13 | 15.6 |
| P006 | 318 | 0.798 | 1.06 | 0.034 | 0.18 | 15.1 |
| P008 | 1216 | 2.507 | 1.01 | 0.026 | 0.18 | 14.6 |
| P009 | 373 | 0.496 | 0.99 | 0.026 | 0.14 | 13.4 |
| P010 | 306 | 0.675 | 0.99 | 0.042 | 0.19 | 14.0 |
| P011 | 553 | 0.553 | 1.01 | 0.024 | 0.18 | 15.0 |
| P012 | 523 | 0.690 | 1.00 | 0.034 | 0.18 | 15.4 |
| P013 | 595 | 0.959 | 1.01 | 0.031 | 0.20 | 15.3 |
| **Mean** | — | **1.043** | **0.99** | **0.028** | **0.16** | **15.1** |

**Key observations:**
- Scale consistently near 1.0 (TartanVO trained on TartanAir → correct scale)
- Longer trajectories (P000, P004, P008 ~1200+ frames) drift more (~2.5m ATE)
- Shorter trajectories (P002, P009) stay under 0.5m
- 100% tracking rate on all sequences
- ~15 fps on RTX 5060 Ti

### TartanVO Results — NTNU Underwater Dumbbell

| Metric | TartanAir Ocean (avg) | NTNU Underwater |
|--------|----------------------|-----------------|
| ATE RMSE | 1.04 m | **3.88 m** |
| Scale | ~1.0 | **0.033** (catastrophic) |
| RPE Trans | 0.028 m/frame | 0.134 m/frame (4.8x worse) |
| RPE Rot | 0.16 deg/frame | **1.20 deg/frame** (7.5x worse) |
| Tracking Rate | 100% | 100% |
| FPS | 15.1 | 16.8 |

**Key observations:**
- **Scale 0.033** = TartanVO predicts trajectory 30x too small
- Trajectory shape completely lost — predicted is a tiny blob vs GT dumbbell path
- Very dark, low-texture underwater images → poor optical flow → meaningless poses
- This is the expected "catastrophic failure" result — publishable finding
- Better-lit NTNU MCLab data should give TartanVO a fairer test → see exp_003

### TartanVO Results — NTNU MCLab Pool (2026-04-14)

| Metric | Dumbbell | MCLab 1 | MCLab 2 | TartanAir (avg) |
|--------|----------|---------|---------|-----------------|
| Frames | 4,515 | 7,773 | 6,063 | 647 |
| ATE RMSE (m) | 3.879 | **6.371** | **5.366** | 1.043 |
| Scale | 0.033 | **0.150** | **0.201** | 0.997 |
| RPE Trans (m/f) | 0.134 | **0.010** | **0.011** | 0.028 |
| RPE Rot (deg/f) | 1.20 | **0.40** | **0.39** | 0.16 |
| FPS | 16.8 | 20.1 | 20.0 | 15.1 |

**Key findings (MCLab vs Dumbbell):**
- **Scale improved 5x** (0.033 → 0.15-0.20) — better lighting helps optical flow
- **RPE trans improved 13x** (0.134 → 0.010) — per-frame motion much more accurate
- **RPE rot improved 3x** (1.20 → 0.40 deg) — rotation tracking significantly better
- **ATE worse** (3.9 → 5.4-6.4m) because sequences are 3x longer (7000+ vs 4500 frames)
- Scale still far from 1.0 — TartanVO's learned scale doesn't transfer to real underwater
- **Conclusion:** lighting matters hugely for optical-flow VO underwater, but sim-to-real gap remains

### NTNU Dataset Extraction (2026-04-13/14)

**Dumbbell:** 6058 frames from 6 ROS bag CSVs → PNG files
- Script: `scripts/extract_ntnu.py`
- Source: CSV with raw bytes (`alphasense_driver_ros-cam0.csv`)
- Output: `E:\NTNTU DATASET\dumbbell\images\*.png` + `timestamps.txt` + `groundtruth.tum`

**MCLab:** 15,528 frames from 2 ROS bags → PNG files
- Script: `scripts/extract_ntnu_mclab.py`
- Source: ROS bag files (`mclab_1.bag`, `mclab_2.bag`) via `rosbags` library
- Output: `E:\NTNTU DATASET\mclab_{1,2}\images\*.png` + `timestamps.txt` + `groundtruth.tum`

---

## Results Tracking System

All experiment results are tracked in `results/experiment_log.json` (git-tracked via `.gitignore` exception).
Each entry records: experiment ID, date, model, dataset, stage, modifications, weights, preprocessing, scale source, summary metrics, key findings, reproduce command.

**To view results:** `python scripts/show_results.py --table` (compact) or `python scripts/show_results.py` (detailed)
**To filter:** `--model TartanVO`, `--dataset NTNU`, `--stage 1`, `--id exp_001`

---

## Paper Writing Protocol

After completing ANY new experiment:

1. **Append entry** to `results/experiment_log.json` (copy structure from existing entry, use next ID)
2. **Regenerate paper assets:**
   ```
   python scripts/generate_paper_assets.py
   ```
   → copies trajectory PNGs to `paper_assets/figures/`, updates `paper_assets/tables/*.csv` and `*.tex`, rewrites README.md auto-generated section
3. **Commit to GitHub:**
   ```
   git add results/experiment_log.json paper_assets/ README.md
   git commit -m "exp_XXX: [model] on [dataset] — [key result]"
   git push
   ```
4. **Verify on GitHub:** open repo and confirm trajectory figures render inline in README

**Paper tables** ready to paste:
- `paper_assets/tables/results_summary.csv` — Excel/spreadsheet
- `paper_assets/tables/results_summary.tex` — LaTeX tabular block

---

## Per-Model Setup Notes

### TartanVO (Model 1) — COMPLETED
- **Branch:** `python3` (not `main`)
- **Weights:** `models/tartanvo_1914.pkl` from `https://cmu.box.com/shared/static/t1a5u4x6dxohl89104dyrsiz42mvq2sz.pkl`
- **Input:** consecutive image pairs (center-cropped to 640x448)
- **Output:** relative pose as se(3) vector (tx, ty, tz, rx, ry, rz)
- **Scale:** uses GT motion norm when pose file provided; otherwise scale=1
- **Architecture:** PWC-Net optical flow → pose regression CNN
- **Trained on:** TartanAir (synthetic)

### DPVO (Model 2) — NEXT
```bash
cd external
git clone --recursive https://github.com/princeton-vl/DPVO.git
cd DPVO
pip install .
./download_models_and_data.sh
```
- Input: image sequence + intrinsics
- Output: full trajectory (absolute poses)
- Deep patch tracking + bundle adjustment
- NeurIPS 2023
- May need `lietorch` (custom CUDA extensions)

### DROID-SLAM (Model 3) — Pending
```bash
cd external
git clone --recursive https://github.com/princeton-vl/DROID-SLAM.git
cd DROID-SLAM
pip install .
# Download droid.pth from Google Drive
```
- Input: image sequence + intrinsics
- Output: full trajectory + dense depth
- Recurrent update operator + differentiable BA
- NeurIPS 2021

---

## Dependencies

```
# Core (shared across all models)
torch>=2.13.0.dev      # PyTorch nightly cu132 — required for RTX 5060 Ti sm_120 (Blackwell)
torchvision>=0.15.0
numpy>=1.24.0
opencv-python>=4.8.0
scipy>=1.10.0
matplotlib>=3.7.0
pyyaml>=6.0
tqdm>=4.65.0
huggingface_hub       # For NTNU dataset download

# TartanVO specific
cupy-cuda12x==14.0.1  # For PWC-Net correlation layer

# Per-model dependencies installed as needed
# DPVO: lietorch, custom CUDA kernels
# DROID-SLAM: lietorch, custom CUDA kernels
```

**RTX 5060 Ti / sm_120 Blackwell — toolchain (verified 2026-05-07):**
- Driver: 591.86 (supports CUDA 13.1)
- CUDA Toolkit: nvcc 12.8 + 13.2 both installed; `CUDA_PATH=v12.8` (active)
- PyTorch: nightly `2.13.0.dev+cu132`, arch list includes `sm_120`
- `lietorch`: imports + GPU SE3 ops execute on sm_120 (was the prior DPVO blocker)
- DPVO + DROID-SLAM ran successfully (exp_010–016, exp_020–026)
- Stable PyTorch ≤2.9.x does NOT support this GPU.

## Docker images (Stage VIO)

Kept (do not delete):
- `uwvo/orbslam3:v1.0` — built locally from `external/ORB_SLAM3/Dockerfile` (Ubuntu 22.04 + OpenCV 4.5.4 + Pangolin v0.6 + ORB-SLAM3 v1.0 baked in). All ORB-SLAM3 runs use this image.
- `uwvo/vinsfusion:v1.0` — built locally from `docker/vinsfusion/Dockerfile` (ros:noetic-perception + libceres-dev + VINS-Fusion baked in with OpenCV 4 compat patches). All VINS-Fusion runs use this image. ~6.5 GB.

Removed (do not re-pull unless needed — both were dead-ends):
- `jahaniam/orbslam3:latest` — Ubuntu 18.04 + OpenCV 3.2; ABI-incompatible with modern ORB-SLAM3 v1.0 (which requires OpenCV ≥ 4.4).
- `kolinguo/orbslam3:latest` — same root cause; also dependency-base only, no ORB-SLAM3 pre-built.

When adding a new VIO system (VINS-Fusion, DM-VIO, SVIn2, etc.), prefer building from each project's source via a small Dockerfile in `external/<system>/Dockerfile`, baked locally as `uwvo/<system>:vX.Y`. Do not rely on third-party Docker Hub images unless they are clearly maintained and version-pinned to the OS / OpenCV combo we need.

---

## Communication Protocol

Before setting up each model:
1. State which model we're testing and why it's next
2. Show the setup steps
3. Run on one sequence first (P000 or small NTNU subset) as sanity check
4. If it works, run on all sequences
5. Save results, show summary table
6. Move to next model

---

## Current Status (updated 2026-05-07)

### COMPLETED experiments (51 in `results/experiment_log.json`)

**Stage 1 — Raw Benchmark:**
- exp_001 — TartanVO on 12 TartanAir Ocean trajectories (mean ATE 1.04m, scale 1.0)
- exp_002 — TartanVO on NTNU Dumbbell (4515 frames, ATE 3.88m, scale 0.033 — catastrophic, dim mono)
- exp_002b — TartanVO on Dumbbell with UW intrinsics
- exp_003 — TartanVO on MCLab, **wrong air intrinsics** (ATE 5.87m, scale 0.18)
- exp_003b — TartanVO on MCLab, **correct underwater Kalibr + fisheye undistortion** (ATE 2.22m mean, scale 0.89). **CANONICAL TartanVO BASELINE.**
- exp_005 — ReAqROVIO reference VIO ceiling (ATE ~0, scale 1.0 — baseline trajectory IS its output)

**Stage 3 — Sensor Fusion:**
- exp_004a — TartanVO + Barometer Z-constraint (mclab_1 ATE 2.06m -34%, mclab_2 unchanged — XY drift dominates)
- exp_004b — TartanVO + Rangefinder Z-constraint (same as baro, redundant)
- exp_004c — TartanVO + Loose-coupled EKF with Alphasense IMU (DEGRADES — raw accel integration + air extrinsics)
- exp_004d — **Global barometer scale s=Σ|Δz_baro|/Σ|Δz_vo| on all 3 raw models (ZERO ATE CHANGE)**
- exp_004e — **Causal EMA sliding-window dynamic scale on all 3 raw models (DEGRADES)**

**Stage 2 — Image Enhancement (Classical):**
- exp_006a — TartanVO + CLAHE (mean ATE 2.38m)
- exp_006b — TartanVO + HE+denoise (mean ATE 2.21m)
- exp_006c — TartanVO + CLAHE+sharpen (mean ATE 2.40m)

**Stage 2 — Image Enhancement (Learning-based):**
- exp_007a — TartanVO + FUnIE-GAN (mean ATE 4.04m — HURTS)
- exp_007c — TartanVO + U-Shape Transformer (mean ATE 2.98m)
- exp_007d — TartanVO + Semi-UIR (mean ATE 2.22m)

**Stage 1+2 — DROID-SLAM × Enhancement Matrix:**
- exp_010 — DROID-SLAM raw on MCLab (mean ATE 0.690m, scale 1.54) **CANONICAL DROID BASELINE**
- exp_011 — DROID-SLAM + CLAHE (mean ATE 0.583m)
- exp_012 — DROID-SLAM + HE+Denoise (mean ATE 0.839m — HURTS)
- exp_013 — DROID-SLAM + CLAHE+Sharpen (mean ATE 0.622m)
- exp_014 — DROID-SLAM + FUnIE-GAN (mean ATE 0.672m)
- exp_015 — DROID-SLAM + U-Shape (mean ATE 1.161m — HURTS)
- exp_016 — **DROID-SLAM + Semi-UIR (mean ATE 0.478m — BEST ACROSS ALL MODELS)**

**Stage 1+2 — DPVO × Enhancement Matrix:**
- exp_020 — DPVO raw on MCLab (mean ATE 0.663m) **CANONICAL DPVO BASELINE**
- exp_021 — DPVO + CLAHE (mean ATE 0.714m)
- exp_022 — DPVO + HE+Denoise (mean ATE 0.786m)
- exp_023 — DPVO + CLAHE+Sharpen (mean ATE 0.756m)
- exp_024 — DPVO + FUnIE-GAN (mean ATE 0.745m)
- exp_025 — DPVO + U-Shape (mean ATE 0.630m)
- exp_026 — DPVO + Semi-UIR (mean ATE 0.722m)

**Stage VIO — ORB-SLAM3 mono-inertial (Classical SLAM+IMU):**
- exp_040 — **ORB-SLAM3 mono-inertial raw** on MCLab (mean ATE 1.254m, scale 1.511/1.122). IMU does NOT fix scale on depth-keeping AUV. **CANONICAL ORB-SLAM3 BASELINE.**
- exp_041 — ORB-SLAM3 + CLAHE (mclab_1 collapse 6.5m, mclab_2 OK 0.285m)
- exp_042 — ORB-SLAM3 + HE+Denoise (both fail, scale=0)
- exp_043 — **ORB-SLAM3 + CLAHE+Sharpen (mean ATE 0.476m — NEW BENCHMARK LEADER, beats DROID+Semi-UIR 0.478m)**
- exp_044 — ORB-SLAM3 + FUnIE-GAN (track failure mclab_1, SIGSEGV mclab_2)
- exp_045 — ORB-SLAM3 + U-Shape (track failure mclab_1, SIGSEGV mclab_2)
- exp_046 — ORB-SLAM3 + Semi-UIR (mclab_1 0.833m best for that seq, mclab_2 collapse)

**Stage VIO — VINS-Fusion mono-inertial (Optimization-based VIO):**
- exp_050 — **VINS-Fusion raw on MCLab (mean ATE 0.692m, scale 1.044 — NEAR METRIC)**. Optimization-based sliding-window BA correctly recovers metric scale where ORB-SLAM3 (filter MAP init) fails. Same hardware, 45% better. **CANONICAL VINS-Fusion BASELINE.** Best RPE in entire benchmark (0.006 m/frame).
- exp_051 — VINS-Fusion + CLAHE (mclab_1 0.679m, mclab_2 0.335m, mean 0.507m — both near-metric, best classical enhancement)
- exp_052 — VINS-Fusion + HE+Denoise (mclab_1 0.990m, mclab_2 0.581m, both near-metric)
- exp_053 — VINS-Fusion + CLAHE+Sharpen (mclab_1 SCALE COLLAPSE — verified deterministic, mclab_2 0.251m scale 1.013 — best mclab_2 result)
- exp_054 — VINS-Fusion + FUnIE-GAN (mclab_1 0.866m, mclab_2 SCALE COLLAPSE)
- exp_055 — VINS-Fusion + U-Shape (mclab_1 SCALE COLLAPSE, mclab_2 1.146m)
- exp_056 — VINS-Fusion + Semi-UIR (mclab_1 SCALE COLLAPSE, mclab_2 0.454m)

**Key finding from VINS-Fusion enhancement matrix:** Learning enhancements (FUnIE-GAN, U-Shape, Semi-UIR) cause sequence-asymmetric scale collapse on VINS-Fusion — same root cause as ORB-SLAM3 failures (smoothed UW images destroy texture variance needed for IMU-vision joint optimization). **Both VIO architectures fail on learning-restored images for IMU init**, but VINS-Fusion fails more gracefully (degenerate scale, not SIGSEGV). Classical enhancements (CLAHE, HE+Denoise, CLAHE+Sharpen) preserve scale recovery on VINS-Fusion — CLAHE wins (mean 0.507m, -27% vs raw).

### Cross-model leaderboard (mean mclab_1+2 ATE Sim3, best variant per model)

| Method | mclab_1 | mclab_2 | Mean | Scale | Exp |
|---|---|---|---|---|---|
| **ORB-SLAM3 + CLAHE+Sharpen** | 0.676 | 0.275 | **0.476** | 1.089 | exp_043 |
| DROID-SLAM + Semi-UIR | 0.533 | 0.424 | 0.478 | 1.599 | exp_016 |
| **VINS-Fusion + CLAHE** | 0.679 | 0.335 | **0.507** | **1.022** | exp_051 |
| DPVO + U-Shape | 0.791 | 0.469 | 0.630 | 0.435 | exp_025 |
| DPVO raw | 0.791 | 0.534 | 0.663 | 0.435 | exp_020 |
| DROID-SLAM raw | 0.954 | 0.425 | 0.690 | 1.540 | exp_010 |
| VINS-Fusion raw | 0.947 | 0.436 | 0.692 | 1.044 | exp_050 |
| ORB-SLAM3 mono-inertial raw | 2.235 | 0.273 | 1.254 | 1.317 | exp_040 |
| TartanVO + HE+Denoise | ~2.2 | ~1.9 | 2.21 | ~0.89 | exp_006b |
| ReAqROVIO (VIO ceiling) | 0.000 | 0.000 | 0.000 | 1.0 | exp_005 |

### Scale correction finding (exp_004d/004e) — 2026-05-02

**Result: barometer scale correction does not improve offline ATE. This is a correct and publishable negative result.**

Root causes:
1. **Umeyama absorbs global scale** — ATE after Sim(3) alignment is invariant to any isotropic scale correction. Applying global s before Umeyama just changes what Umeyama reports as its scale (e.g. 0.818→1.520), but ATE stays identical.
2. **Dynamic scale degrades trajectory shape** — MCLab is mostly horizontal (depth-keeping AUV). In each window, Δz_baro and Δz_vo are both near zero; the ratio is noisy. EMA updates corrupt trajectory shape in ways Umeyama cannot fix globally.
3. **Coordinate frame mismatch** — Barometer measures world-frame vertical Z. VO reconstructed Z may not align with gravity axis (no explicit up-vector constraint in monocular VO). The ratio Σ|Δz_baro|/Σ|Δz_vo| compares different axes → wrong scale estimate.

**Paper framing:** "Scale correction via depth sensor is effective for ONLINE metric navigation (removes Umeyama's post-hoc scale ambiguity), but does not improve offline ATE because ATE evaluation already applies Sim(3) alignment. For AUV navigation, pressure-sensor scale initialization is recommended as a pre-processing step before any EKF fusion."

**What DOES improve ATE:** Hard Z position replacement (exp_004a, -34% on mclab_1) — this changes trajectory SHAPE, not just scale. Umeyama cannot compensate for a shape change.

Script: `scripts/dynamic_scale_correction.py` — results in `results/scale_corrected/`

### ORB-SLAM3 mono-inertial — DONE (exp_040, 2026-05-07)

**Results:**
| Seq | ATE Sim3 | ATE SE3 | Scale | Tracking | Wallclock |
|---|---|---|---|---|---|
| mclab_1 | 2.235m | 3.069m | 1.511 | 99.5% | 756s |
| mclab_2 | 0.273m | 0.674m | 1.122 | 84.0% | 735s |
| **Mean** | **1.254m** | **1.872m** | **1.317** | — | — |

**Key finding:** Mono-inertial does NOT recover metric scale reliably on depth-keeping AUV. Full analysis below — this is a publishable result, not just a setup failure.

#### Why IMU doesn't fix scale here (paper-ready analysis)

The IMU measures all 3 axes of acceleration — yet scale is still wrong. The reason is **scale observability**, which depends on the *motion geometry*, not just on whether the IMU is attached.

**Three compounding failure modes on MCLab AUV:**

1. **Slow motion → tiny signal.** MCLab AUV moves at ~0.3 m/s → horizontal accelerations ~0.05 m/s². Gravity = 9.81 m/s². Signal-to-noise ratio for scale recovery ≈ 0.5%. ORB-SLAM3 cannot reliably separate motion-induced acceleration from IMU noise at this ratio.

2. **Constant-Z → planar motion.** AUV depth-keeping eliminates vertical excitation. ORB-SLAM3 mono-inertial initialization must jointly solve for scale `s` and gravity direction `g` by equating `s × (camera translation) = (IMU metric displacement)`. With all motion in the XY plane, these equations are near-rank-deficient — infinitely many (s, g) pairs fit the observations.

3. **No gravity sweep → unobservability.** The classic result (Martinelli 2012; Huang 2019): mono-inertial scale is **unobservable** when the camera moves in a plane AND does not rotate enough for the gravity vector to sweep through the camera frame. AUV yaw-only rotation keeps gravity almost fixed in camera coordinates → observability collapses entirely.

**Why mclab_2 is better (scale=1.122 vs mclab_1=1.511):** mclab_2 tracking=84% means ORB-SLAM3 reset the map 1+ times mid-sequence. Each reset triggers a fresh IMU initialization. If one reset window had more 3D motion content (a short descent, a faster turn), scale was re-estimated more accurately and that sub-map dominated the final trajectory. This is a stochastic scene-content effect, not a systematic improvement.

**Contrast with DROID-SLAM:** DROID-SLAM recovers scale geometrically from scene structure (loop closure + dense BA) without any IMU. It achieves scale=1.19 vs ORB-SLAM3 mono-inertial 1.511 on mclab_1. **A learning-based mono-VO with loop closure outperforms a classical VIO on this AUV platform.**

**Paper framing:** "Mono-inertial VIO scale observability requires sufficient IMU excitation — an assumption violated by AUV depth-keeping. This is a fundamental limitation of monocular-inertial SLAM on AUVs (not a failure of ORB-SLAM3 specifically). Stereo-inertial or pressure-sensor-aided initialization would remove this dependency. The result demonstrates that on underwater platforms with constrained motion, learning-based SLAM with loop closure is a stronger choice than classical VIO."

**Setup:** `uwvo/orbslam3:v1.0` (Ubuntu 22.04, Pangolin v0.6, KannalaBrandt8 UW config). Images staged via NTFS hardlinks (EuRoC layout). Custom `/usr/local/bin/with-xvfb` replaces `xvfb-run` (which hangs in containers on SIGUSR1).

**ORB-SLAM3 enhancement matrix DONE (exp_041–046):** CLAHE+Sharpen (exp_043) is benchmark leader (mean ATE 0.476m). 4 of 6 enhancements broke ORB-SLAM3 — feature-based SLAM is brittle to image preprocessing. Detailed report: `paper_assets/reports/model_orbslam3.md`.

**VINS-Fusion enhancement matrix DONE (exp_050–056):** Best = CLAHE (mean 0.507m, scale 1.022, both seqs near-metric). Raw 0.692m. Learning enhancements all cause sequence-asymmetric scale collapse (same as ORB-SLAM3). VINS-Fusion fails more gracefully (degenerate scale, no SIGSEGV). 7 of 12 enhancement cells produce useful results vs ORB-SLAM3's 5 of 12 — VINS-Fusion is more enhancement-tolerant. Detailed report: `paper_assets/reports/model_vinsfusion.md`.

**Stage VIO PAPER DRAFT READY (`paper_assets/reports/paper_vio_underwater.md`):** Full IEEE-formatted manuscript covering ORB-SLAM3 + VINS-Fusion (28 cells) on NTNU MCLab. Three findings: (1) architecture > hardware on AUV scale recovery, (2) enhancement is architecture-specific, (3) learning enhancements break classical mono-inertial VIO. Recommended deployment: VINS-Fusion + CLAHE.

**NEXT (per user direction):** Two-paper plan:
1. **MethodsX paper** — repackage current work as reproducible benchmark protocol (~70-80% accept odds). Action: make repo public, push Docker images, write protocol document.
2. **Paper #2 — Foundation depth models for underwater monocular VO** — explore DepthAnything / Metric3D / Marigold on UW data as alternative scale source. Strong PhD foundation. ~6-10 weeks. Target Ocean Engineering / RAS / RA-L depending on results.

**Skipping:** DM-VIO, SVIn2, Stage 4 agentic — diminishing returns vs the foundation-depth direction.

**Stage 5 — VO+IMU Fusion DONE (2026-05-08):**
Two principled fusion methods on TartanVO/DPVO/DROID-SLAM × mclab_1+2:
- **exp_100** — RI-EKF on SE_2(3) (Forster preintegration + 15-DoF error state). Two real bugs found and fixed during this work: (1) `R_world_imu0` was assigned `R_imu_cam` instead of `R_cam_imu` so gravity pointed in cam +X; after fix `g_world ≈ [-0.108, 9.306, 2.793]` ✅. (2) gyro-bias guard was 0.05 rad/s, rejecting the genuine 0.047 rad/s bias; raised to 0.10 rad/s. After both fixes, **100-frame SE3 ATE: 0.71m → 0.0155m (46× improvement)** but full-sequence drift unbounded: SE3 ATE 0.015→0.085→0.17→1.04→4.70m at N=100/200/400/800/1600. 68% Mahalanobis rejections at full length. Filter is worse than raw VO past ~400 frames.
- **Method B (`src/fusion/imu_scale.py`)** — direct windowed `d_imu/d_vo` median estimator. Built but no `exp_` ID assigned (does not improve any aligned metric). Heavy-tailed scale distribution (median 0.7 vs ideal 1.0); v=0 window assumption fatal at 0.34 m/s steady velocity.
- **Diagnosis:** Martinelli 2014 unobservability — planar AUV motion + no gravity sweep ⇒ scale and accel-bias unobservable. Same root cause as exp_040 (ORB-SLAM3 mono-inertial scale 1.51). **Dataset-intrinsic, not algorithm-specific.**
- **exp_120–125 — Depth-anchored fusion (the pivot):** barometer-Z replacement + optional gyro yaw correction.
  - **exp_120 (TartanVO+Z): mclab_1 −47.7%, mclab_2 −26.4%** — first positive Stage 5 result; generalises and improves on exp_004a (TartanVO −34% mclab_1 only).
  - exp_121 (TartanVO+Z+yaw): degrades (gyro-bias residual integrates to more drift than VO yaw).
  - **exp_122/124 (DPVO/DROID +Z): degrades 3–5×** — near-metric VOs hurt by slope-calibration noise. Depth substitution is conditional on poor intrinsic VO scale.
  - exp_123/125 (+yaw): always worse, confirms gyro yaw correction unusable on this data.
- **Paper:** Full IEEE-formatted Stage 5 report at `paper_assets/stage5_imu_fusion.md` (~3000 words, math, 5 figures in `paper_assets/figures/stage5/`, three-part finding: RI-EKF fails, direct-scale fails, depth-anchor helps poor-scale VO only).

### Pending
- LEAP-VO, DPV-SLAM++ — **unblocked** (nvcc 12.8 + sm_120 + lietorch all verified 2026-05-07). Run when needed.
- MASt3R-SLAM — still blocked on Python 3.11 (host runs 3.13). Would need a separate venv.
- Stage 4: Agentic adaptive selection across all methods

---

## Start Command (for new Claude sessions)

"UW-VO-Bench project in `D:\Operation Younas\4 dinoVo\UW-VO-Bench\`.
GitHub: https://github.com/Malash99/UW-VO-Bench. **Active branch: `VIO`** (Stage VIO milestone).

51 experiments completed (Stage 5 now done). **Current best: ORB-SLAM3 + CLAHE+Sharpen (exp_043, mean ATE 0.476m).**

Mono-VO models benchmarked (Stage 1+2, raw + 6 enhancements each):
- TartanVO (exp_001–007d): best 2.21m (HE+Denoise), baseline 2.22m (exp_003b)
- DROID-SLAM (exp_010–016): best 0.478m (Semi-UIR), baseline 0.690m (exp_010)
- DPVO (exp_020–026): best 0.630m (U-Shape), baseline 0.663m (exp_020)

VIO systems benchmarked (Stage VIO):
- ORB-SLAM3 mono-inertial (exp_040–046): best **0.476m (CLAHE+Sharpen, exp_043)**, raw 1.254m. 4 of 6 enhancements broke ORB-SLAM3 → filter-based SLAM brittle.
- VINS-Fusion mono-inertial (exp_050): raw 0.692m, scale 1.044 (near metric). Optimization-based sliding-window BA recovers metric scale where ORB-SLAM3 fails on same data. Best RPE (0.006 m/frame).

**Stage 4 — Oracle / adaptive-selection upper-bound analysis (done 2026-05-14):**

Four oracle bounds computed on a 26-method catalogue (DROID/DPVO/ORB-SLAM3/VINS-Fusion variants) × 2 sequences:

| Oracle | Mean ATE | Gain vs best single | Honesty |
|---|---:|---:|---|
| Per-window (per-method Sim(3))   | 0.306 m | +22.0 %  | **Optimistic** — leaks test-seq GT into per-method alignment |
| Per-frame (per-method Sim(3))    | 0.260 m | +33.6 %  | More optimistic + implausible 20 Hz switching |
| Single-Sim(3) (raw stitching)    | 5.68 m  | −1348 %  | **Broken** — frame mismatch across methods |
| **Cross-sequence scale transfer**| **0.449 m** | **+13.0 %** | **Honest deployment ceiling** |

Best single method same-sequence: 0.392 m (DROID+Semi-UIR on m1, VINS+CLAHE+Sharpen on m2).
Best single transferred cross-sequence: **VINS-Fusion + CLAHE = 0.516 m in BOTH directions of transfer**.

**KEY FINDINGS:**
1. Conventional per-method-aligned oracle (+22 %) overstates the deployable bound by ~70 %.
2. Naive raw-trajectory stitching is broken: monocular VO/VIO methods do not share a world frame (DROID +X != VINS +X). Restricting to scale-similar methods does not fix it (still 5.34 m). Frame mismatch, not scale alone.
3. Adaptive gain is sequence-asymmetric: +9.7 % on `mclab_1` (DROID+Semi-UIR wins 69 % of windows) vs +34.9 % on `mclab_2` (no method dominates).
4. **Engineering recommendation: VINS-Fusion + CLAHE as the underwater mono-VIO default.** It transfers across sequences with the most stable Sim(3) scale (1.01–1.05) and wins both directions of cross-seq calibration.

**Publishability:** +13 % adaptive ceiling on 2 sequences is below the bar for RA-L / TRO / ICRA. The oracle ANALYSIS itself is publishable as a section of a benchmark paper (negative result + diagnosis = novel contribution).

Full IEEE writeup: `paper_assets/reports/oracle_analysis.md`. Script: `scripts/compute_oracle.py`. Data: `results/oracle_bound.json`, `results/oracle/`. Plots: `paper_assets/figures/presentation/oracle_*.png`. Summary section in `paper_assets/presentation.md` Part 5.

**DO NOT** (a) re-run the per-method-aligned oracle and quote +22 % as deployable — it's misleading; (b) attempt to fix the single-Sim(3) stitching oracle without addressing frame incompatibility (requires continuous cross-method pose-graph link, not in scope); (c) build a learned selector before AQUALOC validation tightens the cross-seq ceiling.

---

**Stage 5 — Post-hoc VO+IMU Fusion (exp_100, 120–125; done 2026-05-08):**
- RI-EKF (exp_100) and direct IMU scale extraction both fail on AUV depth-keeping motion (Martinelli 2014 unobservability — planar motion, no gravity sweep). Same root cause as exp_040 ORB-SLAM3 mono-inertial scale failure.
- **Depth-anchored fusion (exp_120, TartanVO+Z): mclab_1 −47.7%, mclab_2 −26.4%** — generalises exp_004a; only Stage 5 method that helps. Hurts DPVO/DROID (near-metric, calibration noise > signal). Gyro yaw correction always degrades.
- Full IEEE paper: `paper_assets/stage5_imu_fusion.md`. Figures: `paper_assets/figures/stage5/`.

---

**Planned: Stages 7 + 8 — Stereo + Model-Aided INS (~5–6 weeks total, planned 2026-05-14)**

Decision made 2026-05-14 after a long planning session covering oracle analysis, contribution framing, and dataset audit. Full goals captured in plan file `C:\Users\PC\.claude\plans\so-now-i-want-proud-shell.md`.

**Why both:** Stage 7 (stereo) settles the physics ceiling for UW monocular scale recovery — no learning, no overfitting, ~3 weeks. Stage 8 (model-aided INS) uses autopilot control signals (thruster PWM + battery + IMU + barometer) as a metric scale anchor; bypasses Martinelli unobservability by adding force measurements. Together they form a controlled comparison: *"physics > dynamics > learning > kinematics for UW mono scale."*

**Data audit (done 2026-05-14) — what `mclab_1.bag` actually contains beyond cam0:**
- `/mavros/rc/out` (7906 msgs, ~20 Hz) — **thruster PWM commands**, NEW for this project
- `/mavros/battery` (19766 msgs, ~50 Hz) — voltage/current/charge, NEW
- `/mavros/local_position/pose` (19687 msgs, 50 Hz) — Pixhawk EKF own estimate, NEW (benchmark as exp_160 autopilot baseline)
- `/dataset/motion_stats` (21876 msgs, Float32MultiArray) — unknown contents; extract and inspect
- `/alphasense_driver_ros/cam1` (7885 msgs, 20 Hz) — stereo right camera, never extracted

**Stage 7 plan summary (exp_150–154, ~3 wk):**
- Phase 1: extract cam1 (add `--camera` arg to `scripts/extract_ntnu_mclab.py`)
- Phase 2: stereo calibration plumbing (water intrinsics + air extrinsics, `fisheye_stereo_rectify()` in `src/utils/undistort.py`)
- Phase 3: EuRoC MH_03 sanity check — ORB-SLAM3 stereo-inertial < 0.10 m, VINS-Fusion < 0.20 m, DROID stereo < 0.10 m
- Phase 4: raw stereo on MCLab (3 systems × 2 seqs = 6 cells)
- Phase 5: CLAHE + CLAHE+Sharpen on best stereo system × 2 seqs (4 cells)
- Phase 6: IEEE-format report `paper_assets/reports/stage7_stereo.md`
- Primary metric: SE(3) ATE (no Sim(3) scale correction) + scale ratio — exposes whether scale was actually recovered

**Stage 8 plan summary (exp_160–164, ~2–3 wk, GATED on Stage 7):**
- Phase 7: extract PWM, battery, autopilot pose, motion_stats CSVs
- Phase 8: vehicle dynamics parameter identification (`M_eff·v̇ = T(PWM,U) - D·|v|v + (B-W)ẑ`). Cross-seq fit (m1↔m2). Use BlueRobotics T200 thruster curves as prior if the vehicle uses them; otherwise joint fit using GT velocity.
- Phase 9: model-aided scale anchor applied to mono VO outputs (TartanVO, DPVO, DROID). exp_164 stacks rangefinder Z anchor on top.
- Phase 10: comparison table (mono raw / mono+IMU / depth / rangefinder / model-aided / stereo) — the headline of the benchmark paper.
- **Risk: depth-keeping AUV → low force excitation → same unobservability that killed Stage 5.** Velocity-prediction RMSE on held-out sequence is the gate; if > 0.1 m/s, Stage 8 reports as negative result with diagnosis (publishable like Stage 5 already is).

**Contribution framing for the final benchmark paper — DO NOT OVERSTATE:**
- This is a *benchmark paper*, not a method paper. Don't pitch it as "we propose X".
- Novelty is breadth (5 systems × 7 enhancements × 6 scale-recovery strategies) + diagnosis (Martinelli, learning-enhancement-breaks-VIO, oracle leakage) + one small new method angle (Stage 8 model-aided INS as scale anchor for mono VO).
- Target venues (no APC): **IEEE Journal of Oceanic Engineering (primary), OCEANS conference (secondary)**. Realistic ~35–50 % accept with Stages 7+8 + AQUALOC.
- DO NOT pitch this at RA-L / TRO / IJRR. Reviewers will reject for insufficient methodological novelty or single dataset.

**DO NOT (carried from oracle analysis + this planning session):**
- Re-run the per-method-aligned oracle and quote +22 % as deployable — it's misleading; the honest cross-seq number is +13 %.
- Build a learned selector before AQUALOC.
- Pitch Stage 7 or Stage 8 as a standalone paper — they are sections of the benchmark paper.
- Promise "totally solves scale" — at best, stereo gives ~0 % scale error, model-aided gives ±15 %, both with caveats.
- Pursue LoRA fine-tuning of foundation depth on this dataset — overfitting risk is real, and Stage 6 showed the bottleneck is per-frame depth noise (SNR 0.17 from slow AUV motion), not the scale magnitude.

**Files to read first in a future session resuming this work:**
- Plan file: `C:\Users\PC\.claude\plans\so-now-i-want-proud-shell.md`
- Oracle report: `paper_assets/reports/oracle_analysis.md`
- Stage 5 report: `paper_assets/stage5_imu_fusion.md`
- Stage 6 report: `paper_assets/reports/stage6_foundation_depth.md`
- Presentation deck: `paper_assets/presentation.md`

---

## Stage 9 — Sim→Real Privileged-Sensor Teacher→Student Distillation (ACTIVE, started 2026-05-30)

**New thesis arc requested by instructor Dr. Muhammed Ibrahim.** Distinct from the benchmark paper
(Stages 1–8). Plan file: `C:\Users\PC\.claude\plans\so-look-the-needed-lexical-sky.md`.

**The idea (privileged information / cross-modal knowledge distillation):** Train a TEACHER network in
simulation that *sees expensive sensors* (stereo cameras + IMU + pressure/depth, plus DVL as a sim-only
extra) and produces accurate **metric** odometry. Distil that into a STUDENT that runs at inference with
**only a monocular camera**. Then test the student on the real NTNU MCLab benchmark.

**Why this is the right follow-on:** This project already PROVED (Stages 5/6, exp_040/exp_100) that
monocular VO/VIO cannot recover metric scale on a slow depth-keeping AUV (Martinelli unobservability).
Privileged-sensor distillation is the principled fix: inject scale at *train* time from sensors that
observe it, keep a mono-only network at *test* time. The existing real benchmark is the sim-to-real
test bed.

**Staged so no step is a dead end** (each is independently writeable; the project has published negative
results before — Stage 5):
- **Step 1 — Simulator selection: DONE 2026-05-30.** Evaluated the instructor's simulator list; selected
  & verified **HoloOcean** (UE5). Note: UUV Simulator (archived 2023) and URsim (dead 2019) are dead
  ends; Kinovea is a video-analysis tool, not a simulator. Report: `paper_assets/reports/sim_evaluation.md`.
- **Step 2 — Realistic dataset generation: DATASET DONE 2026-06-12 (see detailed log below); PoC next.**
  Config-driven generator (`scripts/holoocean_generate_dataset.py`, BlueROV2 agent). Evolution:
  analytic "pilot" → constant-speed carrot-PID "real16" → **OSL trajectory REPLAY** (real recorded
  BlueROV2 runs: real time-varying speeds, real depth changes). Current dataset: **`osl12`** = 12 seqs,
  ~112k stereo pairs (`E:\UW-SIM-OUTPUT\holoocean\osl12`); pilot/real16 deleted. The **GO/NO-GO gate**
  is next: does the distilled mono student recover metric scale on held-out sim that mono-alone cannot?
- **Step 3 — Real-data test (gated on PoC GO):** extract NTNU stereo `cam1`; run distilled student on
  real cam0; compare scale + SE(3) ATE vs existing mono baselines, same Umeyama/ATE protocol.

**Scope notes (UPDATED 2026-05-30 — supersede older benchmark-phase guards for THIS arc only):**
- **Training/fine-tuning IS in scope here** — the teacher & student WILL be trained; that is the
  contribution. The earlier "no learned selector / no foundation-depth fine-tune" guards were about the
  *adaptive-selection* benchmark work and do NOT constrain Stage 9. (Still guard overfitting: split by
  sequence, hold out an environment, report sim-to-real honestly.)
- **Publication target is open** — aim for a scientific journal (IEEE JOE / RA-L / Ocean Engineering /
  RAS / Sensors), conference OCEANS, with MethodsX as a possible companion. Decide once pilot/full show
  how strong the result is.

**HoloOcean setup (verified working 2026-05-30 — how to run it):**
- Repo cloned at `E:\sim-tools\HoloOcean` (Unreal-EULA-gated; needed Epic↔GitHub link, done).
- Isolated env `E:\sim-tools\holoocean-venv` (Python 3.11 via `uv`; host Python 3.13 is too new).
  Install with `uv pip install`, NOT `python -m pip` (uv venvs ship no pip).
- **World/data redirected to E: via env var `HOLODECKPATH=E:\sim-tools\holoocean-data`** (NOT
  HOLOOCEANPATH). `holoocean==2.3.0`; Ocean world (5.8 GB) installed there.
- Run the generator: set `HOLODECKPATH`, then
  `E:\sim-tools\holoocean-venv\Scripts\python.exe scripts/holoocean_generate_dataset.py --stage osl12`.
  (The earlier one-shot spike `scripts/holoocean_export.py` is superseded by the generator.)
- Sensors confirmed: `IMUSensor`, `DVLSensor`, `DepthSensor` (pressure), `RangeFinderSensor`,
  `PoseSensor` (GT), `VelocitySensor`. Multi-rate via `ticks_per_sec` (each sensor `Hz` must divide it).
  `BlueROV2` agent = the real Blue Robotics vehicle (control_scheme 0 = 8 thrusters, 1 = PID-to-pose).
- **STEREO on BlueROV2:** it has only ONE `CameraSocket`, so stereo = two RGBCameras mounted at a manual
  agent-frame `location` offset (0.30 m baseline). Verified genuine L-R parallax. (Earlier
  CameraLeftSocket/CameraRightSocket sockets belong to the generic HoveringAUV, not BlueROV2.)
- All generated data goes to **`E:\UW-SIM-OUTPUT\holoocean\`** (NOT in the repo — too large).

### Step 2 detailed log — dataset generation (what we did + why)

**Sensor capability fit (verified):** BlueROV2 carries every privileged modality we need + GT pose,
and a downward RangeFinder that matches the real NTNU rig. Privileged scale signal is clean: in every
dataset, **DVL forward velocity ≈ VelocitySensor ≈ GT speed** (verified across pilot/real16/osl12).

**Bugs found via smoke-testing (each fixed before scaling up — this is why we smoke-test):**
1. `PoseSensor` emits a null (all-zero) rotation on the warm-up tick → SciPy rejects it. Guard degenerate
   matrices in `pose_to_tum`.
2. **`Tank` world has NO physics** (pose stays all-zero — it's an inert stub). Switched the pool-analog
   env to **`SimpleUnderwater`** (enclosed walls + pipes; verified working). **AVOID `Tank`.** Working
   worlds: SimpleUnderwater, PierHarbor, OpenWater, Dam, FlatUnderwater.
3. Stereo cameras initially identical → was a textureless-wall frame, not broken geometry; verified the
   manual offset gives real parallax, set baseline 0.30 m.

**CURRENT DATASET: `osl12` (generated 2026-06-12). Older `pilot/` (analytic, 1.7 m/s) and `real16/`
(constant 0.5 m/s carrot-PID) were DELETED 2026-06-12** — the user flagged constant-velocity/
constant-depth motion as an unrealistically clean sim risking wrong claims. Only `osl_smoke` (2 seqs,
debug) and `osl12` exist on E: now. Both are reproducible from the git-committed generator + seeds.

**OSL trajectory REPLAY engine (the current motion engine, commit `000b6a7`):** REPLAYS the 39 real
**Ocean Systems Lab (Heriot-Watt) BlueROV2 tank runs** (`E:\sim-tools\osl_bluerov_traj`, ~10 Hz
odometry; per-run stats table `E:\sim-tools\osl_run_stats.json`). Decision 2026-06-06: replaying OSL
is training-legal (real NTNU + AQUALOC stay held-out; OSL is not a benchmark here) — this supersedes
the older "match stats, don't replay" policy. Engine details:
- `load_osl_run`: per-run **dt inference** (median |Δpos|/|v_body| ≈ 0.099 s) since the CSVs carry no
  time column; builds pos(t)/yaw(t)/speed(t).
- **Rigid world fit: translate + random yaw rotation ONLY — NEVER scale** (scaling would corrupt the
  metric speeds). Time-indexed PID pose target (lookahead 0.5 s) with the **RECORDED yaw** (preserves
  real crabbing/sway).
- **Placement + DR rejection-sampling probe** (key lesson of this stage): SimpleUnderwater is open
  rocky TERRAIN, not an enclosed pool — local texture varies across the map, AND a bad DR draw
  (dawn light + fog_depth ~4) kills stereo parallax at ANY location. Before each full run, the
  generator teleports along the candidate path, measures stereo L-R diff at 4 poses, and
  rejection-samples (placement × DR) until probe ≥ 1.0 (up to 4 placements × 3 DR draws; all
  recorded in `meta.json`). DR ranges tightened: fog_depth 4.5–8.0, time_of_day 8–17, fog density
  0.4–1.8. Principle: **DR must never destroy the privileged signal being distilled.**
- Per-seq fidelity metrics in meta + manifest: realized-vs-recorded **xy/z tracking RMSE**, **speed
  RMSE**, **stereo health**; `replay_status` gates ok / stereo_dead / bad_track.
- Stages: `osl_smoke` (2) / `osl12` (12) / `osl_full` (38, post-GO). Legacy synthetic stages
  (smoke/real16/full) remain in the code but are superseded.

**`osl12` validated 2026-06-12 — 12/12 ok (~112k stereo pairs):** xy RMSE 0.022–0.408 m, z RMSE
0.010–0.026 m, speed RMSE 0.051–0.175 m/s, stereo health 2.25–4.39 (all healthy). Real speed
diversity preserved: realized medians 0.224–0.701 m/s incl. one slow run (0.22) and 2 m/s transients.
**Split: 9 train / 3 val — val = seq_0009 (12-01 run12, unseen run from a train day) + seq_0010/0011
(19-02 runs 2&6 — the ENTIRE recording day 19-02-2024 is held out; never train on it).**
Excluded: 12-01 run13 (median speed 0.07 m/s, near-stationary). Validation overlays
(recorded-vs-realized XY/depth/speed): `E:\UW-SIM-OUTPUT\holoocean\osl12\_plots\` via
`scripts/holoocean_validate_replay.py`.

**NEXT: Phase A-minimal PoC (the GO/NO-GO) on osl12.** Design locked 2026-06-06 with the user:
- **Students (sensor-ablation ladder, same data, different input channels):** mono-only (headline),
  mono+IMU, mono+pressure, stereo (upper-bound REFERENCE only — stereo recovers scale geometrically,
  so it is not a distillation demo).
- **Control (the confound killer):** a mono student trained SCALE-FREE (unit-norm translation loss) —
  architecturally denied metric info. GO = distilled student's scale ratio ≈ 1.0 on val while the
  control's is not. Guards against "the net memorized sim speed priors" (Story B).
- **Teacher: staged.** Phase A = oracle (GT pose; = plain supervised learning, de-risks the student
  side). Phase B = learned sensor-network teacher (stereo+IMU+pressure → metric pose; what Step 3
  needs since the real ocean has no GT). A-vs-B difference per student = the distillation gap (a
  paper table in itself).
- **Phase A-minimal first:** mono student + scale-free control ONLY (2 trainings, one loss-function
  difference) — fastest path to the GO/NO-GO verdict. Extend the ladder only if the gate passes.
- **Report scale-ratio + SE(3) ATE, NEVER Sim(3) ATE** for the gate (Umeyama absorbs scale and hides
  exactly the thing being measured).

---

Reports for paper:
- `paper_assets/reports/paper_vio_underwater.md` — **IEEE-formatted Stage VIO manuscript draft** (ORB-SLAM3 + VINS-Fusion, 28 cells, 6 figures, full IMRaD structure). Recommended starting point.
- `paper_assets/reports/model_orbslam3.md`, `paper_assets/reports/model_vinsfusion.md` — per-model deep dives.
- `paper_assets/reports/all_results.md` — combined leaderboard across all 5 systems.

**Datasets:** `E:\NTNTU DATASET\` is the canonical home for ALL extracted underwater data (dumbbell, mclab_1, mclab_2). Raw .bag at `E:/NTNTU DATASET/subset-mclab/<seq>/<seq>.bag`. Resolved in code via `src.utils.paths.ntnu_data_root()` — never hardcode the path.

**GPU stack (verified 2026-05-07):** RTX 5060 Ti sm_120, driver 591.86, nvcc 12.8, PyTorch nightly cu132 with sm_120 in arch list, lietorch GPU works.

**NEXT (planned 2026-05-14, gated on session resumption):**
1. **Stage 7 — Stereo benchmark** (exp_150–154). Extract cam1, run ORB-SLAM3 / VINS-Fusion / DROID stereo on mclab_1+2 (raw + CLAHE + CLAHE+Sharpen). ~3 weeks. Headline: does stereo recover metric scale UW where every mono pipeline could not?
2. **Stage 8 — Model-aided INS** (exp_160–164). PWM + battery + IMU dynamics-based scale anchor. ~2–3 weeks. GATED on Stage 7 done. Risk: same low-excitation unobservability that killed Stage 5; mitigated by cross-seq velocity-RMSE gate.
3. AQUALOC cross-dataset validation (separate ~3–4 wk phase, required for IEEE JOE / RA-L).

**Skipping** (per oracle analysis + 2026-05-14 planning decision):
- Learned adaptive selector (oracle +13 % ceiling is too low; promote oracle analysis to a paper section instead)
- Standalone adaptive-selection paper at flagship venues (won't survive review)
- LoRA fine-tune of foundation depth (overfitting risk + foundation depth's per-frame SNR is the limit, not its scale magnitude)
- DM-VIO, SVIn2 (diminishing returns vs Stages 7+8)

Results tracked in `results/experiment_log.json` (60 entries).
View: `python scripts/show_results.py --table`."
