# CLAUDE.md — UW-VO-Bench: Underwater Visual Odometry Benchmark

## Project Overview

**Objective:** Systematically benchmark existing open-source Visual Odometry (VO) and Visual-Inertial Odometry (VIO) systems on underwater data. Build toward a journal paper with 4 layers of contribution: raw benchmark → image enhancement → IMU fusion → agentic adaptive selection.

**Target Venue:** IEEE RA-L or Ocean Engineering (journal paper)

**Hardware:** RTX 5060 Ti (16GB VRAM), Intel i5-14400F, Windows 11

**GitHub:** https://github.com/Malash99/UW-VO-Bench

**Related Project:** DINO-VO reimplementation in `../Operation-710/` (kept in parallel)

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
Multiple Claude agents may run in parallel. Each model owns a 10-ID block; check README "Experiment ID Allocation" table before claiming new IDs and update it in the same commit. Reserved blocks: 008–009 DPVO, 010–019 DROID-SLAM, 020–029 ORB-SLAM3. **Never overwrite an existing ID** — `generate_paper_assets.py` keys by ID and collisions silently corrupt paper tables.

---

## Model Testing Order

| Priority | Model | Type | GitHub | IMU? | Setup | Status |
|----------|-------|------|--------|------|-------|--------|
| 1 | TartanVO | Learning VO | castacks/tartanvo | No | Easy (Python) | **DONE** |
| 2 | DPVO | Learning VO | princeton-vl/DPVO | No | Medium (CUDA ext) | **ON HOLD — needs nvcc** |
| 3 | DROID-SLAM | Learning SLAM | princeton-vl/DROID-SLAM | No | Medium (CUDA ext) | **ON HOLD — needs nvcc** |
| 4 | LEAP-VO | Learning VO | chiaki530/leapvo | No | Medium (CUDA ext) | **ON HOLD — needs nvcc** |
| 5 | DPV-SLAM++ | Learning SLAM | princeton-vl/DPV-SLAM | No | Same as DPVO | **ON HOLD — needs nvcc** |
| 6 | MASt3R-SLAM | Foundation SLAM | rmurai0610/MASt3R-SLAM | No | Medium (CUDA ext) | **ON HOLD — needs nvcc + Py3.11** |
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

### NTNU Underwater — Dumbbell (real underwater, extracted)
- **Raw source:** `D:/Operation Younas/0 Yonis Ops/younisOps/Dataset/Raw_Dataset/Dumbbell path/`
- **Extracted to:** `data/ntnu/dumbbell/` (6058 PNG frames, timestamps, GT)
- **Images:** 720x540 mono8 (grayscale), very dark, low texture
- **GT:** `qualisys_ariel_odom_traj_8_id6.tum` — TUM format, 10595 poses at 50Hz
- **Matched:** 4515 of 6058 images matched to GT within 50ms
- **Note:** This is from an older version of the NTNU dataset. Images are very dark — challenging even for humans.
- **Lighting issue:** Low external light + low onboard LED → poor feature extraction

### NTNU Underwater — MCLab Pool (real underwater, EXTRACTED)
- **Download location:** `E:/NTNTU DATASET/`
- **Extracted to:** `data/ntnu/mclab_1/` and `data/ntnu/mclab_2/`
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
- Output: `data/ntnu/dumbbell/images/*.png` + `timestamps.txt` + `groundtruth.tum`

**MCLab:** 15,528 frames from 2 ROS bags → PNG files
- Script: `scripts/extract_ntnu_mclab.py`
- Source: ROS bag files (`mclab_1.bag`, `mclab_2.bag`) via `rosbags` library
- Output: `data/ntnu/mclab_{1,2}/images/*.png` + `timestamps.txt` + `groundtruth.tum`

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
torch>=2.0.0          # Using nightly cu128 for RTX 5060 Ti (sm_120)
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

**RTX 5060 Ti Note:** Requires PyTorch nightly with CUDA 12.8 (sm_120 Blackwell).
Stable PyTorch ≤2.9.x does NOT support this GPU.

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

## Current Status (updated 2026-04-30)

### COMPLETED experiments (15 in `results/experiment_log.json`)

**Stage 1 — Raw Benchmark:**
- exp_001 — TartanVO on 12 TartanAir Ocean trajectories (mean ATE 1.04m, scale 1.0)
- exp_002 — TartanVO on NTNU Dumbbell (4515 frames, ATE 3.88m, scale 0.033 — catastrophic, dim mono)
- exp_002b — TartanVO on Dumbbell with UW intrinsics
- exp_003 — TartanVO on MCLab, **wrong air intrinsics** (ATE 5.87m, scale 0.18)
- exp_003b — TartanVO on MCLab, **correct underwater Kalibr + fisheye undistortion** (ATE 2.22m mean, scale 0.89). **CANONICAL VO BASELINE.**
- exp_005 — ReAqROVIO reference VIO ceiling (ATE ~0, scale 1.0 — baseline trajectory IS its output)

**Stage 3 — Sensor Fusion:**
- exp_004a — TartanVO + Barometer Z-constraint (mclab_1 ATE 2.06m best, mclab_2 4.82m)
- exp_004b — TartanVO + Rangefinder Z-constraint
- exp_004c — TartanVO + Loose-coupled EKF with Alphasense IMU (DEGRADES; raw accel integration + air calibration extrinsics + over-tight R_rot. Z-constraint > full EKF for this dataset)

**Stage 2 — Image Enhancement (Classical):**
- exp_006a — TartanVO + CLAHE (mean ATE 2.38m, **classical winner**)
- exp_006b — TartanVO + HE+denoise
- exp_006c — TartanVO + CLAHE+sharpen

**Stage 2 — Image Enhancement (Learning-based, this session 2026-04-30):**
- exp_007a — TartanVO + FUnIE-GAN (mean ATE 4.04m, **HURTS** — chroma hallucination on monochrome MCLab biases optical flow)
- exp_007c — TartanVO + U-Shape Transformer (mean ATE 2.98m, helps mclab_2 dramatically: 4.83→2.33m)
- exp_007d — **TartanVO + Semi-UIR (mean ATE 2.22m, BEST OVERALL — beats classical CLAHE)**

### Stage 2 leaderboard (mean mclab_1+2 ATE)
| Method | mclab_1 | mclab_2 | Mean |
|---|---|---|---|
| **Semi-UIR (exp_007d)** | 3.00 | **1.44** | **2.22** ← winner |
| CLAHE classical (exp_006a) | 3.00 | 1.75 | 2.38 |
| U-Shape (exp_007c) | 3.63 | 2.33 | 2.98 |
| Raw (exp_003b) | 3.13 | 4.83 | 3.98 |
| FUnIE-GAN (exp_007a) | 3.88 | 4.20 | 4.04 |

### Infrastructure built this session
- `scripts/enhance_dataset.py` — generic offline learning-based enhancement runner. Methods registered: `funiegan`, `ushape`, `semiuir`. Adding a new method = `_build_X` + `_enhance_X` + entry in `METHODS`. Writes to `data/ntnu/<seq>/images_<method>/` plus `timing_<method>.json`.
- `scripts/run_tartanvo_mclab.py` — added `--images-subdir` and `--results-subdir` flags. Backward compatible.
- `scripts/fuse_z_constraint.py` — added `--pred-dir` and `--out-dir` flags so it can fuse predictions from any TartanVO variant.
- `src/datasets/ntnu_bench.py` — added `images_subdir=` parameter to `NTNUSequence`.
- `external/Semi-UIR/deform_conv.py` — replaced `mmcv.ops.modulated_deform_conv2d` with `torchvision.ops.deform_conv2d` shim (mmcv unavailable on Py3.13/CUDA12.8/sm_120).
- Water-Net dropped: official repo is TF1.4 (incompatible). Note in paper.

Last commit: `43951ba exp_007a/c/d: Stage 2 learning-based UW image enhancement`. Pushed to GitHub.

### BLOCKED — DPVO (GPU crash, platform incompatibility)

**Status: DPVO builds and loads but crashes at runtime on every GPU Lie group op.**

**Root cause (confirmed 2026-05-01):** `lietorch_backends` CUDA extension segfaults on any GPU call (`inv`, `log`, `exp`, `mul`, etc.) on PyTorch nightly + CUDA 12.8 + sm_120 (Blackwell RTX 5060 Ti) + Windows. CPU ops work. `cuda_corr` GPU ops work. Only `lietorch_backends` GPU ops crash.

**Fixes attempted (all failed):**
1. Removed `EIGEN_RUNTIME_NO_MALLOC` from `common.h` — not the cause
2. Added `--expt-relaxed-constexpr` to nvcc flags — not the cause
3. Replaced all `X.data_ptr<scalar_t>()` with `static_cast<scalar_t*>(X.data_ptr())` (62 sites) — not the cause

**Reproducer:** `python scripts/test_lietorch_gpu.py` → exit 139 (SIGSEGV) on first GPU call

**Current DPVO state (do NOT redo setup):**
- ✅ Cloned to `external/DPVO/` with submodules
- ✅ Eigen 3.4.0 extracted to `external/DPVO/thirdparty/eigen-3.4.0/`
- ✅ Python deps installed: `numba einops pypose kornia evo yacs`
- ✅ CUDA extensions built (all 3 compile successfully)
- ✅ Weights downloaded: `external/DPVO/dpvo.pth`
- ✅ `lietorch_gpu.cu` patched: `X.type()` → `X.scalar_type()` (19 sites), `data_ptr<scalar_t>()` → `static_cast<scalar_t*>(data_ptr())` (62 sites)
- ❌ GPU ops crash at runtime — platform bug, not fixable without upstream lietorch changes

**Paper note:** Document as "DPVO not runnable on Blackwell (sm_120) with PyTorch nightly — known upstream issue in lietorch GPU dispatch."

**To unblock DROID-SLAM, LEAP-VO, DPV-SLAM++ (but NOT DPVO):**
1. Install CUDA Toolkit 12.8 from developer.nvidia.com/cuda-12-8-0-download-archive
2. These models use a different Lie group implementation and may not have the same crash.

**MASt3R-SLAM additional blocker:** also requires Python 3.11 (we're on 3.13).

### NEXT — ORB-SLAM3 via Docker (Model 7, promoted)

ORB-SLAM3 is a mandatory classical baseline for the paper. It's pure C++ with no GPU requirement — runs CPU-only in Docker. Docker Desktop is installed but needs to be started.

**Why ORB-SLAM3 now:**
- No nvcc required
- CPU-only mono mode is sufficient
- Critical for the paper: learning VO vs classical SLAM comparison
- Docker Desktop already installed (just needs to be launched)

**Setup plan:**
```bash
# 1. Start Docker Desktop (user action — launch from Start Menu)
# 2. Pull an ORB-SLAM3 image (CPU-only, headless)
docker pull ghcr.io/urbste/orb_slam3:latest   # or build from UZ-SLAMLab/ORB_SLAM3 Dockerfile
# 3. Mount data and run mono mode
docker run --rm \
  -v "D:/Operation Younas/4 dinoVo/UW-VO-Bench/data:/data" \
  -v "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results:/results" \
  orb_slam3 \
  ./Examples/Monocular/mono_euroc Vocabulary/ORBvoc.txt \
  /configs/mclab_mono.yaml /data/ntnu/mclab_1/images/ /data/ntnu/mclab_1/timestamps.txt
```

**Pending tasks:**
- Start Docker Desktop
- Find/build working ORB-SLAM3 Docker image
- Write MCLab YAML config (intrinsics + ORB params)
- Write `scripts/run_orbslam3_mclab.py` wrapper
- Full run on mclab_1+2 → exp_008
- Run on TartanAir ocean → exp_009

### Pending after ORB-SLAM3 (all blocked on nvcc unless toolkit installed)
- DPVO (Model 2) — resume after nvcc installed
- DROID-SLAM (Model 3) — same
- LEAP-VO (Model 4) — same
- DPV-SLAM++ (Model 5) — same
- MASt3R-SLAM (Model 6) — same + needs Py3.11
- Stage 4: Agentic adaptive selection across all methods

---

## Start Command (for new Claude sessions)

"UW-VO-Bench project in `D:\Operation Younas\4 dinoVo\UW-VO-Bench\`.
GitHub: https://github.com/Malash99/UW-VO-Bench (last commit: `43951ba`).

Stage 1+2+3 done. Stage 2 leader: **Semi-UIR (exp_007d, mean ATE 2.22m)** beats classical CLAHE (2.38m).
TartanVO is the only VO model tested so far across all enhancements.

**DPVO and all custom-CUDA models are ON HOLD** — nvcc (CUDA Toolkit) not installed. Install CUDA Toolkit 12.8 to unblock them all at once (see "ON HOLD" section).

**Next model: ORB-SLAM3 (classical baseline) via Docker.**
Read CLAUDE.md "NEXT — ORB-SLAM3 via Docker" section for setup plan.
Step 1: start Docker Desktop (launch from Start Menu), then proceed with Docker pull + MCLab config.

Results tracked in `results/experiment_log.json` (15 entries).
View: `python scripts/show_results.py --table`."
