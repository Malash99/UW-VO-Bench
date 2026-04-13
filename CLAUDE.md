# CLAUDE.md — UW-VO-Bench: Underwater Visual Odometry Benchmark

## Project Overview

**Objective:** Systematically benchmark existing open-source Visual Odometry (VO) and Visual-Inertial Odometry (VIO) systems on underwater data. Build toward a journal paper with 4 layers of contribution: raw benchmark → image enhancement → IMU fusion → agentic adaptive selection.

**Target Venue:** IEEE RA-L or Ocean Engineering (journal paper)

**Hardware:** RTX 5060 Ti (16GB VRAM), Intel i5-14400F, Windows 11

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

---

## Model Testing Order

| Priority | Model | Type | GitHub | IMU? | Setup |
|----------|-------|------|--------|------|-------|
| 1 | TartanVO | Learning VO | castacks/tartanvo | No | Easy (Python) |
| 2 | DPVO | Learning VO | princeton-vl/DPVO | No | Easy (Python) |
| 3 | DROID-SLAM | Learning SLAM | princeton-vl/DROID-SLAM | No | Medium |
| 4 | LEAP-VO | Learning VO | wrchen530/leapvo | No | Medium |
| 5 | ORB-SLAM3 | Classical SLAM | UZ-SLAMLab/ORB_SLAM3 | Yes | Hard (C++) |
| 6 | OpenVINS | Classical VIO | rpng/open_vins | Yes | Hard (ROS) |
| 7 | ReAqROVIO | UW-specific VIO | ntnu-arl/reaqrovio | Yes | Hard (ROS) |

---

## Datasets

### TartanAir Ocean (primary, available now)
- **Path:** `D:/Operation Younas/4 dinoVo/Operation-710/data/tartanair/ocean/Easy/`
- **Trajectories:** P000-P013 (12 trajectories, ~1316 frames each)
- **Images:** 640x480 RGB PNG in `image_left/`
- **GT Poses:** `pose_left.txt` — 7 columns: x y z qx qy qz qw (NED frame)
- **Depth:** `depth_left/` (reference only, not used for monocular VO)
- **Intrinsics:** fx=fy=320, cx=320, cy=240 (pinhole, no distortion)

### EuRoC (air baseline control)
- **Path:** `D:/Operation Younas/4 dinoVo/Operation-710/data/euroc/`
- Used to verify models work correctly before testing underwater

### NTNU Underwater (to download later)
- **Source:** HuggingFace ntnu-arl/underwater-datasets
- Real underwater data: pool + fjord, multi-camera + IMU + GT 6-DoF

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
   - `results/<model>/ocean_P000_aligned_poses.txt` — after alignment
   - `results/<model>/ocean_P000_trajectory.png` — 3D + top-down plot

---

## Paper Stages (build incrementally)

### Stage 1: Raw Benchmark (current focus)
- Run all models on TartanAir ocean, no modifications
- Result: comparison table, failure analysis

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
│   ├── tartanvo/
│   ├── DPVO/
│   └── DROID-SLAM/
├── scripts/
│   ├── run_tartanvo.py
│   ├── run_dpvo.py
│   ├── run_droid_slam.py
│   ├── evaluate.py           # Unified evaluation
│   └── compare_models.py     # Cross-model comparison
├── src/
│   ├── datasets/
│   │   └── tartanair_bench.py
│   ├── evaluation/
│   │   └── metrics.py        # ATE, RPE, Umeyama alignment
│   └── utils/
│       └── trajectory.py     # Pose utilities
├── results/                  # Per-model results (gitignored)
└── figures/                  # Paper figures (gitignored)
```

---

## Per-Model Setup Notes

### TartanVO (Model 1)
```bash
cd external
git clone https://github.com/castacks/tartanvo.git
cd tartanvo
# Download pretrained weights
# Model: tartanvo_1914.pkl (~100MB)
```
- Input: consecutive image pairs
- Output: relative pose (6-DoF: tx, ty, tz, rx, ry, rz)
- Uses PWC-Net optical flow + pose regression network
- Trained on TartanAir (perfect for our benchmark)

### DPVO (Model 2)
```bash
cd external
git clone https://github.com/princeton-vl/DPVO.git
cd DPVO
pip install .
./download_models_and_data.sh
```
- Input: image sequence + intrinsics
- Output: full trajectory (absolute poses)
- Deep patch tracking + bundle adjustment
- NeurIPS 2023

### DROID-SLAM (Model 3)
```bash
cd external
git clone https://github.com/princeton-vl/DROID-SLAM.git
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
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
opencv-python>=4.8.0
scipy>=1.10.0
matplotlib>=3.7.0
pyyaml>=6.0
tqdm>=4.65.0

# Per-model dependencies installed as needed
# TartanVO: cupy (for PWC-Net), may need special handling
# DPVO: lietorch, custom CUDA kernels
# DROID-SLAM: lietorch, custom CUDA kernels
```

---

## Communication Protocol

Before setting up each model:
1. State which model we're testing and why it's next
2. Show the setup steps
3. Run on one sequence first (P000) as sanity check
4. If it works, run on all 12 ocean sequences
5. Save results, show summary table
6. Move to next model

---

## Current Status

### Completed:
- [x] Project structure created
- [x] CLAUDE.md written
- [x] paths.yaml configured
- [ ] Core utilities (metrics.py, trajectory.py, dataset loader)
- [ ] TartanVO setup + evaluation
- [ ] DPVO setup + evaluation
- [ ] DROID-SLAM setup + evaluation
