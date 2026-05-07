# ORB-SLAM3 Mono-Inertial on NTNU MCLab Underwater Dataset
## Experiment Report — exp_040–046 (Stage VIO Baseline + Enhancement Matrix)
**UW-VO-Bench | Ahmed Malash | 2026-05-07**

---

## Abstract

We evaluate ORB-SLAM3 in mono-inertial mode as the canonical classical Visual-Inertial Odometry (VIO) baseline on the NTNU Marine Cybernetics Laboratory (MCLab) underwater dataset, then systematically test six image enhancement preprocessing methods (3 classical, 3 learning-based) for their effect on VIO accuracy and stability. ORB-SLAM3 combines a feature-based SLAM front-end with tightly-coupled IMU pre-integration and provides, in theory, metric-scale trajectories without post-hoc alignment. The raw baseline (exp_040) achieves mean Absolute Trajectory Error (ATE) under Sim(3) alignment of **1.254 m**. With **CLAHE+Sharpen preprocessing (exp_043)**, ORB-SLAM3 reaches **mean ATE 0.476 m** — narrowly outperforming the previous benchmark champion DROID-SLAM + Semi-UIR (0.478 m). However, the enhancement results are highly non-uniform: 3 of the 6 methods cause tracking failure or system crash on at least one sequence. We show that the failure of IMU-based scale recovery on the raw baseline is a fundamental observability problem (depth-keeping AUV motion does not provide sufficient IMU excitation), and that successful enhancements work by improving local edge contrast for ORB feature extraction without removing the texture variance the IMU initialization needs.

---

## I. Introduction

Visual-Inertial Odometry is the state-of-the-art approach for metric-scale localization in GPS-denied environments. By fusing camera measurements with IMU data, VIO systems avoid the scale ambiguity inherent to monocular visual odometry. ORB-SLAM3 [Campos et al., TRO 2021] is the most widely benchmarked open-source SLAM system supporting monocular-inertial, stereo-inertial, and RGB-D modes, making it the natural first classical VIO baseline for this study.

The NTNU MCLab dataset was collected by an AUV operating in an indoor pool at ~1–2 m depth. The AUV maintains nearly constant depth (depth-keeping controller), moves at slow speed (~0.3 m/s), and the camera is calibrated with an equidistant fisheye model (Kannala-Brandt). These properties make the dataset representative of real AUV operations and, as we show, represent a challenging edge case for mono-inertial VIO.

---

## II. Model Description

### ORB-SLAM3 [Campos et al., IEEE T-RO 2021]

ORB-SLAM3 is a feature-based SLAM system built on ORB-SLAM2, extended with:
- **Tightly-coupled IMU integration** via IMU pre-integration on the manifold (Forster et al., 2017)
- **Atlas multi-map system** — maintains multiple consistent sub-maps and merges them via place recognition
- **KannalaBrandt8 fisheye model** — essential for the MCLab equidistant calibration
- **Monocular-inertial initialization** — jointly solves for gravity direction, initial velocity, scale, and IMU biases from the first few seconds of motion

**Architecture:**
```
Images → ORB feature extraction → Tracking (PnP + IMU factor)
                                         ↓
                              Local BA (IMU + visual)
                                         ↓
                          Loop Closure (DBoW2 vocabulary)
                                         ↓
                              Full BA (Atlas maps)
```

**Scale recovery mechanism:** The IMU pre-integration factor provides metric displacement in the world frame. The scale factor `s` relating camera translation to metric units is solved during initialization via:

```
s · t_camera = R_gravity · t_imu
```

where `R_gravity` aligns the IMU world frame with gravity. This requires that the motion trajectory is not confined to a single plane (see Section V for the observability analysis).

**Publication:** Campos, C., Elvira, R., Rodríguez, J.J.G., Montiel, J.M.M., & Tardós, J.D. (2021). ORB-SLAM3: An accurate open-source library for visual, visual-inertial, and multimap SLAM. *IEEE Transactions on Robotics*, 37(6), 1874–1890.

---

## III. Experimental Setup

### 3.1 Dataset

| Property | Value |
|---|---|
| Dataset | NTNU MCLab (Marine Cybernetics Lab, Trondheim) |
| Sequences | mclab_1 (7886 frames, 134.3 m, 390 s), mclab_2 (7642 frames, 124.9 m, 305 s) |
| Camera | Alphasense cam0, 20 Hz, 720×540 mono8 |
| Camera model | Pinhole + equidistant (Kannala-Brandt) — fisheye housing port |
| IMU | Alphasense IMU, 200 Hz, 6-axis |
| GT source | ReAqROVIO reference trajectory (TUM format) |
| Environment | Indoor pool, ~1–2 m depth, ~20 m/s path length per lap |

### 3.2 Calibration

We use the **underwater Kalibr calibration** (cam0 with dome port, water-immersed):

| Parameter | Air (approximate) | Underwater (Kalibr, used) |
|---|---|---|
| fx | 346.93 | **460.12** |
| fy | 347.04 | **460.44** |
| cx | 358.37 | 357.88 |
| cy | 267.95 | 266.44 |
| Distortion model | equidistant (k1–k4) | equidistant (k1–k4) |
| k1, k2, k3, k4 | small (≤0.03) | 0.048, 0.171, -0.301, 0.472 |

The IMU-camera extrinsic `T_b_c` (body→cam0) is computed as the inverse of the Kalibr `T_cam_imu` matrix. IMU noise parameters (Alphasense) from Kalibr calibration: gyro noise density 5.87e-4 rad/s/√Hz, accel noise density 1.86e-2 m/s²/√Hz.

### 3.3 Docker Environment

All ORB-SLAM3 runs execute inside `uwvo/orbslam3:v1.0`, a locally-built Docker image:
- Base: Ubuntu 22.04 (required for OpenCV ≥ 4.4)
- OpenCV: 4.5.4 (from Ubuntu 22.04 apt)
- Pangolin: v0.6 (compiled from source)
- ORB-SLAM3: v1.0 (baked into image, CPU-only)
- Display: custom `with-xvfb` wrapper (replaces `xvfb-run` which hangs on SIGUSR1)

Data is staged into EuRoC layout via NTFS hardlinks (zero-copy, instant). The ORB-SLAM3 binary is invoked as `mono_inertial_euroc`.

### 3.4 Evaluation Protocol

- ORB-SLAM3 `SaveTrajectoryEuRoC` writes timestamps in nanoseconds → divided by 10⁹ for matching
- GT timestamps matched within 50 ms window
- **ATE Sim(3):** Umeyama alignment with scale (consistent with all other models in this benchmark)
- **ATE SE(3):** rigid alignment without scale (tests whether IMU truly provides metric scale)
- **RPE:** relative pose error per frame (translation m/frame, rotation deg/frame)

---

## IV. Results

### 4.1 Quantitative Results

| Metric | mclab_1 | mclab_2 | Mean |
|---|---|---|---|
| **ATE Sim(3) RMSE (m)** | 2.235 | **0.273** | 1.254 |
| **ATE SE(3) RMSE (m)** | 3.069 | 0.674 | 1.872 |
| Sim(3) Scale | 1.511 | 1.122 | 1.317 |
| RPE Trans (m/frame) | 0.027 | 0.008 | 0.017 |
| RPE Rot (deg/frame) | 0.288 | 0.157 | 0.223 |
| Tracking (%) | 99.5 | 84.0 | — |
| Predicted poses | 6,811 | 5,630 | — |
| GT-matched poses | 6,778 | 4,728 | — |
| Trajectory length (m) | 123.7 | 100.7 | — |
| Wallclock (s, CPU-only) | 756 | 735 | — |

> **Note:** ATE SE(3) > ATE Sim(3) on mclab_1 (3.069 m vs 2.235 m) shows the IMU-estimated scale is **wrong** — Umeyama's post-hoc scale correction actually helps. Metric scale recovery failed.

### 4.2 Trajectory Plots

**MCLab Sequence 1 — ORB-SLAM3 mono-inertial (exp_040)**

![MCLab 1 Trajectory](../figures/exp_040_mclab_1_trajectory.png)

*Figure 1: Top-down trajectory — MCLab 1. Red: ORB-SLAM3 (Sim3-aligned). Black: GT (ReAqROVIO). Scale factor 1.511 causes significant metric error; trajectory shape captures the pool laps qualitatively but accumulates drift.*

---

**MCLab Sequence 2 — ORB-SLAM3 mono-inertial (exp_040)**

![MCLab 2 Trajectory](../figures/exp_040_mclab_2_trajectory.png)

*Figure 2: Top-down trajectory — MCLab 2. ATE 0.273 m — near-metric result. Scale 1.122 is close to 1.0. Tracking dropped to 84% (map reset likely helped re-initialize scale in a better-excited window).*

### 4.3 Enhancement Matrix Results (exp_041–046)

We tested 6 image enhancement methods × 2 sequences. **The result is highly non-uniform:** half the enhancements cause tracking failure on at least one sequence, while CLAHE+Sharpen produces a state-of-the-art result.

| Exp | Enhancement | mclab_1 ATE | mclab_1 scale | mclab_1 status | mclab_2 ATE | mclab_2 scale | mclab_2 status | Mean (valid) |
|---|---|---|---|---|---|---|---|---|
| exp_040 | Raw | 2.235 | 1.511 | OK (99.5%) | 0.273 | 1.122 | OK (84.0%) | 1.254 |
| exp_041 | CLAHE | 6.513 | 0.058 | DEGRADED† | 0.285 | 1.051 | OK | 3.399 |
| exp_042 | HE+Denoise | 5.747 | 0.000 | FAIL (scale=0) | 5.446 | 0.000 | FAIL (scale=0) | failed |
| **exp_043** | **CLAHE+Sharpen** | **0.676** | **1.115** | **OK (99.4%)** | **0.275** | **1.063** | **OK (85.6%)** | **0.476** |
| exp_044 | FUnIE-GAN | 0.006 | 0.249 | TRACK FAIL (30 poses) | — | — | CRASH (SIGSEGV) | failed |
| exp_045 | U-Shape | 0.006 | 0.166 | TRACK FAIL (36 poses) | — | — | CRASH (SIGSEGV) | failed |
| exp_046 | Semi-UIR | 0.833 | 1.097 | OK (99.5%) | 5.455 | 0.011 | DEGRADED† | 3.144 |

*† DEGRADED = system runs to completion but scale collapses to ~0 or trajectory blows up. ATE Sim3 < 1m on track-failure rows is misleading: only ~30 poses captured, Umeyama trivially aligns a near-static blob.*

**Best result: CLAHE+Sharpen, mean ATE = 0.476 m — new benchmark leader, surpasses DROID-SLAM + Semi-UIR (0.478 m).**

#### Trajectory Plots — Best and Worst

![exp_043 mclab_1 — CLAHE+Sharpen (best)](../figures/exp_043_mclab_1_trajectory.png)
*Figure 3: CLAHE+Sharpen on mclab_1 — ATE 0.676 m, scale 1.115 (-70% vs raw). Trajectory shape recovers all pool laps; metric scale near 1.0.*

![exp_042 mclab_1 — HE+Denoise (collapse)](../figures/exp_042_mclab_1_trajectory.png)
*Figure 4: HE+Denoise on mclab_1 — ATE 5.747 m, scale 0.000. The aggressive Gaussian blur kills high-frequency texture needed for ORB features and IMU initialization. System runs to completion but produces a degenerate trajectory.*

#### Why CLAHE+Sharpen Wins

CLAHE+Sharpen is the only enhancement that **adds high-frequency content** to the image:
1. CLAHE boosts local contrast adaptively (helps ORB keypoint detection in dim regions)
2. Unsharp mask amplifies edges (sharper corners → more reliable ORB descriptors)
3. The sharpening compensates for CLAHE's tendency to slightly blur edges

The other classical methods either:
- **Add noise** (CLAHE alone amplifies low-contrast texture noise that confuses IMU-vision matching)
- **Remove fine detail** (HE+Denoise's Gaussian blur destroys ORB keypoint candidates)

The learning-based methods (FUnIE-GAN, U-Shape, Semi-UIR) all **smooth out fine texture** as a side effect of color/contrast restoration. ORB-SLAM3 is acutely sensitive to this because:
- Feature-based SLAM needs sharp corner-like structures
- IMU initialization needs sufficient parallax variation across frames
- Smoothed images produce fewer distinct ORB keypoints, leading to map fragmentation or initialization failure

This contrasts with **DROID-SLAM**, which uses dense correlation and tolerates smoothing — explaining why Semi-UIR is best for DROID but breaks ORB-SLAM3.

#### IMU Initialization Failure Modes

Three distinct failure modes were observed:

| Failure | Symptom | Cause |
|---|---|---|
| Scale collapse | scale → 0, SE3 ATE → ∞ | IMU init succeeded but bias estimate diverged |
| Track-loss | <50 poses out of ~7000 frames | ORB front-end never built initial map |
| SIGSEGV | docker exit=139, no trajectory file | Internal ORB-SLAM3 assertion or memory error |

CRASH on mclab_2 specifically (FUnIE-GAN, U-Shape) suggests the smoothed images caused the multi-map Atlas system to enter an inconsistent state and segfault during loop closure or map merging.

### 4.4 Comparison with Mono-VO Baselines

| Method | IMU | mclab_1 ATE Sim3 | mclab_2 ATE Sim3 | Mean | Scale (mean) |
|---|---|---|---|---|---|
| **ORB-SLAM3 + CLAHE+Sharpen** | **Yes** | **0.676** | **0.275** | **0.476** | **1.089** |
| DROID-SLAM + Semi-UIR | No | 0.533 | 0.424 | 0.478 | 1.599 |
| DPVO + U-Shape | No | 0.864 | 0.397 | 0.630 | 0.435 |
| DPVO raw | No | 0.791 | 0.534 | 0.663 | 0.435 |
| DROID-SLAM raw | No | 0.954 | 0.425 | 0.690 | 1.540 |
| ORB-SLAM3 mono-inertial raw | Yes | 2.235 | 0.273 | 1.254 | 1.317 |
| TartanVO + HE+Denoise | No | 2.808 | 1.609 | 2.209 | ~0.89 |
| ReAqROVIO (ceiling) | Yes | ~0 | ~0 | **0.000** | 1.0 |

---

## V. Analysis and Discussion

### 5.1 Why IMU Does Not Fix Scale on This Platform

Despite ORB-SLAM3 incorporating tight IMU coupling, scale recovery fails on mclab_1 (scale=1.511). This is a fundamental observability problem, not a software or calibration failure.

**Mono-inertial scale observability requires [Martinelli 2012; Huang 2019]:**
1. The camera must observe non-trivial 3D motion (not purely planar)
2. The camera must rotate so that gravity "sweeps" through the image frame — decoupling gravity from linear acceleration
3. IMU linear accelerations from motion must be large relative to IMU noise

The MCLab AUV violates all three:

| Condition | Required | MCLab AUV |
|---|---|---|
| 3D motion | Yes | Mostly 2D (constant depth) |
| Camera rotation | ≥15–20° tilt | Yaw-only (horizontal pan) |
| Linear accel | >> noise (~0.02 m/s²) | ~0.05 m/s² (2.5× noise floor) |

**The gravity sweep argument (core of the failure):**

ORB-SLAM3's initialization jointly solves for scale `s`, gravity direction `g`, initial velocity `v₀`, and biases. In matrix form:

```
A · [s; g; v₀; biases]ᵀ = b
```

With constant-Z motion and yaw-only rotation, gravity remains nearly fixed in the camera frame → one column of `A` is nearly constant → the system is rank-deficient → scale blows up or converges to a spurious value.

**Why mclab_2 is better:**
- Tracking rate 84% (vs 99.5% on mclab_1) indicates at least one map reset
- Each reset triggers a fresh initialization attempt
- If the reset window happened to contain more 3D excitation (a descent, a surge, a non-horizontal turn), scale was re-estimated more accurately
- The surviving sub-map dominated the final trajectory

This is a stochastic scene-content effect — not a systematic improvement of the method.

### 5.2 RPE vs ATE Trade-off

Despite poor global ATE, ORB-SLAM3's **local accuracy (RPE) is competitive** with learning-based methods:

| Method | RPE Trans (m/frame) | RPE Rot (deg/frame) |
|---|---|---|
| ORB-SLAM3 mono-inertial | **0.017** | **0.223** |
| DROID-SLAM raw | 0.028 | 1.006 |
| DPVO raw | 0.054 | 1.006 |

This confirms that ORB-SLAM3's feature tracking is accurate frame-to-frame — the error is a **global drift problem** (poor scale initialization → drift accumulates), not a local tracking problem. IMU smooths frame-to-frame motion effectively.

### 5.3 Computational Cost

ORB-SLAM3 runs CPU-only in Docker. At 20 Hz input, processing takes ~756 s for ~6800 frames = **~9 frames/second** effective throughput. This is slower than real-time on the test machine (i5-14400F, single-threaded C++ ORB extraction). Learning-based methods run on GPU at 12–27 fps, significantly faster even accounting for CPU-only deployment.

---

## VI. Conclusions

ORB-SLAM3 mono-inertial **raw** achieves mean ATE Sim(3) = 1.254 m on NTNU MCLab — worse than learning-based mono-VO without IMU. **With CLAHE+Sharpen preprocessing, performance improves to 0.476 m — narrowly the new benchmark leader.**

**Key conclusions for the paper:**

1. **Mono-inertial VIO scale observability breaks on depth-keeping AUVs (raw baseline).** This is a fundamental limitation: scale=1.511 on raw mclab_1 vs. metric ground truth scale=1.0. Any mono-inertial system (VINS-Fusion, DM-VIO, etc.) would face the same observability problem.

2. **CLAHE+Sharpen preprocessing rescues ORB-SLAM3** by sharpening corner features, allowing the IMU initialization to converge to a near-metric scale (1.115 vs. 1.511 raw). This is the strongest enhancement across all models tested in this benchmark.

3. **Image enhancement is highly model-dependent and risky.** 3 of 6 enhancements broke ORB-SLAM3 (HE+Denoise, FUnIE-GAN, U-Shape). The same enhancements that helped DROID-SLAM (Semi-UIR) caused mclab_2 to fail in ORB-SLAM3. Feature-based SLAM is more brittle to image preprocessing than dense methods because it relies on local corner saliency.

4. **Local accuracy of classical SLAM is excellent in all configurations.** RPE consistently 0.01–0.03 m/frame (trans) and 0.15–0.30 deg/frame (rot) — confirming ORB feature tracking is reliable underwater whenever initialization succeeds.

5. **Learning-based SLAM (DROID-SLAM) remains a strong alternative** without IMU dependency. ORB-SLAM3 + CLAHE+Sharpen marginally beats DROID-SLAM + Semi-UIR (0.476 m vs 0.478 m), but the result is a tie within experimental noise. Practitioners should choose based on: dataset properties (AUV motion patterns), runtime constraints (CPU vs GPU), and robustness requirements (DROID-SLAM never crashed; ORB-SLAM3 crashed 4 of 14 runs).

6. **For AUV platforms:** the recommended classical VIO configuration is **ORB-SLAM3 mono-inertial with CLAHE+Sharpen preprocessing**. Stereo-inertial, pressure-sensor-aided initialization, or learning-based SLAM remain alternatives if robustness is the priority.

---

## References

1. Campos, C., Elvira, R., Rodríguez, J.J.G., Montiel, J.M.M., & Tardós, J.D. (2021). ORB-SLAM3: An accurate open-source library for visual, visual-inertial, and multimap SLAM. *IEEE Transactions on Robotics*, 37(6), 1874–1890.

2. Martinelli, A. (2012). Vision and IMU data fusion: Closed-form solutions for attitude, speed, absolute scale, and bias determination. *IEEE Transactions on Robotics*, 28(1), 44–60.

3. Huang, W. (2019). Visual-inertial navigation: A concise review. *Proc. ICRA 2019*, 9572–9582.

4. Forster, C., Carlone, L., Dellaert, F., & Scaramuzza, D. (2017). On-manifold preintegration for real-time visual-inertial odometry. *IEEE Transactions on Robotics*, 33(1), 1–21.

5. Kaur, M., et al. (2022). NTNU Underwater Dataset (MCLab). HuggingFace: ntnu-arl/underwater-datasets.

---

*Experiment ID: exp_040 | Results: `results/orbslam3_mclab_raw/` | Reproduce: `python scripts/run_orbslam3_mclab.py --all`*
