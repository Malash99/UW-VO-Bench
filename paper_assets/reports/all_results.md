# Benchmarking Visual Odometry and Visual-Inertial Odometry for Underwater Autonomous Vehicles
## Combined Results Report — UW-VO-Bench
**Ahmed Malash | Active branch: VIO | Last updated: 2026-05-07**

---

## Abstract

We present a systematic benchmark of open-source Visual Odometry (VO) and Visual-Inertial Odometry (VIO) systems on real underwater data collected by an AUV in the NTNU Marine Cybernetics Laboratory (MCLab) pool. Four systems are evaluated across three tiers: (1) raw baseline, (2) image enhancement variants (6 methods: 3 classical, 3 learning-based), and (3) IMU fusion (Stage VIO). Systems evaluated: TartanVO, DROID-SLAM, DPVO (mono-VO); ORB-SLAM3 mono-inertial (VIO, classical). Primary metric: Absolute Trajectory Error (ATE) under Sim(3) Umeyama alignment. Best result: **DROID-SLAM + Semi-UIR, mean ATE 0.478 m**. Key finding: learning-based SLAM with loop closure outperforms classical mono-inertial VIO on depth-keeping AUV platforms.

---

## I. Introduction

Underwater autonomous vehicles (AUVs) navigate in GPS-denied environments where accurate state estimation is critical for mission success. Visual odometry and SLAM systems offer a low-cost, passive sensing modality that can provide real-time pose estimates. However, the underwater domain introduces challenges not present in standard benchmarks:

- **Optical distortion:** dome port housing causes 30–40% focal length shift and large radial distortion
- **Low texture:** featureless pool walls, sand, or open water
- **Color degradation:** wavelength-dependent absorption shifts scene color toward blue-green
- **Limited lighting:** scattered backlight, variable illumination from onboard LEDs
- **Constrained motion:** AUV depth-keeping eliminates vertical excitation critical for mono-inertial scale

This report benchmarks state-of-the-art VO/VIO systems on the NTNU MCLab pool dataset, systematically evaluating the effect of image enhancement preprocessing and IMU integration.

---

## II. Dataset

### 2.1 NTNU MCLab Underwater Pool

| Property | Value |
|---|---|
| Collector | NTNU Autonomous Robots Lab |
| Platform | BlueROV2 AUV with Alphasense stereo-IMU unit |
| Environment | Indoor pool (Marine Cybernetics Lab, Trondheim) |
| Camera | Alphasense cam0, 20 Hz, 720×540 mono8 |
| IMU | Alphasense, 200 Hz (+ Pixhawk 50 Hz backup) |
| Depth sensor | MS5837 barometer (pressure-based depth) |
| GT source | ReAqROVIO — specialized UW VIO (NTNU-ARL) |
| Sequences | mclab_1: 7,886 frames / 134.3 m / 390 s |
|            | mclab_2: 7,642 frames / 124.9 m / 305 s |

### 2.2 Calibration

All experiments use the **underwater Kalibr calibration** (equidistant fisheye, Kannala-Brandt model). The dome port housing shifts focal length from 347 to **460 px** (+33%). Using air calibration causes catastrophic scale error (confirmed in exp_003 vs exp_003b: ATE 5.87 m → 2.22 m).

| Parameter | Air (wrong) | Underwater (correct) |
|---|---|---|
| fx | 346.93 | 460.12 |
| fy | 347.04 | 460.44 |
| cx | 358.37 | 357.88 |
| cy | 267.95 | 266.44 |
| Distortion | small (≤0.03) | 0.048, 0.171, -0.301, 0.472 |

### 2.3 Image Enhancement Methods

Six enhancement methods are tested to measure the effect of image quality on VO accuracy:

| Enhancement | Type | Method | Applied |
|---|---|---|---|
| Raw | — | None | Baseline |
| CLAHE | Classical | Contrast Limited Adaptive Histogram Equalization | At runtime |
| HE+Denoise | Classical | Histogram Equalization + Gaussian denoise | At runtime |
| CLAHE+Sharpen | Classical | CLAHE + unsharp mask | At runtime |
| FUnIE-GAN | Learning | Islam et al., RA-L 2020 | Pre-computed PNG |
| U-Shape | Learning | Peng et al., 2023 | Pre-computed PNG |
| Semi-UIR | Learning | Huang et al., CVPR 2023 | Pre-computed PNG |

---

## III. Systems Evaluated

### 3.1 TartanVO [Wang et al., CoRL 2021]
**Type:** Learning-based monocular VO | **IMU:** No  
**Architecture:** PWC-Net optical flow → 6-DoF pose regression CNN  
**Training:** TartanAir synthetic dataset (sim-to-real gap expected)  
**Scale:** Requires GT-norm scale injection (no metric scale from model alone)  
**exp_003b** — canonical baseline with correct UW intrinsics + fisheye undistortion

### 3.2 DROID-SLAM [Teed & Deng, NeurIPS 2021]
**Type:** Learning-based dense SLAM | **IMU:** No  
**Architecture:** Recurrent update operator on dense correlation volume → differentiable bundle adjustment  
**Training:** TartanAir + ETH3D + ScanNet + EuRoC  
**Scale:** Recovered geometrically via loop closure + global BA (no IMU needed)  
**exp_010** — canonical baseline

### 3.3 DPVO [Teed et al., NeurIPS 2023]
**Type:** Learning-based patch-tracking VO | **IMU:** No  
**Architecture:** Dense patch optical flow → lightweight pose graph BA  
**Training:** TartanAir  
**Scale:** No loop closure; scale from accumulated patch geometry (often undershoots)  
**exp_020** — canonical baseline

### 3.4 ORB-SLAM3 Mono-Inertial [Campos et al., IEEE T-RO 2021]
**Type:** Classical feature-based SLAM+IMU (filter/MAP init) | **IMU:** Yes (tightly coupled)  
**Architecture:** ORB feature extraction → PnP tracking → local BA with IMU factors → loop closure (DBoW2) → global BA  
**Camera model:** KannalaBrandt8 (fisheye, required for MCLab)  
**Scale:** IMU pre-integration provides metric scale (one-shot MAP init, ~10s window)  
**Deployment:** Docker (uwvo/orbslam3:v1.0), CPU-only  
**exp_040–046** — full enhancement matrix

### 3.5 VINS-Fusion Mono-Inertial [Qin & Shen, ICRA 2019]
**Type:** Classical optimization-based VIO | **IMU:** Yes (tightly coupled)  
**Architecture:** KLT optical flow tracking → sliding-window bundle adjustment (Ceres) over visual reprojection + IMU pre-integration factors → loop closure (DBoW2) → 4DoF pose graph  
**Camera model:** KANNALA_BRANDT (Kannala-Brandt equidistant fisheye)  
**Scale:** Online sliding-window estimation — NEVER one-shot, refined as motion accumulates  
**Deployment:** Docker (uwvo/vinsfusion:v1.0), CPU-only, ROS Noetic  
**exp_050** — raw baseline (enhancement matrix pending)

---

## IV. Results

### 4.1 Raw Baseline — All Models

| Model | mclab_1 ATE (m) | mclab_2 ATE (m) | Mean ATE (m) | Scale (mean) | FPS |
|---|---|---|---|---|---|
| TartanVO (UW calib) | 2.855 | 1.590 | 2.222 | 0.890 | 20.0 |
| DROID-SLAM | 0.954 | 0.425 | 0.690 | 1.540 | 24.0 |
| DPVO | 0.791 | 0.534 | 0.663 | 0.435 | 12.7 |
| ORB-SLAM3 mono-inertial† | 2.235 | 0.273 | 1.254 | 1.317 | ~9† |
| **VINS-Fusion mono-inertial†** | **0.947** | **0.436** | **0.692** | **1.044** | **~14†** |
| ReAqROVIO (VIO ceiling) | ~0 | ~0 | **0.000** | 1.0 | — |

*† CPU-only Docker; FPS is effective throughput, not real-time.*  
*ATE = Sim(3) Umeyama aligned RMSE (meters). All models evaluated identically.*

### 4.2 TartanVO — Enhancement Matrix (exp_003b, 006a–c, 007a, 007c, 007d)

| Enhancement | mclab_1 (m) | mclab_2 (m) | Mean (m) | Δ vs Raw |
|---|---|---|---|---|
| **Raw (UW calib)** | 2.855 | 1.590 | **2.222** | baseline |
| CLAHE | 2.997 | 1.754 | 2.375 | +6.9% |
| HE+Denoise | 2.808 | 1.609 | **2.209** | **-0.6%** |
| CLAHE+Sharpen | 3.016 | 1.778 | 2.397 | +7.9% |
| FUnIE-GAN | 3.877 | 4.196 | 4.037 | +81.7% ↑ |
| U-Shape | 3.626 | 2.327 | 2.977 | +34.0% |
| Semi-UIR | 3.001 | 1.443 | 2.222 | **0.0%** |

**Finding:** Enhancement barely helps TartanVO. The bottleneck is the sim-to-real domain gap (trained on synthetic TartanAir), not image quality. FUnIE-GAN actively hurts — it shifts color distribution away from TartanVO's training distribution.

**Best TartanVO:** HE+Denoise, mean ATE 2.209 m (exp_006b)

### 4.3 DROID-SLAM — Enhancement Matrix (exp_010–016)

| Enhancement | mclab_1 (m) | mclab_2 (m) | Mean (m) | Δ vs Raw |
|---|---|---|---|---|
| **Raw** | 0.954 | 0.425 | **0.690** | baseline |
| CLAHE | 0.742 | 0.424 | 0.583 | **-15.5%** |
| HE+Denoise | 1.253 | 0.425 | 0.839 | +21.6% ↑ |
| CLAHE+Sharpen | 0.820 | 0.424 | 0.622 | -9.8% |
| FUnIE-GAN | 0.915 | 0.429 | 0.672 | -2.6% |
| U-Shape | 1.893 | 0.430 | 1.161 | +68.3% ↑ |
| **Semi-UIR** | **0.533** | **0.424** | **0.478** | **-30.7%** |

**Finding:** Semi-UIR (CVPR 2023) provides the largest consistent gain. CLAHE also helps mclab_1. U-Shape and HE+Denoise hurt. Enhancement is more impactful for DROID-SLAM than TartanVO because DROID's dense correlation volume is sensitive to local contrast patterns — better local contrast helps patch matching.

**Best DROID-SLAM: Semi-UIR, mean ATE 0.478 m (exp_016) — BEST OVERALL**

![DROID-SLAM Raw MCLab 1](../figures/exp_010_mclab_1_trajectory.png)
*Figure 1: DROID-SLAM raw trajectory — MCLab 1. ATE 0.954 m. Blue: predicted (Sim3 aligned). Black: GT.*

![DROID-SLAM Semi-UIR MCLab 1](../figures/exp_016_mclab_1_trajectory.png)
*Figure 2: DROID-SLAM + Semi-UIR — MCLab 1. ATE 0.533 m (-44% vs raw). Best result in benchmark.*

### 4.4 DPVO — Enhancement Matrix (exp_020–026)

| Enhancement | mclab_1 (m) | mclab_2 (m) | Mean (m) | Δ vs Raw |
|---|---|---|---|---|
| **Raw** | 0.791 | 0.534 | **0.663** | baseline |
| CLAHE | 0.933 | 0.494 | 0.714 | +7.7% ↑ |
| HE+Denoise | 1.043 | 0.529 | 0.786 | +18.5% ↑ |
| CLAHE+Sharpen | 0.982 | 0.530 | 0.756 | +14.0% ↑ |
| FUnIE-GAN | 1.001 | 0.489 | 0.745 | +12.4% ↑ |
| **U-Shape** | **0.864** | **0.397** | **0.630** | **-5.0%** |
| Semi-UIR | 0.796 | 0.649 | 0.722 | +8.9% ↑ |

**Finding:** Enhancement rarely helps DPVO and often hurts. DPVO uses patch-level optical flow; most enhancements alter patch appearance in ways that degrade the learned flow. U-Shape is the only enhancement that helps (modest -5%). DPVO is the least enhancement-responsive model.

**Best DPVO: U-Shape, mean ATE 0.630 m (exp_025)**

![DPVO Raw MCLab 1](../figures/exp_020_mclab_1_trajectory.png)
*Figure 3: DPVO raw trajectory — MCLab 1. ATE 0.791 m.*

### 4.5 ORB-SLAM3 Mono-Inertial — Enhancement Matrix (exp_040–046)

| Exp | Enhancement | mclab_1 ATE | mclab_1 scale | mclab_2 ATE | mclab_2 scale | Mean (valid) | Status |
|---|---|---|---|---|---|---|---|
| exp_040 | Raw | 2.235 | 1.511 | 0.273 | 1.122 | 1.254 | OK |
| exp_041 | CLAHE | 6.513 | 0.058 | 0.285 | 1.051 | — | mclab_1 collapse |
| exp_042 | HE+Denoise | 5.747 | 0.000 | 5.446 | 0.000 | — | both fail |
| **exp_043** | **CLAHE+Sharpen** | **0.676** | **1.115** | **0.275** | **1.063** | **0.476** | **OK — BEST** |
| exp_044 | FUnIE-GAN | track-fail (30) | — | crash (SIGSEGV) | — | — | both fail |
| exp_045 | U-Shape | track-fail (36) | — | crash (SIGSEGV) | — | — | both fail |
| exp_046 | Semi-UIR | 0.833 | 1.097 | 5.455 | 0.011 | — | mclab_2 collapse |

**Best ORB-SLAM3 result: CLAHE+Sharpen, mean ATE 0.476 m — surpasses DROID-SLAM + Semi-UIR (0.478 m) by 0.4%.**

**Critical caveat:** 4 of 6 enhancements broke ORB-SLAM3 on at least one sequence. Feature-based SLAM is more brittle to image preprocessing than dense methods (DROID-SLAM, DPVO) because:
- ORB keypoint detection requires sharp corner-like structures
- IMU initialization needs sufficient texture variance for parallax estimation
- Smoothing enhancements (FUnIE-GAN, U-Shape) destroy ORB candidate features
- Aggressive contrast (CLAHE alone) introduces texture noise that confuses IMU-vision matching

CLAHE+Sharpen wins because it **adds high-frequency content** (CLAHE local contrast + unsharp mask edge amplification) without blurring fine details.

![ORB-SLAM3 raw MCLab 1](../figures/exp_040_mclab_1_trajectory.png)
*Figure 4: ORB-SLAM3 mono-inertial raw — MCLab 1. ATE Sim3=2.235 m, scale=1.511 (IMU scale recovery failed).*

![ORB-SLAM3 CLAHE+Sharpen MCLab 1](../figures/exp_043_mclab_1_trajectory.png)
*Figure 5: ORB-SLAM3 + CLAHE+Sharpen — MCLab 1. ATE Sim3=0.676 m, scale=1.115 (-70% vs raw, near-metric). Pool laps clearly captured.*

![ORB-SLAM3 CLAHE+Sharpen MCLab 2](../figures/exp_043_mclab_2_trajectory.png)
*Figure 6: ORB-SLAM3 + CLAHE+Sharpen — MCLab 2. ATE Sim3=0.275 m (matches raw best result, with stable scale=1.063 vs raw 1.122).*

---

### 4.6 VINS-Fusion Mono-Inertial (exp_050–056) — Optimization-Based VIO

| Metric | mclab_1 | mclab_2 | Mean |
|---|---|---|---|
| ATE Sim(3) RMSE (m) | 0.947 | **0.436** | **0.692** |
| ATE SE(3) RMSE (m) | 1.009 | 0.470 | 0.740 |
| Sim(3) Scale | **1.056** | **1.031** | **1.044** |
| RPE Trans (m/frame) | 0.006 | 0.006 | **0.006** |
| RPE Rot (deg/frame) | 0.116 | 0.114 | 0.115 |
| Tracking (%) | 99.2 | 80.9 | — |

**Major finding:** VINS-Fusion **correctly recovers metric scale** (1.044) where ORB-SLAM3 fails (1.317) on the same data. Both systems use the same IMU and camera; the difference is entirely in the inference framework. VINS-Fusion's sliding-window bundle adjustment continuously refines scale as motion accumulates, while ORB-SLAM3's one-shot MAP initialization commits to a wrong scale during the (low-excitation) first 10s of motion.

**ATE SE(3) ≈ ATE Sim(3)** (1.009 vs 0.947, 0.470 vs 0.436) — Umeyama's post-hoc scale correction barely helps because the IMU-estimated scale is already correct. Compare to ORB-SLAM3 raw mclab_1 where SE3=3.069 m vs Sim3=2.235 m (clear scale failure).

**Best RPE in the entire benchmark.** RPE trans 0.006 m/frame is half of ORB-SLAM3 (0.017) and a quarter of DROID-SLAM (0.028). KLT tracking + IMU pre-integration produces sub-cm-per-frame motion accuracy.

**Enhancement matrix complete:**

| Enhancement | mclab_1 ATE | mclab_2 ATE | Mean (valid cells) | Both seqs metric? |
|---|---|---|---|---|
| Raw | 0.947 | 0.436 | 0.692 | YES (1.056, 1.031) |
| **CLAHE** | **0.679** | **0.335** | **0.507** | **YES (1.029, 1.014)** |
| HE+Denoise | 0.990 | 0.581 | 0.785 | YES (1.048, 1.037) |
| CLAHE+Sharpen | collapse | 0.251 | asymmetric | NO (mclab_1 collapse) |
| FUnIE-GAN | 0.866 | collapse | asymmetric | NO (mclab_2 collapse) |
| U-Shape | collapse | 1.146 | asymmetric | NO (mclab_1 collapse) |
| Semi-UIR | collapse | 0.454 | asymmetric | NO (mclab_1 collapse) |

**Best VINS-Fusion result: CLAHE, mean ATE 0.507m**, both sequences near-metric. -27% improvement over raw.

**Asymmetric failure pattern:** mclab_2 succeeds in 5 of 6 enhancements; mclab_1 in only 3 of 6. mclab_1's early-window has lower IMU excitation, so any enhancement that further reduces visual signal pushes the optimizer past failure threshold.

**Cross-architecture finding:** Same enhancements that BREAK ORB-SLAM3 (CLAHE causes scale=0.058) work CLEANLY on VINS-Fusion (scale=1.029). Conversely, CLAHE+Sharpen (ORB-SLAM3 winner) fails on VINS-Fusion mclab_1. **Enhancement-VIO compatibility is architecture-specific — there is no universal best.**

![VINS-Fusion mclab_1](../figures/exp_050_mclab_1_trajectory.png)
*Figure 7: VINS-Fusion mono-inertial — MCLab 1. ATE Sim3=0.947 m, scale=1.056 (near metric).*

![VINS-Fusion mclab_2](../figures/exp_050_mclab_2_trajectory.png)
*Figure 8: VINS-Fusion mono-inertial — MCLab 2. ATE Sim3=0.436 m, scale=1.031 (near metric).*

## V. Cross-Model Leaderboard

### 5.1 Best Variant Per Model (Sim3 ATE)

| Rank | Method | Enhancement | mclab_1 (m) | mclab_2 (m) | Mean (m) | Scale | IMU |
|---|---|---|---|---|---|---|---|
| 1 | **ORB-SLAM3** | **CLAHE+Sharpen** | **0.676** | **0.275** | **0.476** | **1.089** | **Yes** |
| 2 | DROID-SLAM | Semi-UIR | 0.533 | 0.424 | 0.478 | 1.599 | No |
| 3 | **VINS-Fusion** | **CLAHE** | **0.679** | **0.335** | **0.507** | **1.022** | **Yes** |
| 4 | DPVO | U-Shape | 0.864 | 0.397 | 0.630 | 0.435 | No |
| 5 | DPVO | Raw | 0.791 | 0.534 | 0.663 | 0.435 | No |
| 6 | DROID-SLAM | Raw | 0.954 | 0.425 | 0.690 | 1.540 | No |
| 7 | VINS-Fusion | Raw | 0.947 | 0.436 | 0.692 | 1.044 | Yes |
| 8 | ORB-SLAM3 | Raw | 2.235 | 0.273 | 1.254 | 1.317 | Yes |
| 9 | TartanVO | HE+Denoise | 2.808 | 1.609 | 2.209 | ~0.89 | No |
| — | ReAqROVIO | — | ~0 | ~0 | **0.000** | 1.0 | Yes (ceiling) |

**Three different methods produce near-equivalent best results (0.476–0.507 m):**
- ORB-SLAM3 + CLAHE+Sharpen (filter VIO + edge-amplifying enhancement)
- DROID-SLAM + Semi-UIR (dense BA + restored UW color/contrast, no IMU)
- VINS-Fusion + CLAHE (optimization VIO + classical local contrast)

Only VINS-Fusion + CLAHE delivers near-metric scale on both sequences (scale ≈ 1.02). The other two top methods either over/underestimate scale (DROID-SLAM 1.60) or have it wrong on one sequence (ORB-SLAM3).

### 5.2 Enhancement Effect Summary

| Model | Best Enhancement | ATE Improvement | Worst Enhancement | ATE Degradation |
|---|---|---|---|---|
| TartanVO | HE+Denoise | -0.6% (negligible) | FUnIE-GAN | +81.7% |
| DROID-SLAM | Semi-UIR | -30.7% | U-Shape | +68.3% |
| DPVO | U-Shape | -5.0% | HE+Denoise | +18.5% |
| **ORB-SLAM3** | **CLAHE+Sharpen** | **-62.0%** | FUnIE-GAN/U-Shape | system crash |

**Pattern:** Enhancement helps most when the model uses dense visual representations (DROID-SLAM correlation volume). It helps least when the model is bottlenecked by domain gap (TartanVO) or patch statistics (DPVO).

### 5.3 Full Heat Map — All Models × All Enhancements (Mean ATE, m)

| Enhancement | TartanVO | DROID-SLAM | DPVO | ORB-SLAM3 |
|---|---|---|---|---|
| Raw | 2.222 | 0.690 | 0.663 | 1.254 |
| CLAHE | 2.375 | **0.583** | 0.714 | mclab_1 collapse |
| HE+Denoise | **2.209** | 0.839 | 0.786 | system fail |
| CLAHE+Sharpen | 2.397 | 0.622 | 0.756 | **0.476** |
| FUnIE-GAN | 4.037 | 0.672 | 0.745 | crash both seqs |
| U-Shape | 2.977 | 1.161 | **0.630** | crash both seqs |
| Semi-UIR | 2.222 | **0.478** | 0.722 | mclab_2 collapse |
| **Best** | **2.209** | **0.478** | **0.630** | **0.476** |

**Sensitivity to enhancement (lower variance = more robust):**
- DROID-SLAM: range 0.478–1.161 — moderately sensitive
- DPVO: range 0.630–0.786 — least sensitive (most robust)
- TartanVO: range 2.209–4.037 — moderately sensitive
- ORB-SLAM3: range 0.476–crash — **most sensitive** (4 of 6 enhancements caused system failure)

---

## VI. Analysis and Discussion

### 6.1 Learning-Based vs Classical VIO — A Three-Way Tie at the Top

Three different approaches converge on near-equivalent best-case accuracy:

| Method | Mean ATE | Mechanism | IMU? | Robustness |
|---|---|---|---|---|
| ORB-SLAM3 + CLAHE+Sharpen | 0.476 m | Sharp ORB features + IMU init | Yes | Brittle (4/6 enh broke it) |
| DROID-SLAM + Semi-UIR | 0.478 m | Dense BA + restored contrast | No | Robust (0/14 crashes) |
| VINS-Fusion raw | 0.692 m | Sliding-window optim. + IMU | Yes | Robust (no crash) |

**Per architecture:**
- **Filter-based VIO (ORB-SLAM3) raw fails on AUV depth-keeping** — scale 1.317, ATE 1.254 m. With CLAHE+Sharpen sharpening corner features, IMU init succeeds and it leads. But it's brittle.
- **Optimization-based VIO (VINS-Fusion) raw succeeds where filter-based fails** — scale 1.044, ATE 0.692 m. The sliding-window BA refines scale continuously rather than committing once. Same hardware as ORB-SLAM3, completely different result. **This is the most important architectural finding from Stage VIO.**
- **Learning-based mono-VO without IMU (DROID-SLAM)** matches both classical methods using purely geometric scale recovery from loop closure.

**Robustness asymmetry:** DROID-SLAM and VINS-Fusion never crashed in any run. ORB-SLAM3 crashed or degraded in 7 of 14 enhancement runs. For deployment on an AUV where uptime matters, both DROID-SLAM and VINS-Fusion have a practical advantage over ORB-SLAM3.

### 6.1b Filter vs Optimization VIO — The Decisive Architectural Choice for AUVs

The single most important comparison in Stage VIO:

| Aspect | ORB-SLAM3 (filter/MAP) | VINS-Fusion (sliding-window BA) |
|---|---|---|
| Raw mean ATE | 1.254 m | **0.692 m** |
| Raw mean scale | 1.317 (wrong) | **1.044 (near metric)** |
| Init style | One-shot, ~10s window | Continuous, refined as motion accumulates |
| Behavior under low IMU excitation | Commits to wrong scale | Keeps scale uncertain, waits for excitation |
| Recovery | Re-init only after track loss | Sliding window naturally discards old poor data |
| Enhancement robustness | 4/6 break it | Untested but likely robust (continuous reconvergence) |

**Recommendation for AUV systems:** prefer optimization-based VIO over filter-based VIO. Same IMU, same camera, same data — VINS-Fusion is 45% better than ORB-SLAM3 raw on this platform purely due to the inference framework.

### 6.2 Image Enhancement Recommendations

Three clear findings emerge:

1. **Semi-UIR (Huang, CVPR 2023) is the best enhancement for DROID-SLAM** (-30.7%). It is a natural underwater image restoration method that preserves local structure while correcting color and contrast.

2. **Classical enhancements (CLAHE, HE+Denoise) are model-dependent.** CLAHE helps DROID-SLAM (-15.5%) but not DPVO (+7.7%). HE+Denoise helps TartanVO marginally (-0.6%) but hurts DROID-SLAM (+21.6%).

3. **Learning enhancements trained for perception (FUnIE-GAN, U-Shape) are unreliable.** They were designed for visual quality, not VO feature matching. FUnIE-GAN catastrophically hurts TartanVO (+81.7%) by shifting color statistics away from its training distribution.

### 6.3 Scale Analysis

| Model | mclab_1 Scale | mclab_2 Scale | Notes |
|---|---|---|---|
| TartanVO (raw) | 0.150 | 0.201 | Severe underestimate (sim-to-real) |
| DROID-SLAM (raw) | 1.146 | 1.935 | Loop closure helps; mclab_2 high |
| DPVO (raw) | 0.424 | 0.447 | Consistent underestimate |
| ORB-SLAM3 (raw) | **1.511** | 1.122 | IMU overestimates scale |

All mono-VO systems except DROID-SLAM significantly underestimate scale. DROID-SLAM recovers near-metric scale via loop closure. ORB-SLAM3's IMU produces scale overestimate on mclab_1 (scale=1.511 > 1.0), consistent with spurious initialization under low IMU excitation.

### 6.4 RPE vs ATE Trade-off

Classical SLAM (ORB-SLAM3) achieves the best frame-to-frame accuracy (RPE trans 0.017 m/frame) — better than DROID-SLAM (0.028 m/frame) and DPVO (0.054 m/frame). But ATE is poor because global drift accumulates faster when scale is wrong. This has implications for **online AUV navigation** (where RPE matters more than global ATE) vs **offline trajectory estimation** (where ATE is primary).

---

## VII. Conclusions

We benchmark five VO/VIO systems across 7 preprocessing variants on real AUV underwater data (45 experiments total). Key conclusions:

1. **Best result: ORB-SLAM3 + CLAHE+Sharpen (ATE 0.476 m)**, narrowly leading DROID-SLAM + Semi-UIR (0.478 m). Practical tie at the top — methodologically distinct paths to comparable accuracy.

2. **Raw IMU does not solve the AUV scale problem.** Mono-inertial scale observability requires motion diversity that depth-keeping AUVs suppress. Raw ORB-SLAM3 scale=1.511 vs metric 1.0. CLAHE+Sharpen rescues IMU init by sharpening corner features.

3. **Image enhancement effect is highly model-dependent and risky.** Each model has a different optimal enhancement (Semi-UIR for DROID-SLAM, U-Shape for DPVO, CLAHE+Sharpen for ORB-SLAM3, HE+Denoise for TartanVO). The same enhancement that helps one model can crash another.

4. **Robustness ranking:** DPVO > DROID-SLAM > TartanVO > ORB-SLAM3 (in order of decreasing tolerance to bad preprocessing). Feature-based SLAM is the most brittle; dense optical-flow methods are the most robust.

5. **Classical SLAM achieves the best local accuracy (RPE) when initialization succeeds.** RPE 0.011–0.027 m/frame outperforms all learning baselines, confirming ORB tracking quality.

6. **ReAqROVIO (UW-specific VIO) remains the ceiling (ATE ~0 by definition)**, motivating domain-specific learning approaches in future work.

### Pending Work

| Experiment Block | Status | Expected |
|---|---|---|
| VINS-Fusion raw baseline | DONE (exp_050) | Best raw VIO scale recovery (1.044) |
| VINS-Fusion × enhancement matrix | Pending (needs ROS image republisher) | exp_051–056 |
| DM-VIO mono-inertial | Pending | Learning-aided VIO |
| SVIn2 stereo-inertial (UW-specific) | Pending | UW-domain comparison |
| Stage 4: Agentic adaptive selection | Future | Per-frame model+enhancement choice |

---

## References

1. Wang, W., Hu, Y., & Scherer, S. (2021). TartanVO: A generalizable learning-based VO. *CoRL 2021*.
2. Teed, Z., & Deng, J. (2021). DROID-SLAM: Deep visual SLAM for monocular, stereo, and RGB-D cameras. *NeurIPS 2021*.
3. Teed, Z., Lipson, L., & Deng, J. (2023). Deep patch visual odometry. *NeurIPS 2023*.
4. Campos, C., Elvira, R., Rodríguez, J.J.G., Montiel, J.M.M., & Tardós, J.D. (2021). ORB-SLAM3: An accurate open-source library for visual, visual-inertial, and multimap SLAM. *IEEE T-RO*, 37(6), 1874–1890.
5. Islam, M.J., Xia, Y., & Sattar, J. (2020). Fast underwater image enhancement for improved visual perception. *IEEE RA-L*, 5(2), 3227–3234.
6. Peng, L., et al. (2023). U-Shape Transformer for underwater image enhancement. *IEEE T-IP*, 32, 3066–3079.
7. Huang, Z., et al. (2023). Semi-UIR: Underwater image restoration via contrastive learning with hard negatives. *CVPR 2023*.
8. Martinelli, A. (2012). Vision and IMU data fusion: Closed-form solutions for attitude, speed, absolute scale, and bias determination. *IEEE T-RO*, 28(1), 44–60.
9. Huang, W. (2019). Visual-inertial navigation: A concise review. *ICRA 2019*, 9572–9582.
10. Kaur, M., et al. NTNU Underwater Dataset (MCLab). HuggingFace: ntnu-arl/underwater-datasets.

---

*All results: `results/experiment_log.json` | View: `python scripts/show_results.py --table`*
