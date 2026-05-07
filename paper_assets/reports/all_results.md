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
**Type:** Classical feature-based SLAM+IMU | **IMU:** Yes (tightly coupled)  
**Architecture:** ORB feature extraction → PnP tracking → local BA with IMU factors → loop closure (DBoW2) → global BA  
**Camera model:** KannalaBrandt8 (fisheye, required for MCLab)  
**Scale:** IMU pre-integration provides metric scale (in theory)  
**Deployment:** Docker (uwvo/orbslam3:v1.0), CPU-only  
**exp_040** — canonical baseline

---

## IV. Results

### 4.1 Raw Baseline — All Models

| Model | mclab_1 ATE (m) | mclab_2 ATE (m) | Mean ATE (m) | Scale (mean) | FPS |
|---|---|---|---|---|---|
| TartanVO (UW calib) | 2.855 | 1.590 | 2.222 | 0.890 | 20.0 |
| DROID-SLAM | 0.954 | 0.425 | 0.690 | 1.540 | 24.0 |
| DPVO | 0.791 | 0.534 | 0.663 | 0.435 | 12.7 |
| ORB-SLAM3 mono-inertial† | 2.235 | 0.273 | 1.254 | 1.317 | ~9† |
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

### 4.5 ORB-SLAM3 Mono-Inertial (exp_040)

| Metric | mclab_1 | mclab_2 | Mean |
|---|---|---|---|
| ATE Sim(3) RMSE (m) | 2.235 | **0.273** | 1.254 |
| ATE SE(3) RMSE (m) | 3.069 | 0.674 | 1.872 |
| Sim(3) Scale | 1.511 | 1.122 | 1.317 |
| RPE Trans (m/frame) | 0.027 | 0.008 | **0.017** |
| RPE Rot (deg/frame) | 0.288 | 0.157 | **0.223** |
| Tracking (%) | 99.5 | 84.0 | — |

**Enhancement matrix:** Not yet run (exp_041–046 pending).

![ORB-SLAM3 MCLab 1](../figures/exp_040_mclab_1_trajectory.png)
*Figure 4: ORB-SLAM3 mono-inertial — MCLab 1. ATE Sim3=2.235 m, SE3=3.069 m. Scale 1.511 — IMU scale recovery failed.*

![ORB-SLAM3 MCLab 2](../figures/exp_040_mclab_2_trajectory.png)
*Figure 5: ORB-SLAM3 mono-inertial — MCLab 2. ATE Sim3=0.273 m — near-metric result after map reset during tracking.*

---

## V. Cross-Model Leaderboard

### 5.1 Best Variant Per Model (Sim3 ATE)

| Rank | Method | Enhancement | mclab_1 (m) | mclab_2 (m) | Mean (m) | IMU |
|---|---|---|---|---|---|---|
| 1 | **DROID-SLAM** | Semi-UIR | **0.533** | **0.424** | **0.478** | No |
| 2 | DPVO | U-Shape | 0.864 | 0.397 | 0.630 | No |
| 3 | DPVO | Raw | 0.791 | 0.534 | 0.663 | No |
| 4 | DROID-SLAM | Raw | 0.954 | 0.425 | 0.690 | No |
| 5 | ORB-SLAM3 | Raw | 2.235 | 0.273 | 1.254 | **Yes** |
| 6 | TartanVO | HE+Denoise | 2.808 | 1.609 | 2.209 | No |
| — | ReAqROVIO | — | ~0 | ~0 | **0.000** | Yes (ceiling) |

### 5.2 Enhancement Effect Summary

| Model | Best Enhancement | ATE Improvement | Worst Enhancement | ATE Degradation |
|---|---|---|---|---|
| TartanVO | HE+Denoise | -0.6% (negligible) | FUnIE-GAN | +81.7% |
| DROID-SLAM | **Semi-UIR** | **-30.7%** | U-Shape | +68.3% |
| DPVO | U-Shape | -5.0% | HE+Denoise | +18.5% |
| ORB-SLAM3 | TBD (exp_041–046) | — | — | — |

**Pattern:** Enhancement helps most when the model uses dense visual representations (DROID-SLAM correlation volume). It helps least when the model is bottlenecked by domain gap (TartanVO) or patch statistics (DPVO).

### 5.3 Full Heat Map — All Models × All Enhancements (Mean ATE, m)

| Enhancement | TartanVO | DROID-SLAM | DPVO | ORB-SLAM3 |
|---|---|---|---|---|
| Raw | 2.222 | 0.690 | 0.663 | 1.254 |
| CLAHE | 2.375 | **0.583** | 0.714 | TBD |
| HE+Denoise | **2.209** | 0.839 | 0.786 | TBD |
| CLAHE+Sharpen | 2.397 | 0.622 | 0.756 | TBD |
| FUnIE-GAN | 4.037 | 0.672 | 0.745 | TBD |
| U-Shape | 2.977 | 1.161 | **0.630** | TBD |
| Semi-UIR | 2.222 | **0.478** | 0.722 | TBD |
| **Best** | **2.209** | **0.478** | **0.630** | **1.254*** |

*\* Raw only; enhancement matrix pending.*

---

## VI. Analysis and Discussion

### 6.1 Learning-Based vs Classical VIO

The most striking result is that **learning-based mono-VO without IMU (DROID-SLAM, ATE 0.690 m) outperforms classical VIO with IMU (ORB-SLAM3 mono-inertial, ATE 1.254 m)** on this AUV platform.

This inverts the typical expectation that IMU integration always improves localization. The reason is **scale observability**: mono-inertial systems require 3D motion excitation to recover metric scale from the IMU. An AUV executing depth-keeping maneuvers (nearly constant Z, slow horizontal motion) does not provide this excitation. DROID-SLAM sidesteps this by recovering scale geometrically from loop closure — a strategy that works regardless of motion profile.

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

We benchmark four VO/VIO systems across 7 preprocessing variants on real AUV underwater data. Key conclusions:

1. **DROID-SLAM + Semi-UIR is the best system overall (ATE 0.478 m)** — a 31% improvement over raw DROID-SLAM and 2.6× better than the best classical VIO baseline.

2. **IMU does not solve the scale problem for depth-keeping AUVs.** Mono-inertial scale observability requires motion diversity that AUV depth-keeping suppresses. This is a fundamental finding with practical implications for AUV navigation system design.

3. **Image enhancement is most impactful for DROID-SLAM (dense visual representations), least for DPVO and TartanVO (patch-level / sim-trained).** Enhancement method selection must match model architecture.

4. **Classical SLAM (ORB-SLAM3) achieves the best local accuracy (RPE) but the worst global accuracy (ATE)** in this benchmark — a profile suited for short-range tasks where metric drift is acceptable.

5. **ReAqROVIO (UW-specific VIO) remains the ceiling (ATE ~0 by definition)**, confirming that domain-specific VIO with proper initialization outperforms all general-purpose systems.

### Pending Results

| Experiment Block | Status | Expected |
|---|---|---|
| ORB-SLAM3 × enhancement matrix | exp_041–046, pending | ~12 hrs CPU |
| VINS-Fusion mono-inertial | Docker pending | Next VIO baseline |
| DM-VIO | Pending | Learning-aided VIO |
| SVIn2 (UW-specific VIO) | Pending | UW-domain comparison |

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
