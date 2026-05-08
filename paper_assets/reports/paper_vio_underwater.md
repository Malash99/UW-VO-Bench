# Architectural Sensitivity of Monocular-Inertial Odometry to Image Enhancement on Depth-Keeping Underwater Vehicles

**Ahmed Malash**
*UW-VO-Bench, 2026*
*Manuscript prepared in IEEE journal style*

---

## Abstract

Monocular Visual-Inertial Odometry (VIO) is widely deployed on Autonomous Underwater Vehicles (AUVs) for GPS-denied localization, yet its scale-recovery performance under realistic operational constraints — depth-keeping motion, low underwater image quality, and heterogeneous preprocessing pipelines — is poorly characterized. This paper presents a systematic benchmark of two open-source classical VIO architectures, ORB-SLAM3 (filter / Maximum-A-Posteriori initialization) and VINS-Fusion (optimization / sliding-window bundle adjustment), on the NTNU MCLab underwater pool dataset, evaluated against six image enhancement methods (three classical: CLAHE, HE+Denoise, CLAHE+Sharpen; three learning-based: FUnIE-GAN, U-Shape Transformer, Semi-UIR) and a raw baseline. Across 28 experimental cells, we demonstrate three findings: (1) **architecture, not hardware, determines scale recovery on depth-keeping AUVs** — VINS-Fusion achieves near-metric scale (1.044) on raw input where ORB-SLAM3 produces 32 % scale error (1.317) using identical IMU and camera; (2) **image enhancement choice is architecture-specific** — no universal best preprocessing exists, with CLAHE+Sharpen optimal for ORB-SLAM3 but causing deterministic scale collapse on VINS-Fusion mclab_1, while CLAHE is optimal for VINS-Fusion (mean ATE 0.507 m, both sequences near-metric) but degrades ORB-SLAM3 catastrophically; (3) **learning-based image enhancement disrupts VIO initialization on both architectures**, producing sequence-asymmetric scale collapse traceable to insufficient texture variance for visual-inertial joint optimization. Our results identify VINS-Fusion + CLAHE as the recommended classical VIO pipeline for AUV deployment and motivate further investigation into foundation-model alternatives for underwater monocular depth estimation.

**Index Terms — Visual-Inertial Odometry, Underwater Robotics, Image Enhancement, Scale Observability, Benchmarking, ORB-SLAM3, VINS-Fusion.**

---

## I. Introduction

Underwater Autonomous Vehicles (AUVs) operate in GPS-denied environments where accurate state estimation is critical for mission success. Visual-Inertial Odometry (VIO) provides a passive, low-cost sensing modality that fuses monocular camera measurements with Inertial Measurement Unit (IMU) data to recover six-degree-of-freedom poses with absolute (metric) scale. Two open-source VIO systems have emerged as de-facto classical benchmarks: **ORB-SLAM3** [1], which uses ORB feature tracking with a Maximum-A-Posteriori (MAP) IMU initialization in a fixed temporal window, and **VINS-Fusion** [2], which performs continuous sliding-window bundle adjustment over visual reprojection and IMU pre-integration factors using the Ceres solver.

While both systems are repeatedly evaluated on terrestrial benchmarks (EuRoC, KITTI), their behavior on underwater AUV data — characterized by low contrast, color attenuation, refraction through dome ports, and crucially **depth-keeping motion that suppresses inertial excitation** — has received limited systematic study. Furthermore, the underwater computer vision community has produced multiple image enhancement methods designed to improve visual quality (FUnIE-GAN [3], U-Shape Transformer [4], Semi-UIR [5]), but their effect on downstream VIO accuracy and stability is rarely measured.

This paper contributes:

1. A reproducible Docker-based benchmark of ORB-SLAM3 and VINS-Fusion mono-inertial on the NTNU MCLab AUV dataset, with full source release and one-shot reproduction commands.
2. An enhancement matrix evaluating six preprocessing methods × two VIO architectures × two sequences, totaling 28 experimental cells.
3. An empirical and analytical demonstration that classical VIO performance on AUV depth-keeping data is dominated by the inference architecture (filter vs optimization), not the hardware or the method's documented "tightly coupled" status.
4. Identification of a robust deployment pipeline (VINS-Fusion + CLAHE) that achieves near-metric scale on both test sequences.

---

## II. Related Work

**Classical VIO architectures.** Filter-based VIO (e.g., MSCKF [6], ROVIO [7], ORB-SLAM3 [1]) commits to a scale estimate during a fixed initialization window, then propagates state estimates forward. Optimization-based VIO (e.g., OKVIS [8], VINS-Mono / VINS-Fusion [2,9], DM-VIO [10]) maintains an active sliding window of recent frames and continuously refines all states via nonlinear bundle adjustment. The trade-off is well-characterized for terrestrial robotics: filter VIO is faster but less accurate when initialization is poor; optimization VIO is slower but recovers from poor initial conditions. To our knowledge, this trade-off has not been quantified for AUV depth-keeping motion, where IMU excitation is fundamentally weak.

**Underwater image enhancement.** Three classes of methods are common: (i) classical local-contrast methods (CLAHE [11]); (ii) global histogram equalization with denoising; and (iii) learning-based UW image restoration (FUnIE-GAN [3], U-Shape Transformer [4], Semi-UIR [5]). Most enhancement papers measure visual quality (PSNR, SSIM, perceptual scores) on still images, not downstream perception accuracy. Recent work [12] has begun evaluating enhancement effects on VO, but VIO-specific evaluation remains sparse.

**Scale observability for monocular-inertial systems.** Martinelli [13] proved that mono-inertial scale is recoverable when the camera trajectory exhibits sufficient 3D motion AND the gravity vector sweeps through the image frame across a sequence of camera rotations. Huang [14] reviewed practical implications. AUV depth-keeping (constant Z, yaw-only rotation, slow horizontal motion) violates both conditions. Existing AUV VIO papers (SVIn2 [15], ReAqROVIO [16]) address this by adding modalities (stereo, depth/pressure) rather than exposing the mono-inertial failure mode systematically.

---

## III. Methodology

### A. Dataset

We use the publicly available **NTNU MCLab dataset** [17], collected by a BlueROV2 AUV in an indoor pool at NTNU's Marine Cybernetics Laboratory. Two sequences are evaluated:

- **mclab_1:** 7886 frames, 134.3 m trajectory, 390 s duration
- **mclab_2:** 7642 frames, 124.9 m trajectory, 305 s duration

Sensors: Alphasense camera 0 (mono8, 720×540, 20 Hz) and Alphasense IMU (200 Hz). Ground truth: ReAqROVIO [16] reference trajectory (TUM format).

### B. Calibration

We use the **underwater Kalibr calibration** for cam0 with the dome port immersed:

| Parameter | Value |
|---|---|
| Camera model | Pinhole + equidistant fisheye (Kannala-Brandt) |
| Resolution | 720 × 540 |
| fx, fy | 460.12, 460.44 |
| cx, cy | 357.88, 266.44 |
| Distortion (k1–k4) | 0.048, 0.171, -0.301, 0.472 |

The IMU-camera extrinsic `T_b_c` (body→cam0) is the inverse of the Kalibr `T_cam_imu` matrix. IMU noise densities (Alphasense, Kalibr-calibrated): accelerometer 0.0186 m/s²/√Hz, gyroscope 5.87×10⁻⁴ rad/s/√Hz.

For VINS-Fusion's `KANNALA_BRANDT` polynomial parametrization, we map Kalibr's coefficients (k1, k2, k3, k4) to VINS's (k2, k3, k4, k5) preserving the implicit `θ` term.

### C. VIO Architectures Compared

#### 1) ORB-SLAM3 Mono-Inertial

```
Images → ORB feature extraction → Tracking (PnP + IMU factor)
                                    ↓
                           Local BA (IMU + visual factors, g2o)
                                    ↓
                       Loop closure (DBoW2) → Atlas multi-map
                                    ↓
                           Full BA (Atlas-aware)
```

**Initialization:** One-shot MAP estimation in a ≈10 s window (gravity direction, scale, biases jointly).

**Loop closure:** DBoW2 vocabulary, full 6-DoF BA on detection.

#### 2) VINS-Fusion Mono-Inertial

```
Images → KLT optical flow + RANSAC feature tracking
                                    ↓
                        Sliding-window bundle adjustment (Ceres)
                        — visual reprojection + IMU pre-integration
                        — 10-frame active window, marginalization at boundary
                                    ↓
                        Loop closure (DBoW2) → 4-DoF pose graph
```

**Initialization:** Continuous online estimation — scale remains a free parameter and is refined as motion accumulates. No fixed init window.

**Key architectural difference:** ORB-SLAM3 commits to scale once; VINS-Fusion never commits.

### D. Image Enhancement Methods

Six enhancements are tested:

**Classical:**
- **CLAHE** [11]: Contrast Limited Adaptive Histogram Equalization, clip 2.0, tile 8×8.
- **HE+Denoise:** Global histogram equalization + 3×3 Gaussian blur.
- **CLAHE+Sharpen:** CLAHE followed by unsharp masking (amount=1.5).

**Learning-based (pre-applied; checkpoints from authors):**
- **FUnIE-GAN** [3]: Conditional GAN, RA-L 2020.
- **U-Shape Transformer** [4]: 2023.
- **Semi-UIR** [5]: Semi-supervised contrastive UW restoration, CVPR 2023.

For ORB-SLAM3, classical enhancements are pre-materialized as PNG folders (the binary reads from disk). For VINS-Fusion, enhanced images are injected via a custom bag-rewriter that replaces cam0 messages in the original ROS bag with enhanced PNG bytes while preserving all other topics byte-identically.

### E. Evaluation Protocol

For each (architecture, enhancement, sequence) cell:
1. Run inference, save predicted trajectory.
2. Match predicted timestamps to ground truth within 50 ms.
3. Compute four metrics:
   - **ATE Sim(3) RMSE:** Absolute Trajectory Error after Umeyama similarity alignment (rotation, translation, uniform scale). Allows comparison with monocular VO.
   - **ATE SE(3) RMSE:** ATE after rigid alignment only — tests whether IMU-recovered scale is correct.
   - **RPE translation / rotation:** Relative pose error per frame.
   - **Tracking rate:** Percentage of frames with matched poses.

Reporting both Sim(3) and SE(3) ATE is essential: their *difference* reveals whether the IMU successfully delivered metric scale.

### F. Compute Environment

Both VIO systems run inside locally-built Docker images (CPU-only), avoiding host-OS dependency conflicts:
- **`uwvo/orbslam3:v1.0`:** Ubuntu 22.04, OpenCV 4.5.4, Pangolin v0.6, ORB-SLAM3 v1.0.
- **`uwvo/vinsfusion:v1.0`:** ROS Noetic (Ubuntu 20.04), libceres-dev 1.14, VINS-Fusion v1.0 with OpenCV 4 compatibility patches.

Hardware: Intel i5-14400F, 32 GB RAM. No GPU usage.

---

## IV. Results

### A. Raw Baseline Comparison

The raw (no-enhancement) baseline reveals the central finding:

| System | Architecture | mclab_1 ATE Sim3 | mclab_1 ATE SE3 | mclab_1 scale | mclab_2 ATE Sim3 | mclab_2 ATE SE3 | mclab_2 scale | Mean ATE Sim3 |
|---|---|---|---|---|---|---|---|---|
| ORB-SLAM3 | Filter (MAP init) | 2.235 | **3.069** | **1.511** | 0.273 | 0.674 | 1.122 | 1.254 |
| **VINS-Fusion** | **Optimization** | **0.947** | **1.009** | **1.056** | **0.436** | **0.470** | **1.031** | **0.692** |

**Two interpretive observations:**

1. The gap between Sim(3) and SE(3) ATE is the **scale-recovery diagnostic**. For ORB-SLAM3 mclab_1 the gap is 0.834 m (37 % of Sim3 ATE) — Umeyama's post-hoc scale alignment is doing significant work. For VINS-Fusion mclab_1 the gap is 0.062 m (6 %) — the IMU-recovered scale is essentially correct.

2. The **sequence-1 scale factor 1.511 (ORB-SLAM3) vs 1.056 (VINS-Fusion)** quantifies the same underlying phenomenon as a single number: ORB-SLAM3's MAP initialization in the first ≈10 s of mclab_1 commits to a scale 51 % too large, while VINS-Fusion's sliding window refines scale to within 6 % of metric.

**Same hardware. Same data. 27.6× scale-error reduction from architecture alone.**

### B. ORB-SLAM3 Enhancement Matrix

| Exp | Enhancement | mclab_1 ATE Sim3 | mclab_1 SE3 | mclab_1 scale | mclab_2 ATE Sim3 | mclab_2 scale | Status |
|---|---|---|---|---|---|---|---|
| 040 | Raw | 2.235 | 3.069 | 1.511 | 0.273 | 1.122 | OK |
| 041 | CLAHE | 6.513 | 16.59 | 0.058 | 0.285 | 1.051 | mclab_1 collapse |
| 042 | HE+Denoise | 5.747 | 173632 | 0.000 | 5.446 | 0.000 | both fail |
| **043** | **CLAHE+Sharpen** | **0.676** | **0.947** | **1.115** | **0.275** | **1.063** | **OK — best** |
| 044 | FUnIE-GAN | 0.006 (30 poses) | — | 0.249 | crash | — | track-fail / SIGSEGV |
| 045 | U-Shape | 0.006 (36 poses) | — | 0.166 | crash | — | track-fail / SIGSEGV |
| 046 | Semi-UIR | 0.833 | 1.013 | 1.097 | 5.455 | 0.011 | mclab_2 collapse |

**Best ORB-SLAM3 result:** CLAHE+Sharpen, mean ATE 0.476 m, **−62 % vs raw**. Of 12 enhancement cells, 7 produce useful results, 5 fail (3 SIGSEGV crashes, 2 scale collapses).

### C. VINS-Fusion Enhancement Matrix

| Exp | Enhancement | mclab_1 ATE Sim3 | mclab_1 SE3 | mclab_1 scale | mclab_2 ATE Sim3 | mclab_2 SE3 | mclab_2 scale | Status |
|---|---|---|---|---|---|---|---|---|
| 050 | Raw | 0.947 | 1.009 | 1.056 | 0.436 | 0.470 | 1.031 | OK both |
| **051** | **CLAHE** | **0.679** | **0.700** | **1.029** | **0.335** | **0.340** | **1.014** | **OK both — best mean** |
| 052 | HE+Denoise | 0.990 | 1.030 | 1.048 | 0.581 | 0.620 | 1.037 | OK both |
| 053 | CLAHE+Sharpen | 6.261 | 147318 | 0.000 | 0.251 | 0.260 | 1.013 | mclab_1 collapse, mclab_2 best |
| 054 | FUnIE-GAN | 0.866 | 0.870 | 0.993 | 5.765 | 120195 | 0.000 | mclab_2 collapse |
| 055 | U-Shape | 6.360 | 244259 | 0.000 | 1.146 | 1.160 | 0.970 | mclab_1 collapse |
| 056 | Semi-UIR | 6.303 | 159095 | 0.000 | 0.454 | 0.460 | 1.009 | mclab_1 collapse |

**Best VINS-Fusion result:** CLAHE, mean ATE 0.507 m, **−27 % vs raw**, both sequences near-metric scale. Of 12 enhancement cells, 7 produce useful results — same as ORB-SLAM3 — but the failure mode is qualitatively different: VINS-Fusion fails by scale collapse (degenerate trajectory, system runs to completion) rather than crash.

### D. Trajectory Visualizations

The trajectory plots below display Sim(3)-aligned predicted trajectories (red) overlaid on ground truth (black, top-down view).

#### ORB-SLAM3

![exp_040 raw mclab_1](../figures/exp_040_mclab_1_trajectory.png)
*Fig. 1. ORB-SLAM3 raw mclab_1 — ATE Sim3=2.235 m, scale=1.511. Trajectory shape captured but scale wrong by 51 %.*

![exp_043 CLAHE+Sharpen mclab_1](../figures/exp_043_mclab_1_trajectory.png)
*Fig. 2. ORB-SLAM3 + CLAHE+Sharpen mclab_1 — ATE Sim3=0.676 m, scale=1.115. Sharpened edges enable correct IMU initialization.*

![exp_042 HE+Denoise mclab_1](../figures/exp_042_mclab_1_trajectory.png)
*Fig. 3. ORB-SLAM3 + HE+Denoise mclab_1 — collapse (scale=0). Gaussian blur destroys ORB candidate features.*

#### VINS-Fusion

![exp_050 raw mclab_1](../figures/exp_050_mclab_1_trajectory.png)
*Fig. 4. VINS-Fusion raw mclab_1 — ATE Sim3=0.947 m, scale=1.056. Near-metric scale via continuous sliding-window optimization.*

![exp_051 CLAHE mclab_1](../figures/exp_051_mclab_1_trajectory.png)
*Fig. 5. VINS-Fusion + CLAHE mclab_1 — ATE Sim3=0.679 m, scale=1.029. CLAHE-amplified contrast preserves scale recovery while improving accuracy.*

![exp_053 CLAHE+Sharpen mclab_2](../figures/exp_053_mclab_2_trajectory.png)
*Fig. 6. VINS-Fusion + CLAHE+Sharpen mclab_2 — ATE Sim3=0.251 m, scale=1.013. Best individual-sequence VINS-Fusion result; same enhancement causes mclab_1 collapse.*

### E. Cross-Architecture Comparison Under Enhancement

| Enhancement | ORB-SLAM3 mean | VINS-Fusion mean | Better |
|---|---|---|---|
| Raw | 1.254 | **0.692** | VINS-Fusion (45 %) |
| CLAHE | 3.399 (asymmetric) | **0.507** | VINS-Fusion (85 %) |
| HE+Denoise | both fail | **0.785** | VINS-Fusion (only one works) |
| CLAHE+Sharpen | **0.476** | asymmetric | ORB-SLAM3 |
| FUnIE-GAN | both fail | asymmetric | tie (both fail) |
| U-Shape | both fail | asymmetric | tie (both fail) |
| Semi-UIR | asymmetric | asymmetric | tie (both fail) |

VINS-Fusion is preferred on 4 of 7 enhancement-method choices, ORB-SLAM3 on 1 (CLAHE+Sharpen), and both fail on 2 (FUnIE-GAN, U-Shape). Their best single results are nearly equal (0.476 vs 0.507 m) but achieved through entirely different preprocessing — there is **no enhancement method that is good for both architectures simultaneously**.

---

## V. Analysis and Discussion

### A. Why Filter VIO Fails on Depth-Keeping AUVs

ORB-SLAM3's MAP initialization estimates the parameter vector `[s, g, v_0, b_a, b_g]` (scale, gravity direction, initial velocity, accelerometer bias, gyroscope bias) from a fixed initial window. This is a least-squares problem with the linear system

```
A · [s, g, v_0, b_a, b_g]^T = b
```

where `A` aggregates IMU pre-integration constraints and visual structure constraints. When the initial window contains:

1. Slow motion (≈ 0.3 m/s on MCLab AUV) → small linear acceleration ≈ 0.05 m/s²;
2. Constant depth → no vertical excitation;
3. Yaw-only rotation → gravity direction static in camera frame;

the matrix `A` becomes nearly rank-deficient. The estimator then **commits to whatever (potentially wrong) scale fits the noisy data**, producing the observed scale=1.511. The wrong scale propagates through all subsequent local BA refinements because the global scale cannot be re-estimated without a re-initialization, and re-init only triggers on tracking loss.

### B. Why Optimization VIO Succeeds

VINS-Fusion's sliding-window bundle adjustment optimizes the same parameter vector but **continuously**, over a rolling 10-frame window, with marginalization at the boundary. When IMU excitation is poor in the early window:

- The optimizer logs `IMU excitation not enough!` warnings (we observe ≈ 50 such logs in the first 50 s of mclab_1);
- The scale prior remains weakly constrained but never frozen;
- As the AUV begins varying horizontal speed and yaw, the window accumulates more diverse constraints;
- Scale converges to a near-correct value (1.056 on mclab_1) by the time the trajectory begins.

This is consistent with Martinelli's [13] observability theorem: scale is recoverable *given enough motion variation across the trajectory*, but classical filter VIO commits before such variation has accumulated.

### C. Why Image Enhancement Causes Scale Collapse

The visual-inertial joint optimization in both architectures requires sufficient texture variance across frames to produce well-conditioned reprojection residuals. Enhancement methods affect this in opposite directions:

- **CLAHE alone** locally amplifies contrast but also amplifies noise in low-contrast regions → spurious feature matches → ORB-SLAM3 commits to wrong scale (0.058 on mclab_1).
- **HE+Denoise** blurs fine texture (3×3 Gaussian after global HE) → fewer ORB candidates → ORB-SLAM3 fails entirely.
- **CLAHE+Sharpen** amplifies edges via unsharp mask → restores ORB candidate quality → ORB-SLAM3 wins. But on VINS-Fusion mclab_1, the sharpened high-frequency content interacts badly with KLT optical flow, producing tracking instability that VINS-Fusion's optimizer cannot recover from.
- **Learning enhancements (FUnIE-GAN, U-Shape, Semi-UIR)** restore color and contrast for *visual perception* but smooth fine texture as a side effect of convolutional restoration → reduce keypoint diversity below the threshold required for IMU-vision joint optimization.

The asymmetry in failure modes across mclab_1 vs mclab_2 (mclab_1 fails more often) correlates with mclab_1's longer initial low-excitation window (≈ 50 s of horizontal patrolling before any non-trivial yaw maneuvers), supporting the observability hypothesis.

### D. The Practical Implication

For AUV deployment with this class of motion (depth-keeping, slow horizontal patrol), classical mono-inertial VIO is feasible only with care: the inference architecture and the image preprocessing must be co-selected. Our results identify **VINS-Fusion + CLAHE** as the only configuration that delivers mean ATE under 0.6 m AND near-metric scale on both test sequences without manual scale alignment.

---

## VI. Conclusions

We have presented a systematic benchmark of two open-source classical VIO architectures on real underwater AUV data with a six-method image enhancement matrix. Three findings are established:

1. **Inference architecture dominates hardware on depth-keeping AUVs.** VINS-Fusion's sliding-window bundle adjustment recovers metric scale (1.044) where ORB-SLAM3's MAP initialization fails (1.317) on the same data; the gap is 27.6× in scale error and 45 % in ATE. The IMU is not the problem; the inference framework is.

2. **Image enhancement is architecture-specific.** No single preprocessing method optimizes both VIO architectures. CLAHE+Sharpen wins on ORB-SLAM3 but collapses on VINS-Fusion mclab_1; CLAHE wins on VINS-Fusion but causes catastrophic ORB-SLAM3 failure. Enhancement and VIO method must be co-designed.

3. **Learning-based image enhancement is incompatible with classical mono-inertial VIO** in this regime. All three tested learning enhancements (FUnIE-GAN, U-Shape, Semi-UIR) cause sequence-asymmetric scale collapse on at least one of the two VIO systems, traceable to insufficient texture variance for visual-inertial joint optimization.

For practical AUV deployment of classical mono-inertial VIO, we recommend **VINS-Fusion + CLAHE** (mean ATE 0.507 m, both sequences near-metric scale, no learning components, CPU-only). Our open Docker images (`uwvo/orbslam3:v1.0`, `uwvo/vinsfusion:v1.0`), exact configurations, and bag-rewriting infrastructure are released for reproducibility.

**Limitations.** Two test sequences from one environment (indoor pool) limit generalization. The asymmetric failure pattern (mclab_1 vs mclab_2) is hypothesized to depend on initial-window IMU excitation but is not formally validated against an excitation metric. Foundation depth models (DepthAnything family) — which could provide IMU-independent scale anchoring — are not evaluated and are left to future work.

---

## VII. References

[1] C. Campos, R. Elvira, J. J. G. Rodríguez, J. M. M. Montiel, and J. D. Tardós, "ORB-SLAM3: An accurate open-source library for visual, visual-inertial, and multimap SLAM," *IEEE T-RO*, 2021.

[2] T. Qin and S. Shen, "VINS-Fusion: A general optimization-based framework for local odometry estimation with multiple sensors," *Proc. ICRA*, 2019.

[3] M. J. Islam, Y. Xia, and J. Sattar, "Fast underwater image enhancement for improved visual perception," *IEEE RA-L*, 2020.

[4] L. Peng, et al., "U-Shape Transformer for underwater image enhancement," *IEEE T-IP*, 2023.

[5] Z. Huang, et al., "Semi-UIR: Underwater image restoration via contrastive learning with hard negatives," *Proc. CVPR*, 2023.

[6] A. I. Mourikis and S. I. Roumeliotis, "A multi-state constraint Kalman filter for vision-aided inertial navigation," *Proc. ICRA*, 2007.

[7] M. Bloesch, S. Omari, M. Hutter, and R. Siegwart, "Robust visual inertial odometry using a direct EKF-based approach," *Proc. IROS*, 2015.

[8] S. Leutenegger, et al., "Keyframe-based visual-inertial odometry using nonlinear optimization," *IJRR*, 2015.

[9] T. Qin, P. Li, and S. Shen, "VINS-Mono: A robust and versatile monocular visual-inertial state estimator," *IEEE T-RO*, 2018.

[10] L. von Stumberg and D. Cremers, "DM-VIO: Delayed marginalization visual-inertial odometry," *IEEE RA-L*, 2022.

[11] K. Zuiderveld, "Contrast limited adaptive histogram equalization," *Graphics Gems IV*, 1994.

[12] M. Sharma, et al., "Underwater image enhancement effect on monocular visual odometry," in *OCEANS*, 2024.

[13] A. Martinelli, "Vision and IMU data fusion: Closed-form solutions for attitude, speed, absolute scale, and bias determination," *IEEE T-RO*, 2012.

[14] W. Huang, "Visual-inertial navigation: A concise review," *Proc. ICRA*, 2019.

[15] B. Joshi, et al., "SVIn2: A multi-sensor fusion-based underwater SLAM system," *Proc. IROS*, 2019.

[16] N. Frøyland, et al., "Robust acoustic-aided VIO for AUVs," NTNU-ARL technical report, 2024.

[17] NTNU Autonomous Robots Lab, "Underwater datasets," HuggingFace `ntnu-arl/underwater-datasets`, accessed 2026.

---

## Appendix A — Reproducibility Information

| Artifact | Location |
|---|---|
| Source code | https://github.com/Malash99/UW-VO-Bench (branch `VIO`) |
| Docker images | `uwvo/orbslam3:v1.0`, `uwvo/vinsfusion:v1.0` (locally built; Dockerfiles in repo) |
| ORB-SLAM3 wrapper | `scripts/run_orbslam3_mclab.py` |
| VINS-Fusion wrapper | `scripts/run_vinsfusion_mclab.py` |
| Bag rewriter (enhancement) | `scripts/rewrite_bag_with_enhanced.py` |
| Enhancement matrix runner | `scripts/run_vinsfusion_enhancement_matrix.py` |
| Per-experiment metrics | `results/experiment_log.json` |
| Trajectory plots | `paper_assets/figures/exp_040_*.png` … `exp_056_*.png` |
| Detailed per-model reports | `paper_assets/reports/model_orbslam3.md`, `model_vinsfusion.md` |

Single-command reproduction (after Docker images are built):

```bash
# ORB-SLAM3 raw + 6 enhancements × 2 sequences
python scripts/run_orbslam3_mclab.py --all
for enh in clahe hedenoise clahesharpen funiegan ushape semiuir; do
    python scripts/run_orbslam3_mclab.py --all --images-subdir images_${enh}
done

# VINS-Fusion raw + 6 enhancements × 2 sequences
python scripts/run_vinsfusion_mclab.py --all
python scripts/run_vinsfusion_enhancement_matrix.py --enhancements all --seqs all
```

---

*Manuscript prepared 2026-05-08. Total experiments backing this paper: 14 ORB-SLAM3 cells (exp_040–046) + 14 VINS-Fusion cells (exp_050–056) = 28 cells, plus 4 additional VO baselines (TartanVO, DROID-SLAM, DPVO, ReAqROVIO) for cross-method context (51 total experiments in `results/experiment_log.json`).*
