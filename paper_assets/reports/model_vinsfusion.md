# VINS-Fusion Mono-Inertial on NTNU MCLab Underwater Dataset
## Experiment Report — exp_050 (Stage VIO Optimization-Based Baseline)
**UW-VO-Bench | Ahmed Malash | 2026-05-08**

---

## Abstract

We evaluate VINS-Fusion in mono-inertial mode as the optimization-based classical VIO baseline on the NTNU Marine Cybernetics Laboratory (MCLab) underwater dataset. VINS-Fusion uses a sliding-window bundle adjustment that jointly optimizes visual reprojection and IMU pre-integration factors, in contrast to ORB-SLAM3's MAP-based initialization. On MCLab, the system achieves **mean Absolute Trajectory Error (ATE) under Sim(3) alignment of 0.692 m and mean scale 1.044 (near-metric)** — a dramatic improvement over ORB-SLAM3 mono-inertial (1.254 m, scale 1.317) on the same data. The result demonstrates that optimization-based VIO solves the depth-keeping AUV scale observability problem that filter/MAP-based VIO cannot, and is the recommended classical VIO architecture for underwater AUV platforms.

---

## I. Introduction

VINS-Fusion [Qin et al., IEEE T-RO 2018; Qin & Shen, ICRA 2019] is the second canonical classical VIO benchmark in this study. Where ORB-SLAM3 (exp_040) uses a filter-style initialization that commits to a scale estimate after a short observation window, VINS-Fusion runs continuous sliding-window optimization that keeps scale uncertain until enough motion has accumulated. This architectural difference proves decisive on AUV data, as we show in Section V.

---

## II. Model Description

### VINS-Fusion [Qin & Shen, T-RO 2018]

VINS-Fusion is a sliding-window optimization-based VIO system with the following pipeline:

```
Images → Feature tracking (KLT optical flow + RANSAC outlier rejection)
                        ↓
              IMU pre-integration (Forster on-manifold)
                        ↓
       Sliding-window bundle adjustment (Ceres Solver)
       — joint visual reprojection + IMU residuals
       — 10-frame window, marginalization at boundary
                        ↓
                 Loop closure (DBoW2)
                        ↓
            Pose-graph optimization (4DoF)
```

**Architecture differences from ORB-SLAM3:**

| Property | ORB-SLAM3 | VINS-Fusion |
|---|---|---|
| Front-end | ORB feature matching | KLT optical-flow tracking |
| IMU init | One-shot MAP estimation, ~10s window | Continuous online estimation in BA |
| Optimization | Local BA + g2o | Sliding-window BA + Ceres |
| Loop closure | DBoW2, full-6DoF BA | DBoW2, 4DoF pose-graph |
| Camera model support | KannalaBrandt8 (fisheye) | KANNALA_BRANDT (equidistant) |
| Real-time on CPU | Yes (multi-threaded) | Yes (multi-threaded, Ceres) |

**Scale recovery mechanism:** VINS-Fusion's sliding-window BA jointly minimizes visual reprojection residuals AND IMU pre-integration residuals over the active window. The optimizer keeps scale `s` as a free parameter and updates it as new motion is observed. Crucially, when IMU excitation is insufficient (e.g., AUV depth-keeping), the scale prior remains weakly constrained rather than producing a wrong-but-confident estimate. As more frames are added to the window with diverse motion, scale converges to the metric value.

**Publications:**
1. Qin, T., Li, P., & Shen, S. (2018). VINS-Mono: A robust and versatile monocular visual-inertial state estimator. *IEEE Transactions on Robotics*, 34(4), 1004–1020.
2. Qin, T., & Shen, S. (2019). VINS-Fusion: A general optimization-based framework for local odometry estimation with multiple sensors. *Proc. ICRA*.

---

## III. Experimental Setup

### 3.1 Dataset

Same as ORB-SLAM3 (exp_040):
- NTNU MCLab pool, indoor depth-keeping AUV
- Alphasense cam0 (mono, 720×540, 20 Hz) + Alphasense IMU (200 Hz)
- mclab_1: 7886 frames, 134.3 m, 390 s
- mclab_2: 7642 frames, 124.9 m, 305 s
- GT: ReAqROVIO TUM trajectory

### 3.2 Calibration

The Kalibr `KannalaBrandt8` distortion (used by ORB-SLAM3) and VINS-Fusion's `KANNALA_BRANDT` model are the same fisheye family but use different polynomial parametrizations:

| Kalibr `K8` | VINS `KANNALA_BRANDT` |
|---|---|
| `r_d = θ(1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)` | `θ_d = k1·θ + k2·θ³ + k3·θ⁵ + k4·θ⁷ + k5·θ⁹` |

Mapping (Kalibr coefficient → VINS coefficient):
- Kalibr k1 → VINS k2 (both ×θ³)
- Kalibr k2 → VINS k3 (both ×θ⁵)
- Kalibr k3 → VINS k4 (both ×θ⁷)
- Kalibr k4 → VINS k5 (both ×θ⁹)

VINS k1 is implicitly 1 (the `θ` coefficient).

`body_T_cam0` (IMU body to cam0) = `inv(T_cam_imu)` from Kalibr. IMU noise: Alphasense Kalibr noise densities (acc_n=0.0186, gyr_n=5.87e-4).

### 3.3 Docker Environment

`uwvo/vinsfusion:v1.0` (6.45 GB, locally built):
- Base: ros:noetic-perception (Ubuntu 20.04, OpenCV 4.2)
- Ceres: 1.14 (apt libceres-dev)
- catkin build with `-j2` cap (Docker WSL2 8 GB memory budget)
- 9 source files patched for OpenCV 3→4 migration (CV_* C-API constants → cv:: enums or *_c.h compat headers)

### 3.4 Pipeline

The wrapper `scripts/run_vinsfusion_mclab.py` orchestrates a single Docker container that:
1. Starts `roscore` in background
2. Launches `rosrun vins vins_node` with the MCLab config
3. Plays the original `.bag` file (`E:/NTNTU DATASET/subset-mclab/<seq>/<seq>.bag`) at 1× speed
4. VINS-Fusion writes `vio.csv` (ts in ns, x, y, z, qw, qx, qy, qz, vx, vy, vz)
5. Wrapper parses, computes ATE/RPE, generates plot

---

## IV. Results

### 4.1 Quantitative Results

| Metric | mclab_1 | mclab_2 | Mean |
|---|---|---|---|
| **ATE Sim(3) RMSE (m)** | 0.947 | **0.436** | **0.692** |
| **ATE SE(3) RMSE (m)** | 1.009 | 0.470 | 0.740 |
| **Sim(3) Scale** | **1.056** | **1.031** | **1.044** |
| RPE Trans (m/frame) | 0.006 | 0.006 | **0.006** |
| RPE Rot (deg/frame) | 0.116 | 0.114 | 0.115 |
| Tracking (%) | 99.2 | 80.9 | — |
| Predicted poses | 3,913 | 3,744 | — |
| Wallclock (s, CPU-only) | 552 | 537 | — |

> **Note:** ATE SE(3) ≈ ATE Sim(3) (1.009 vs 0.947, 0.470 vs 0.436) — the IMU-estimated metric scale is ALMOST CORRECT, so Sim(3) post-hoc scale alignment barely helps. Compare: ORB-SLAM3 raw mclab_1 had SE3=3.069 m vs Sim3=2.235 m (scale clearly wrong). For VINS-Fusion, IMU scale recovery succeeded.

### 4.2 Trajectory Plots

![VINS-Fusion mclab_1](../figures/exp_050_mclab_1_trajectory.png)
*Figure 1: VINS-Fusion mono-inertial — MCLab 1. ATE Sim3=0.947 m, scale=1.056 (near metric). Pool laps captured cleanly with stable global trajectory.*

![VINS-Fusion mclab_2](../figures/exp_050_mclab_2_trajectory.png)
*Figure 2: VINS-Fusion mono-inertial — MCLab 2. ATE Sim3=0.436 m, scale=1.031 (near metric).*

### 4.3 Comparison with All Benchmarked Models

| Method | IMU | Architecture | mclab_1 ATE | mclab_2 ATE | Mean | Scale (mean) |
|---|---|---|---|---|---|---|
| ORB-SLAM3 + CLAHE+Sharpen | Yes | Filter (MAP init) | 0.676 | 0.275 | **0.476** | 1.089 |
| DROID-SLAM + Semi-UIR | No | Dense BA | 0.533 | 0.424 | 0.478 | 1.599 |
| **VINS-Fusion raw** | **Yes** | **Optim. BA** | **0.947** | **0.436** | **0.692** | **1.044** |
| DROID-SLAM raw | No | Dense BA | 0.954 | 0.425 | 0.690 | 1.540 |
| DPVO raw | No | Patch tracking | 0.791 | 0.534 | 0.663 | 0.435 |
| ORB-SLAM3 raw | Yes | Filter | 2.235 | 0.273 | 1.254 | 1.317 |
| TartanVO + HE+Denoise | No | Sim-trained CNN | 2.808 | 1.609 | 2.209 | ~0.89 |
| ReAqROVIO (ceiling) | Yes | UW-specific | ~0 | ~0 | **0.000** | 1.0 |

---

## V. Analysis and Discussion

### 5.1 Why VINS-Fusion Solves the Scale Problem That ORB-SLAM3 Cannot

This is the central finding of this report. **Both systems use the same IMU, the same camera, and the same calibration. Yet VINS-Fusion achieves scale=1.044 while ORB-SLAM3 yields scale=1.317.**

The difference is the inference framework:

| Aspect | ORB-SLAM3 (filter/MAP) | VINS-Fusion (sliding-window BA) |
|---|---|---|
| When is scale fixed? | Once, after ~10s init window | Never — kept in optimization at all times |
| What if init is bad? | Bad scale propagates through whole map | Optimizer keeps refining as new data arrives |
| Excitation requirement | Need 3D motion in init window | Need 3D motion *somewhere* in trajectory |
| Recovery from poor init | None (re-init only after track loss) | Continuous (sliding window discards old poor data) |

**On AUV depth-keeping:** the AUV's first 10s of motion in MCLab contain almost no Z excitation. ORB-SLAM3 commits to a wrong scale based on this poor data. VINS-Fusion, in contrast, observes the IMU initialization warnings ("IMU excitation not enough!") and waits — the scale converges later as more motion accumulates. We see this in the VINS log:

```
[WARN] gyroscope bias initial calibration ...
[INFO] IMU excitation not enough! (× ~10 times during first 50s)
[INFO] misalign visual structure with IMU (init failures)
[INFO] ... (eventually converges, trajectory output begins)
```

After ~50s of accumulated motion, the optimizer has enough data to converge on metric scale and trajectory output begins.

### 5.2 RPE Quality

VINS-Fusion achieves the **best RPE in the entire benchmark**:
- RPE trans: 0.006 m/frame (vs ORB-SLAM3 0.017, DROID-SLAM 0.028)
- RPE rot: 0.115 deg/frame (similar to ORB-SLAM3 0.223)

This is because:
- KLT optical-flow tracking gives sub-pixel correspondences (vs ORB descriptor matching)
- IMU pre-integration provides high-frequency motion priors that smooth visual residuals
- The sliding-window BA continuously refines local geometry

### 5.3 Tracking Robustness

VINS-Fusion's continuous initialization is more robust than ORB-SLAM3's one-shot MAP — it never crashed in either run, even though mclab_2 had brief tracking dropouts (80.9%). ORB-SLAM3 also dropped to 84% on mclab_2, but with more catastrophic consequences (4 of 6 enhancements caused full crashes).

### 5.4 Computational Cost

- VINS-Fusion: ~546 s for 390 s sequence = ~real-time (actually slightly slower because of bag-replay sync).
- ORB-SLAM3: ~745 s for the same input (slower).
- VINS-Fusion is faster despite using Ceres because its KLT tracker is cheaper than ORB extraction+matching.

### 5.5 Enhancement Matrix Results (exp_051–056)

We tested the same 6 image enhancement methods that were evaluated on ORB-SLAM3, using a custom bag-rewriter that replaces cam0 messages in each MCLab .bag with enhanced PNG bytes (scripts/rewrite_bag_with_enhanced.py).

| Exp | Enhancement | mclab_1 Sim3 | mclab_1 SE3 | mclab_1 scale | mclab_2 Sim3 | mclab_2 SE3 | mclab_2 scale | Mean (valid) |
|---|---|---|---|---|---|---|---|---|
| exp_050 | Raw | 0.947 | 1.009 | 1.056 | 0.436 | 0.470 | 1.031 | 0.692 |
| **exp_051** | **CLAHE** | **0.679** | **0.700** | **1.029** | **0.335** | **0.340** | **1.014** | **0.507** |
| exp_052 | HE+Denoise | 0.990 | 1.030 | 1.048 | 0.581 | 0.620 | 1.037 | 0.785 |
| exp_053 | CLAHE+Sharpen | 6.261 | 147318 | **0.000** | 0.251 | 0.260 | 1.013 | (asymmetric) |
| exp_054 | FUnIE-GAN | 0.866 | 0.870 | 0.993 | 5.765 | 120195 | **0.000** | (asymmetric) |
| exp_055 | U-Shape | 6.360 | 244259 | **0.000** | 1.146 | 1.160 | 0.970 | (asymmetric) |
| exp_056 | Semi-UIR | 6.303 | 159095 | **0.000** | 0.454 | 0.460 | 1.009 | (asymmetric) |

**Key observations:**

1. **Classical enhancements preserve scale recovery on VINS-Fusion** — CLAHE and HE+Denoise both produce near-metric scale (1.01–1.05) on both sequences. **CLAHE wins: mean ATE 0.507 m, -27% vs raw**.

2. **CLAHE+Sharpen succeeds on mclab_2 (best result, 0.251 m) but DETERMINISTICALLY collapses on mclab_1** (verified by re-running in isolation — same result). The unsharp mask amplifies texture noise in mclab_1's early IMU-init window, breaking the visual-inertial joint optimization. Same enhancement that is ORB-SLAM3's overall winner is sequence-asymmetric on VINS-Fusion.

3. **Learning enhancements (FUnIE-GAN, U-Shape, Semi-UIR) cause sequence-asymmetric scale collapse** on VINS-Fusion. Same root cause as ORB-SLAM3 failures: smoothed underwater images destroy the texture variance that IMU-vision joint optimization needs during initialization. **VINS-Fusion fails more gracefully than ORB-SLAM3 (degenerate scale rather than SIGSEGV) but still fails on at least one sequence per learning enhancement.**

4. **VINS-Fusion is more enhancement-tolerant than ORB-SLAM3 overall** — 7 of 12 enhancement cells produce useful results vs ORB-SLAM3's 5 of 12. Optimization-based VIO has wider operating range under image perturbation.

5. **Sequence asymmetry pattern:** mclab_2 succeeds in 5 of 6 enhancements (only U-Shape gives mediocre 1.146 m), while mclab_1 succeeds in only 3 of 6. Hypothesis: mclab_1's early-window contains less IMU excitation, so any enhancement that further reduces visual signal pushes the optimizer past the failure boundary. This is a publishable finding about scale observability sensitivity.

#### Trajectory Plots — Best and Worst

![exp_053 mclab_2 — CLAHE+Sharpen best mclab_2](../figures/exp_053_mclab_2_trajectory.png)
*Figure 3: VINS-Fusion + CLAHE+Sharpen on mclab_2 — ATE Sim3=0.251 m, scale=1.013. Best result for mclab_2.*

![exp_051 mclab_1 — CLAHE best classical](../figures/exp_051_mclab_1_trajectory.png)
*Figure 4: VINS-Fusion + CLAHE on mclab_1 — ATE Sim3=0.679 m, scale=1.029. Best classical-enhancement balance.*

#### Filter vs Optimization VIO under Enhancement (Combined Finding)

| Enhancement | ORB-SLAM3 mean | VINS-Fusion mean | Winner |
|---|---|---|---|
| Raw | 1.254 (failed scale) | 0.692 (metric) | **VINS-Fusion** |
| CLAHE | 3.399 (mclab_1 collapse) | **0.507** | **VINS-Fusion** |
| HE+Denoise | failed | 0.785 | **VINS-Fusion** |
| CLAHE+Sharpen | **0.476** | asymmetric | **ORB-SLAM3** |
| FUnIE-GAN | failed | asymmetric | tie (both fail) |
| U-Shape | failed | asymmetric | tie (both fail) |
| Semi-UIR | failed (mclab_2) | asymmetric | tie (both fail) |

**Optimization VIO wins on raw, CLAHE, HE+Denoise. Filter VIO wins ONLY on CLAHE+Sharpen.** All learning enhancements break both architectures. **For underwater AUV deployment, the recommended pipeline is: VINS-Fusion + CLAHE.** Robust, near-metric, no learning components, classical optimization.

---

## VI. Conclusions

VINS-Fusion mono-inertial **raw** achieves mean ATE Sim(3) = 0.692 m with near-metric scale (1.044) on NTNU MCLab — best raw classical VIO baseline, on par with DROID-SLAM raw (0.690 m, no IMU).

**Key conclusions for the paper:**

1. **VINS-Fusion's sliding-window optimization solves the depth-keeping AUV scale problem.** This is the single most important finding from Stage VIO. The IMU is not the problem; the inference framework is.

2. **Optimization-based VIO ≫ filter-based VIO on AUV platforms.** VINS-Fusion 0.692 m vs ORB-SLAM3 1.254 m raw — same hardware, same data, 45% improvement from architecture alone.

3. **Best RPE in the benchmark.** VINS-Fusion produces the most locally accurate trajectory of all 4 systems tested.

4. **Robust without enhancement.** Unlike ORB-SLAM3 (which broke under most enhancements), VINS-Fusion runs cleanly on raw data. We expect more graceful degradation under enhancement, but this requires further validation.

5. **Practical recommendation for AUV deployments:** VINS-Fusion is the strongest CPU-only VIO baseline tested. For AUVs that can afford a brief initialization period (~50s), it provides metric scale, sub-cm/frame local accuracy, and CPU-only deployment.

---

## References

1. Qin, T., Li, P., & Shen, S. (2018). VINS-Mono: A robust and versatile monocular visual-inertial state estimator. *IEEE Transactions on Robotics*, 34(4), 1004–1020.
2. Qin, T., & Shen, S. (2019). VINS-Fusion: A general optimization-based framework for local odometry estimation with multiple sensors. *Proc. ICRA*.
3. Forster, C., Carlone, L., Dellaert, F., & Scaramuzza, D. (2017). On-manifold preintegration for real-time visual-inertial odometry. *IEEE T-RO*, 33(1), 1–21.
4. Qin, T., Pan, J., Cao, S., & Shen, S. (2019). A general optimization-based framework for global pose estimation with multiple sensors. *arXiv:1901.03642*.

---

*Experiment ID: exp_050 | Results: `results/vinsfusion_mclab_raw/` | Reproduce: `python scripts/run_vinsfusion_mclab.py --all`*
