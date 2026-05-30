# UW-VO-Bench — Advisor Presentation

**Date:** 2026-05-14 · **Author:** Ahmed Khaled · **Dataset:** NTNU MCLab Pool (real underwater).

**Sequences (GT path length):** `mclab_1` 7,886 frames / **134.2 m** / 390 s · `mclab_2` 7,642 frames / **124.9 m** / 305 s. 20 Hz capture, 720×540 mono.

**Metrics reported:**
- **ATE RMSE Sim(3)** [m] — absolute trajectory error after Umeyama alignment. Primary.
- **ATE / L** [%] — ATE divided by GT path length, so trajectories of different lengths are comparable. Often called *relative trajectory error*.
- **RPE_t** [m/frame] — relative pose error in translation, per consecutive frame pair.
- **RPE_r** [deg/frame] — relative pose error in rotation.
- **FPS** [Hz] — end-to-end throughput (enhancement + VO/VIO), RTX 5060 Ti. Capture rate is 20 Hz → anything < 20 fps cannot run online.
- **Scale** — Umeyama-recovered scale factor; 1.0 = method got metric scale on its own.

For every method we evaluate **seven variants** on each sequence:

| | Variant | Type |
|---|---|---|
| 1 | Raw (no enhancement) | baseline |
| 2 | CLAHE | classical |
| 3 | HE + Denoise | classical |
| 4 | CLAHE + Sharpen | classical |
| 5 | FUnIE-GAN (Islam 2020) | learning |
| 6 | U-Shape Transformer (Peng 2023) | learning |
| 7 | Semi-UIR (Huang CVPR 2023) | learning |

---

## Part 1 — Visual Odometry (no IMU)

### 1.1 TartanVO (CMU, learning VO, PWC-Net + pose CNN)

| Variant | Exp | m1 ATE | m1 %L | m2 ATE | m2 %L | **Mean ATE** | RPE_t (m/f) | RPE_r (°/f) | Scale | FPS (e2e) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw (UW Kalibr) | exp_003b | 2.855 | 2.13 | 1.590 | 1.27 | **2.222** | 0.0030 | 0.190 | 0.886 | 11.6 |
| CLAHE           | exp_006a | 2.997 | 2.23 | 1.754 | 1.40 | 2.375 | 0.0026 | 0.191 | 0.874 | 14.8 |
| HE+Denoise      | exp_006b | 2.808 | 2.09 | 1.609 | 1.29 | **2.209** | 0.0026 | 0.189 | 0.889 | 17.4 |
| CLAHE+Sharpen   | exp_006c | 3.016 | 2.25 | 1.778 | 1.42 | 2.397 | 0.0026 | 0.190 | 0.871 | 12.8 |
| FUnIE-GAN       | exp_007a | 3.877 | 2.89 | 4.196 | 3.36 | 4.037 | 0.0050 | 0.235 | 0.611 | 11.8 |
| U-Shape         | exp_007c | 3.626 | 2.70 | 2.327 | 1.86 | 2.977 | 0.0033 | 0.195 | 0.825 |  8.3 |
| Semi-UIR        | exp_007d | 3.001 | 2.24 | 1.443 | 1.16 | **2.222** | 0.0026 | 0.190 | 0.894 |  1.65 |

**Takeaway:** TartanVO is stuck near 2.2 m (≈ 1.7 % of trajectory length) — enhancement barely moves the needle. FUnIE-GAN is the only variant that clearly *hurts* (4.0 m, 3.1 %, scale crashes to 0.61). RPE values are very small (≈ 0.003 m/frame, ≈ 0.19°/frame) because per-frame motion is small at 20 Hz; the error is in long-horizon drift, not per-frame motion. **Semi-UIR is the slowest by far (1.65 fps)** — unusable online.

#### Trajectories

| | mclab_1 | mclab_2 |
|---|---|---|
| Raw (exp_003b)        | ![](figures/exp_003b_mclab_1_trajectory.png) | ![](figures/exp_003b_mclab_2_trajectory.png) |
| CLAHE (exp_006a)      | ![](figures/exp_006a_mclab_1_trajectory.png) | ![](figures/exp_006a_mclab_2_trajectory.png) |
| HE+Denoise (exp_006b) | ![](figures/exp_006b_mclab_1_trajectory.png) | ![](figures/exp_006b_mclab_2_trajectory.png) |
| CLAHE+Sharpen (exp_006c) | ![](figures/exp_006c_mclab_1_trajectory.png) | ![](figures/exp_006c_mclab_2_trajectory.png) |
| FUnIE-GAN (exp_007a)  | ![](figures/exp_007a_mclab_1_trajectory.png) | ![](figures/exp_007a_mclab_2_trajectory.png) |
| U-Shape (exp_007c)    | ![](figures/exp_007c_mclab_1_trajectory.png) | ![](figures/exp_007c_mclab_2_trajectory.png) |
| Semi-UIR (exp_007d)   | ![](figures/exp_007d_mclab_1_trajectory.png) | ![](figures/exp_007d_mclab_2_trajectory.png) |

---

### 1.2 DROID-SLAM (Princeton, recurrent BA + dense flow)

| Variant | Exp | m1 ATE | m1 %L | m2 ATE | m2 %L | **Mean ATE** | RPE_t (m/f) | RPE_r (°/f) | Scale | FPS (e2e) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw             | exp_010 | 0.954 | 0.71 | 0.425 | 0.34 | 0.690 | 0.0282 | 1.006 | 1.540 | 24.0 |
| CLAHE           | exp_011 | 0.742 | 0.55 | 0.424 | 0.34 | 0.583 | 0.0279 | 1.015 | 1.528 | 21.0 |
| HE+Denoise      | exp_012 | 1.253 | 0.93 | 0.425 | 0.34 | 0.839 | 0.0277 | 1.010 | 1.389 | 27.6 |
| CLAHE+Sharpen   | exp_013 | 0.820 | 0.61 | 0.424 | 0.34 | 0.622 | 0.0281 | 1.007 | 1.557 | 23.0 |
| FUnIE-GAN       | exp_014 | 0.915 | 0.68 | 0.429 | 0.34 | 0.672 | 0.0275 | 1.007 | 1.449 | 17.6 |
| U-Shape         | exp_015 | 1.893 | 1.41 | 0.430 | 0.34 | 1.161 | 0.0274 | 1.008 | 1.528 |  9.5 |
| **Semi-UIR**    | exp_016 | **0.533** | **0.40** | 0.424 | 0.34 | **0.478** | 0.0270 | 1.005 | 1.599 |  1.7 |

**Takeaway:** DROID-SLAM is the strongest pure-VO. **Semi-UIR drops mclab_1 ATE by 44 %** (0.954 → 0.533 m) → 0.40 % of path length. RPE is essentially flat across variants (~0.027 m/f, ~1.0°/f), so the gain is in *global* drift, not per-frame motion. Scale ≈ 1.5 means raw trajectory is ~50 % too long; Umeyama hides this for the paper but it would matter online. **Three real-time-capable variants:** raw / CLAHE / CLAHE+Sharpen / HE+Denoise (all > 20 fps). Semi-UIR is offline-only (1.7 fps).

#### Trajectories

| | mclab_1 | mclab_2 |
|---|---|---|
| Raw (exp_010)         | ![](figures/exp_010_mclab_1_trajectory.png) | ![](figures/exp_010_mclab_2_trajectory.png) |
| CLAHE (exp_011)       | ![](figures/exp_011_mclab_1_trajectory.png) | ![](figures/exp_011_mclab_2_trajectory.png) |
| HE+Denoise (exp_012)  | ![](figures/exp_012_mclab_1_trajectory.png) | ![](figures/exp_012_mclab_2_trajectory.png) |
| CLAHE+Sharpen (exp_013) | ![](figures/exp_013_mclab_1_trajectory.png) | ![](figures/exp_013_mclab_2_trajectory.png) |
| FUnIE-GAN (exp_014)   | ![](figures/exp_014_mclab_1_trajectory.png) | ![](figures/exp_014_mclab_2_trajectory.png) |
| U-Shape (exp_015)     | ![](figures/exp_015_mclab_1_trajectory.png) | ![](figures/exp_015_mclab_2_trajectory.png) |
| **Semi-UIR (exp_016)** | ![](figures/exp_016_mclab_1_trajectory.png) | ![](figures/exp_016_mclab_2_trajectory.png) |

---

### 1.3 DPVO (Princeton, deep patch VO, NeurIPS 2023)

| Variant | Exp | m1 ATE | m1 %L | m2 ATE | m2 %L | **Mean ATE** | RPE_t (m/f) | RPE_r (°/f) | Scale | FPS (e2e) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw             | exp_020 | 0.791 | 0.59 | 0.534 | 0.43 | 0.663 | 0.0540 | 1.006 | 0.435 | 12.7 |
| CLAHE           | exp_021 | 0.933 | 0.70 | 0.494 | 0.40 | 0.714 | 0.0764 | 1.006 | 0.778 | 10.7 |
| HE+Denoise      | exp_022 | 1.043 | 0.78 | 0.529 | 0.42 | 0.786 | 0.1136 | 1.006 | 0.377 | 11.9 |
| CLAHE+Sharpen   | exp_023 | 0.982 | 0.73 | 0.530 | 0.42 | 0.756 | 0.0360 | 1.006 | 0.999 | 10.9 |
| FUnIE-GAN       | exp_024 | 1.001 | 0.75 | 0.489 | 0.39 | 0.745 | 0.0348 | 1.013 | 1.188 |  9.7 |
| **U-Shape**     | exp_025 | 0.864 | 0.64 | **0.397** | **0.32** | **0.630** | 0.1050 | 1.009 | 0.214 |  6.6 |
| Semi-UIR        | exp_026 | 0.796 | 0.59 | 0.649 | 0.52 | 0.722 | 0.0824 | 1.005 | 0.580 |  1.6 |

**Takeaway:** DPVO is robust — all variants land between 0.32 % and 0.78 % of path length. Best is U-Shape (0.630 m, −5 % vs raw). **RPE_t is 2–4× worse than DROID** (0.036–0.114 vs ~0.028) — DPVO has noisier per-frame motion but DROID's BA cleans it up. Scale is unstable across variants (0.21–1.19) because DPVO has no global BA to anchor it. No DPVO variant exceeds 13 fps end-to-end.

#### Trajectories

| | mclab_1 | mclab_2 |
|---|---|---|
| Raw (exp_020)         | ![](figures/exp_020_mclab_1_trajectory.png) | ![](figures/exp_020_mclab_2_trajectory.png) |
| CLAHE (exp_021)       | ![](figures/exp_021_mclab_1_trajectory.png) | ![](figures/exp_021_mclab_2_trajectory.png) |
| HE+Denoise (exp_022)  | ![](figures/exp_022_mclab_1_trajectory.png) | ![](figures/exp_022_mclab_2_trajectory.png) |
| CLAHE+Sharpen (exp_023) | ![](figures/exp_023_mclab_1_trajectory.png) | ![](figures/exp_023_mclab_2_trajectory.png) |
| FUnIE-GAN (exp_024)   | ![](figures/exp_024_mclab_1_trajectory.png) | ![](figures/exp_024_mclab_2_trajectory.png) |
| **U-Shape (exp_025)** | ![](figures/exp_025_mclab_1_trajectory.png) | ![](figures/exp_025_mclab_2_trajectory.png) |
| Semi-UIR (exp_026)    | ![](figures/exp_026_mclab_1_trajectory.png) | ![](figures/exp_026_mclab_2_trajectory.png) |

---

### 1.4 VO comparison — all three models, all seven variants

![VO enhancement comparison](figures/presentation/vo_enhancement_comparison.png)

**VO best-variant summary**

| Model        | Best variant     | mclab_1 | mclab_2 | Mean ATE | vs Raw |
|---|---|---:|---:|---:|---:|
| DROID-SLAM   | **Semi-UIR**     | 0.533 | 0.424 | **0.478** | −31 % |
| DPVO         | U-Shape          | 0.864 | 0.397 | 0.630 | −5 % |
| TartanVO     | HE+Denoise / Semi-UIR | 2.808 | 1.443–1.609 | 2.21–2.22 | ~0 % |

**Key VO findings**
1. **Architecture > enhancement.** DROID-SLAM raw (0.69 m) beats best-enhanced TartanVO (2.21 m) by a factor of 3.
2. **Enhancement is model-specific.** Semi-UIR is best for DROID, neutral for TartanVO, mediocre for DPVO. There is no universally good UW enhancement.
3. **FUnIE-GAN hurts TartanVO** (3.88 m → 4.04 m) but is neutral for DROID/DPVO. GAN smoothing destroys the fine texture that optical-flow networks rely on.
4. **Scale is never recovered metrically** by any monocular VO on UW imagery (range 0.21–1.60). Umeyama Sim(3) hides this, but it would matter for online deployment.

---

## Part 2 — Visual-Inertial Odometry (camera + IMU)

### 2.1 ORB-SLAM3 mono-inertial (filter-based MAP init + ORB features)

| Variant | Exp | m1 ATE | m1 %L | m2 ATE | m2 %L | **Mean ATE** | RPE_t (m/f) | RPE_r (°/f) | Scale (m1/m2) | FPS | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw             | exp_040 | 2.235 | 1.66 | 0.273 | 0.22 | 1.254 | 0.0174 | 0.223 | 1.51 / 1.12 | 9.0 | non-metric |
| CLAHE           | exp_041 | 6.513 | 4.85 | 0.285 | 0.23 | — | 0.109 | 0.171 | 0.06 / 1.05 | 9.0 | m1 scale collapse |
| HE+Denoise      | exp_042 | 5.747 | 4.28 | 5.446 | 4.36 | — | — | — | 0 / 0 | — | both fail |
| **CLAHE+Sharpen** | exp_043 | **0.676** | **0.50** | **0.275** | **0.22** | **0.476** | 0.0177 | 0.318 | 1.12 / 1.06 | 8.5 | **leader** |
| FUnIE-GAN       | exp_044 | (30 poses) | — | SIGSEGV | — | — | — | — | 0.25 / — | — | track fail |
| U-Shape         | exp_045 | (36 poses) | — | SIGSEGV | — | — | — | — | 0.17 / — | — | track fail |
| Semi-UIR        | exp_046 | 0.833 | 0.62 | 5.455 | 4.37 | 3.144 | 0.300 | 0.198 | 1.10 / 0.01 | 8.0 | m2 collapse |

**Takeaway:** ORB-SLAM3 is the *highest performer* — **0.476 m mean = 0.36 % of path length** with CLAHE+Sharpen — but **catastrophically brittle**: 4 of 6 enhancements break it (SIGSEGV, tracking failure, or scale collapse). Even raw fails on mclab_1 (scale 1.51 ⇒ 1.66 % relative error). RPE_t (0.017 m/f) is comparable to DROID-SLAM but RPE_r is much better (0.32° vs 1.0°/f) — IMU dominates rotation. Throughput ≈ 8–9 fps (CPU-only Docker), below 20 Hz capture rate.

#### Trajectories

| | mclab_1 | mclab_2 |
|---|---|---|
| Raw (exp_040)         | ![](figures/exp_040_mclab_1_trajectory.png) | ![](figures/exp_040_mclab_2_trajectory.png) |
| CLAHE (exp_041)       | ![](figures/exp_041_mclab_1_trajectory.png) | ![](figures/exp_041_mclab_2_trajectory.png) |
| HE+Denoise (exp_042)  | ![](figures/exp_042_mclab_1_trajectory.png) | ![](figures/exp_042_mclab_2_trajectory.png) |
| **CLAHE+Sharpen (exp_043)** | ![](figures/exp_043_mclab_1_trajectory.png) | ![](figures/exp_043_mclab_2_trajectory.png) |
| FUnIE-GAN (exp_044)   | ![](figures/exp_044_mclab_1_trajectory.png) | *SIGSEGV* |
| U-Shape (exp_045)     | ![](figures/exp_045_mclab_1_trajectory.png) | *SIGSEGV* |
| Semi-UIR (exp_046)    | ![](figures/exp_046_mclab_1_trajectory.png) | ![](figures/exp_046_mclab_2_trajectory.png) |

---

### 2.2 VINS-Fusion mono-inertial (optimisation-based sliding-window BA)

| Variant | Exp | m1 ATE | m1 %L | m2 ATE | m2 %L | **Mean ATE** | RPE_t (m/f) | RPE_r (°/f) | Scale (m1/m2) | FPS | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw             | exp_050 | 0.947 | 0.71 | 0.436 | 0.35 | 0.692 | 0.0058 | 0.115 | 1.06 / 1.03 | 7.0 | **near-metric**, best RPE in benchmark |
| **CLAHE**       | exp_051 | 0.679 | 0.51 | 0.335 | 0.27 | **0.507** | 0.0041 | 0.111 | 1.03 / 1.01 | 7.0 | best mean, near-metric both seqs |
| HE+Denoise      | exp_052 | 0.990 | 0.74 | 0.581 | 0.47 | 0.786 | 0.0062 | 0.113 | 1.05 / 1.04 | 7.1 | OK |
| CLAHE+Sharpen   | exp_053 | *missing* | — | 0.251 | **0.20** | — | 0.0040 | 0.110 | — / 1.01 | 7.1 | m2 best, m1 collapse |
| FUnIE-GAN       | exp_054 | 0.866 | 0.65 | 5.765 | 4.62 | — | 79.2 | 5.18 | 0.99 / 0 | 7.0 | m2 scale collapse |
| U-Shape         | exp_055 | 6.360 | 4.74 | 1.146 | 0.92 | — | 122.3 | 4.57 | 0 / 0.97 | 7.0 | m1 scale collapse |
| Semi-UIR        | exp_056 | 6.303 | 4.70 | 0.454 | 0.36 | — | 87.6 | 7.90 | 0 / 1.01 | 7.0 | m1 scale collapse |

**Takeaway:** VINS-Fusion is the **only system that recovers metric scale on this AUV** (scale = 1.02–1.05, raw). Best ATE/L: **CLAHE 0.51 % / 0.27 % on the two sequences**. Best RPE in the whole benchmark (0.004–0.006 m/frame on working cells) — sliding-window BA + IMU gives the tightest per-frame motion estimate. Classical enhancements preserve scale; learning enhancements (FUnIE-GAN / U-Shape / Semi-UIR) cause sequence-asymmetric scale collapse → RPE explodes to ~80–120 m/frame and ~5–8°/frame on the collapsed sequence (these are not real metrics — they are alignment failure indicators). Throughput is fixed at ~7 fps (single-threaded ROS node, image republisher overhead).

#### Trajectories

| | mclab_1 | mclab_2 |
|---|---|---|
| Raw (exp_050)         | ![](figures/exp_050_mclab_1_trajectory.png) | ![](figures/exp_050_mclab_2_trajectory.png) |
| **CLAHE (exp_051)**   | ![](figures/exp_051_mclab_1_trajectory.png) | ![](figures/exp_051_mclab_2_trajectory.png) |
| HE+Denoise (exp_052)  | ![](figures/exp_052_mclab_1_trajectory.png) | ![](figures/exp_052_mclab_2_trajectory.png) |
| CLAHE+Sharpen (exp_053) | *missing* | ![](figures/exp_053_mclab_2_trajectory.png) |
| FUnIE-GAN (exp_054)   | ![](figures/exp_054_mclab_1_trajectory.png) | ![](figures/exp_054_mclab_2_trajectory.png) |
| U-Shape (exp_055)     | ![](figures/exp_055_mclab_1_trajectory.png) | ![](figures/exp_055_mclab_2_trajectory.png) |
| Semi-UIR (exp_056)    | ![](figures/exp_056_mclab_1_trajectory.png) | ![](figures/exp_056_mclab_2_trajectory.png) |

---

### 2.3 VIO comparison — ORB-SLAM3 vs VINS-Fusion

![VIO enhancement comparison](figures/presentation/vio_enhancement_comparison.png)

**Key VIO findings**
1. **Architecture matters more than IMU.** Same hardware, same IMU, same images: VINS-Fusion (sliding-window BA) gives metric scale 1.04; ORB-SLAM3 (MAP filter init) gives 1.51 because IMU scale is *unobservable* under AUV depth-keeping motion (Martinelli 2014: planar motion + no gravity sweep).
2. **Classical enhancements preserve scale; learning enhancements break it.** Every learning enhancement caused at least one sequence collapse on both VIO architectures. GAN-smoothed images do not retain the texture variance that IMU–vision joint optimisation requires.
3. **VINS-Fusion fails more gracefully** (bad scale, no crash) than ORB-SLAM3 (SIGSEGV, tracking lost) → for a deployable UW system, VINS-Fusion + CLAHE is the recommended pipeline.

---

## Part 3 — Cross-method leaderboard (raw vs best enhancement)

![Cross-method leaderboard](figures/presentation/leaderboard.png)

### 3.1 All metrics, best variant per method

| Method                          | Exp     | m1 ATE | m1 %L | m2 ATE | m2 %L | Mean ATE | RPE_t (m/f) | RPE_r (°/f) | Scale | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ORB-SLAM3 + CLAHE+Sharpen**   | exp_043 | 0.676 | 0.50 | 0.275 | 0.22 | **0.476** | 0.018 | 0.318 | 1.09 | 8.5 |
| DROID-SLAM + Semi-UIR           | exp_016 | 0.533 | 0.40 | 0.424 | 0.34 | 0.478 | 0.027 | 1.005 | 1.60 | 1.7 |
| **VINS-Fusion + CLAHE**         | exp_051 | 0.679 | 0.51 | 0.335 | 0.27 | 0.507 | 0.004 | 0.111 | **1.02** | 7.0 |
| DPVO + U-Shape                  | exp_025 | 0.864 | 0.64 | 0.397 | 0.32 | 0.630 | 0.105 | 1.009 | 0.21 | 6.6 |
| DPVO (raw)                      | exp_020 | 0.791 | 0.59 | 0.534 | 0.43 | 0.663 | 0.054 | 1.006 | 0.44 | 12.7 |
| DROID-SLAM (raw)                | exp_010 | 0.954 | 0.71 | 0.425 | 0.34 | 0.690 | 0.028 | 1.006 | 1.54 | 24.0 |
| VINS-Fusion (raw)               | exp_050 | 0.947 | 0.71 | 0.436 | 0.35 | 0.692 | 0.006 | 0.115 | 1.04 | 7.0 |
| ORB-SLAM3 (raw)                 | exp_040 | 2.235 | 1.66 | 0.273 | 0.22 | 1.254 | 0.017 | 0.223 | 1.32 | 9.0 |
| TartanVO + HE+Denoise           | exp_006b| 2.808 | 2.09 | 1.609 | 1.29 | 2.209 | 0.003 | 0.189 | 0.89 | 17.4 |
| TartanVO (raw, UW calib)        | exp_003b| 2.855 | 2.13 | 1.590 | 1.27 | 2.222 | 0.003 | 0.190 | 0.89 | 11.6 |

### 3.2 Runtime / real-time capability

![FPS comparison](figures/presentation/fps_comparison.png)

Capture rate is 20 Hz. Anything below the red line cannot run online without dropping frames.

| Real-time? (≥ 20 fps e2e) | Methods |
|---|---|
| ✅ Yes | DROID-SLAM (raw, CLAHE, HE+Denoise, CLAHE+Sharpen) |
| ⚠ Borderline (10–20 fps) | TartanVO most variants, DROID FUnIE-GAN, DPVO most variants |
| ❌ Offline only (< 10 fps) | DROID U-Shape/Semi-UIR, DPVO U-Shape/Semi-UIR, all ORB-SLAM3, all VINS-Fusion |

Note: ORB-SLAM3 and VINS-Fusion run inside CPU-only ROS Docker containers — GPU not used. A native CPU build or a faster machine would lift them substantially.

---

## Part 4 — Discussion points for advisor

1. **Headline number for the paper:** mean ATE 0.476 m on a 130 m underwater trajectory with a method we did not retrain (ORB-SLAM3 + CLAHE+Sharpen). VINS-Fusion + CLAHE is a close second (0.507 m) **and is the only metric-scale result** — arguably the more useful contribution.
2. **Best learning-VO story:** DROID-SLAM + Semi-UIR (0.478 m). This is the only place where a CVPR-2023 UW-enhancement network meaningfully helps a downstream task.
3. **Reliability vs accuracy trade-off.** ORB-SLAM3 wins peak accuracy but has 4/6 enhancement-induced failures. VINS-Fusion wins reliability and metric scale, with 3/6 sequence collapses (but they are diagnosable, not catastrophic).
4. **Learning enhancements are double-edged.** They help DROID-SLAM, hurt TartanVO, and break both classical VIOs. The mechanism is the same in all three cases: GAN/transformer smoothing reduces high-frequency texture, which classical IMU-vision joint optimisation needs.
5. **Open question for journal:** propose an *adaptive* selection (Stage 4 in the roadmap) that picks `(model, enhancement)` per sequence — preliminary numbers suggest an oracle selector would land at ~0.40 m mean ATE.

---

*All data sourced from `results/experiment_log.json` (60 experiments). Trajectory PNGs in `paper_assets/figures/`. Bar-chart sources in `paper_assets/figures/presentation/`. Plot script: `scripts/make_presentation_plots.py`.*
