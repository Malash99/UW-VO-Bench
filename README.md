# UW-VO-Bench: Underwater Visual Odometry Benchmark

Systematic evaluation of modern VO and VIO systems on underwater data.
Building toward a journal paper (IEEE RA-L / Ocean Engineering).

**Hardware:** RTX 5060 Ti (16GB VRAM), Intel i5-14400F, Windows 11

---

## Stage 5 report (2026-05-08) — Post-hoc VO+IMU fusion

**Status: DONE.** Full IEEE-formatted report at **[`paper_assets/stage5_imu_fusion.md`](paper_assets/stage5_imu_fusion.md)** with 5 figures in `paper_assets/figures/stage5/`.

**TL;DR.** Two principled IMU-fusion methods (RI-EKF on $\mathrm{SE}_2(3)$, direct IMU scale extraction) **fail structurally** on AUV depth-keeping motion — Martinelli 2014 unobservability. Same root cause as exp_040 ORB-SLAM3 mono-inertial scale failure. Pivoted to **depth-anchored fusion** (barometer-Z replacement) which works for poor-scale VO: TartanVO mclab_1 −47.7%, mclab_2 −26.4%; degrades near-metric DPVO/DROID-SLAM. Gyro yaw correction degrades all VOs.

> Future agents: do NOT re-attempt recursive VO+IMU fusion on this dataset — it is mathematically unobservable (planar motion + no gravity sweep), not a tunable problem. Read the report first.

---

## Models Benchmarked

| Priority | Model | Type | Paper | IMU | Status |
|----------|-------|------|-------|-----|--------|
| 1 | TartanVO | Learning VO | ICRA 2021 | No | **Done** |
| 2 | DPVO | Learning VO | NeurIPS 2023 | No | Pending |
| 3 | DROID-SLAM | Learning SLAM | NeurIPS 2021 | No | Pending |
| 4 | LEAP-VO | Learning VO | CVPR 2024 | No | Pending |
| 5 | ORB-SLAM3 | Classical SLAM | IEEE T-RO 2021 | Optional | Pending |
| 6 | OpenVINS | Classical VIO | ICRA 2020 | Yes | Pending |
| 7 | ReAqROVIO | UW-specific VIO | -- | Yes | Pending |
| 8 | SVIn2 | UW-specific VIO | IJRR 2022 | Yes | Pending |

---

## Datasets

| Dataset | Type | Frames | Resolution | Notes |
|---------|------|--------|------------|-------|
| TartanAir Ocean | Synthetic | 7,757 (12 seqs) | 640x480 | In-domain for TartanVO |
| NTNU Dumbbell | Real underwater | 4,515 matched | 720x540 mono | Very dark, low texture |
| NTNU MCLab | Real underwater pool | 13,836 (2 seqs) | 720x540 mono | Better lit, equidistant lens |
| NTNU Fjord | Real underwater sea | ~118 GB, 6 seqs | -- | Not yet downloaded |

**Camera model (NTNU MCLab):** pinhole + equidistant (Kannala-Brandt fisheye).
Underwater refraction: air fx~347 -> underwater fx~460 (+33%).

---

## Experiment ID Allocation (multi-agent)

To prevent ID collisions when multiple Claude agents run experiments in parallel, IDs are reserved per model. **Always check this table before appending to `results/experiment_log.json`.**

| ID range | Model / purpose | Owner |
|----------|-----------------|-------|
| exp_001          | TartanVO — TartanAir Ocean | done |
| exp_002, exp_002b | TartanVO — NTNU Dumbbell   | done |
| exp_003, exp_003b | TartanVO — NTNU MCLab (raw / UW calib) | done |
| exp_004a–e       | TartanVO + Z-constraint / EKF / pressure scale (Stage 3) | done |
| exp_005          | ReAqROVIO ceiling reference | done |
| exp_006a–c       | TartanVO + classical enhancement (Stage 2) | done |
| exp_007a, c, d   | TartanVO + learning enhancement (Stage 2) | done |
| exp_010–exp_019  | DROID-SLAM | done (010–016 used) |
| exp_020–exp_029  | DPVO | done (020–026 used) |
| exp_030–exp_039  | Stage 3 metric scale recovery (pressure-Z, cross-model, EKF retry) | done (030–034 used) |
| **exp_040–exp_049** | **ORB-SLAM3 mono-inertial** (Stage VIO — classical baseline) | **reserved — VIO branch** |
| **exp_050–exp_059** | **VINS-Fusion mono+IMU** (Stage VIO — classical optimization) | **reserved — VIO branch** |
| **exp_060–exp_069** | **DM-VIO** (Stage VIO — learning-aided) | **reserved — VIO branch** |
| **exp_070–exp_079** | **SVIn2** (Stage VIO — UW-specific) | **reserved — VIO branch** |
| exp_080–exp_089  | DPV-SLAM (loop-closure variant of DPVO — Stage 1+2 extension, NOT VIO) | reserved |
| **exp_100–exp_119** | **Stage 5 IMU-fusion attempts (RI-EKF, direct-scale)** — negative results | **done — exp_100; see `paper_assets/stage5_imu_fusion.md`** |
| **exp_120–exp_129** | **Stage 5 depth-anchored fusion** (barometer-Z + optional gyro yaw) | **done — exp_120–125** |
| **exp_140–exp_149** | **Stage 6** — foundation-model depth anchor (Depth Anything V2 / Marigold) for monocular scale recovery | **planned** |
| **exp_150–exp_169** | **Stage 7** — stereo cam1 + stereo-inertial (ORB-SLAM3 stereo, DROID stereo, VINS stereo) | **planned** |
| exp_170–189      | Stage 9 sim→real distillation PoC | reserved (exp_173 done) |
| exp_190–197      | Paper v1: TartanVO **scale-free** re-run (190 raw, 191 CLAHE, 192 HE+Denoise, 193 CLAHE+Sharpen, 194 FUnIE-GAN, 195 U-Shape, 196 Semi-UIR) + 197 barometer-Z anchor on 190. Replaces exp_003b/006/007/120 in paper tables (those had GT speed injected; see `paper_assets/reports/audit_2026-08-27.md`) | running 2026-08-27 |

Rule: when starting a new model, claim the next free block of 10 IDs and update this table in the same commit. **Do not reuse or overwrite IDs already in `experiment_log.json`** — `generate_paper_assets.py` keys results by ID, so collisions silently corrupt paper tables.

---

<!-- AUTO-GENERATED-BEGIN -->
## Results Summary

| Exp | Model | Dataset | Frames | ATE RMSE (m) | Scale | RPE Trans (m/f) | RPE Rot (°/f) | FPS |
|-----|-------|---------|--------|-------------|-------|-----------------|---------------|-----|
| exp_001 | TartanVO | TartanAir Ocean (P000) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P001) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P002) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P004) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P005) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P006) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P008) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P009) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P010) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P011) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P012) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_001 | TartanVO | TartanAir Ocean (P013) | 7757 | 1.043 | 0.997 | 0.028 | 0.16 | 15.1 |
| exp_002 | TartanVO | NTNU Dumbbell | 4515 | 3.879 | 0.033 | 0.134 | 1.20 | 16.8 |
| exp_003 | TartanVO | NTNU MCLab (mclab_1) | 13836 | 5.869 | 0.176 | 0.010 | 0.40 | 20.1 |
| exp_003 | TartanVO | NTNU MCLab (mclab_2) | 13836 | 5.869 | 0.176 | 0.010 | 0.40 | 20.1 |
| exp_003b | TartanVO | NTNU MCLab (mclab_1) | 13836 | 2.222 | 0.886 | 0.003 | 0.19 | 11.6 |
| exp_003b | TartanVO | NTNU MCLab (mclab_2) | 13836 | 2.222 | 0.886 | 0.003 | 0.19 | 11.6 |
| exp_004a | TartanVO + Barometer Z | NTNU MCLab (mclab_1) | 13836 | 3.441 | 0.772 | 0.014 | 1.08 | — |
| exp_004a | TartanVO + Barometer Z | NTNU MCLab (mclab_2) | 13836 | 3.441 | 0.772 | 0.014 | 1.08 | — |
| exp_004b | TartanVO + Rangefinder Z | NTNU MCLab (mclab_1) | 13836 | 3.440 | 0.772 | 0.013 | 1.08 | — |
| exp_004b | TartanVO + Rangefinder Z | NTNU MCLab (mclab_2) | 13836 | 3.440 | 0.772 | 0.013 | 1.08 | — |
| exp_004c | TartanVO + Alphasense IMU (Loose EKF) | NTNU MCLab (mclab_1) | 13836 | 4.052 | 0.647 | 0.107 | 8.78 | — |
| exp_004c | TartanVO + Alphasense IMU (Loose EKF) | NTNU MCLab (mclab_2) | 13836 | 4.052 | 0.647 | 0.107 | 8.78 | — |
| exp_005 | ReAqROVIO | NTNU MCLab (mclab_1) | 37750 | 0.000 | 1.000 | 0.000 | 0.00 | — |
| exp_005 | ReAqROVIO | NTNU MCLab (mclab_2) | 37750 | 0.000 | 1.000 | 0.000 | 0.00 | — |
| exp_006a | TartanVO + CLAHE | NTNU MCLab (mclab_1) | 13836 | 2.375 | 0.874 | 0.003 | 0.19 | 14.8 |
| exp_006a | TartanVO + CLAHE | NTNU MCLab (mclab_2) | 13836 | 2.375 | 0.874 | 0.003 | 0.19 | 14.8 |
| exp_006b | TartanVO + HE+Denoise | NTNU MCLab (mclab_1) | 13836 | 2.209 | 0.889 | 0.003 | 0.19 | 17.4 |
| exp_006b | TartanVO + HE+Denoise | NTNU MCLab (mclab_2) | 13836 | 2.209 | 0.889 | 0.003 | 0.19 | 17.4 |
| exp_002b | TartanVO | NTNU Dumbbell | 4515 | 3.841 | 0.047 | 0.151 | 4.53 | 11.1 |
| exp_006c | TartanVO + CLAHE+Sharpen | NTNU MCLab (mclab_1) | 13836 | 2.397 | 0.871 | 0.003 | 0.19 | 12.8 |
| exp_006c | TartanVO + CLAHE+Sharpen | NTNU MCLab (mclab_2) | 13836 | 2.397 | 0.871 | 0.003 | 0.19 | 12.8 |
| exp_007a | TartanVO + FUnIE-GAN | NTNU MCLab (mclab_1) | 13834 | 4.037 | 0.611 | 0.005 | 0.23 | — |
| exp_007a | TartanVO + FUnIE-GAN | NTNU MCLab (mclab_2) | 13834 | 4.037 | 0.611 | 0.005 | 0.23 | — |
| exp_007c | TartanVO + U-Shape Transformer | NTNU MCLab (mclab_1) | 13834 | 2.977 | 0.825 | 0.003 | 0.20 | — |
| exp_007c | TartanVO + U-Shape Transformer | NTNU MCLab (mclab_2) | 13834 | 2.977 | 0.825 | 0.003 | 0.20 | — |
| exp_007d | TartanVO + Semi-UIR | NTNU MCLab (mclab_1) | 13834 | 2.222 | 0.894 | 0.003 | 0.19 | — |
| exp_007d | TartanVO + Semi-UIR | NTNU MCLab (mclab_2) | 13834 | 2.222 | 0.894 | 0.003 | 0.19 | — |
| exp_010 | DROID-SLAM | NTNU MCLab (mclab_1) | 15528 | 0.690 | 1.540 | 0.028 | 1.01 | — |
| exp_010 | DROID-SLAM | NTNU MCLab (mclab_2) | 15528 | 0.690 | 1.540 | 0.028 | 1.01 | — |
| exp_011 | DROID-SLAM + CLAHE (classical) | NTNU MCLab (mclab_1) | 15528 | 0.583 | 1.528 | 0.028 | 1.02 | — |
| exp_011 | DROID-SLAM + CLAHE (classical) | NTNU MCLab (mclab_2) | 15528 | 0.583 | 1.528 | 0.028 | 1.02 | — |
| exp_012 | DROID-SLAM + HE+Denoise (classical) | NTNU MCLab (mclab_1) | 15528 | 0.839 | 1.389 | 0.028 | 1.01 | — |
| exp_012 | DROID-SLAM + HE+Denoise (classical) | NTNU MCLab (mclab_2) | 15528 | 0.839 | 1.389 | 0.028 | 1.01 | — |
| exp_013 | DROID-SLAM + CLAHE+Sharpen (classical) | NTNU MCLab (mclab_1) | 15528 | 0.622 | 1.557 | 0.028 | 1.01 | — |
| exp_013 | DROID-SLAM + CLAHE+Sharpen (classical) | NTNU MCLab (mclab_2) | 15528 | 0.622 | 1.557 | 0.028 | 1.01 | — |
| exp_014 | DROID-SLAM + FUnIE-GAN (Islam 2020) | NTNU MCLab (mclab_1) | 15528 | 0.672 | 1.449 | 0.028 | 1.01 | — |
| exp_014 | DROID-SLAM + FUnIE-GAN (Islam 2020) | NTNU MCLab (mclab_2) | 15528 | 0.672 | 1.449 | 0.028 | 1.01 | — |
| exp_015 | DROID-SLAM + U-Shape Transformer (Peng 2023) | NTNU MCLab (mclab_1) | 15528 | 1.161 | 1.528 | 0.027 | 1.01 | — |
| exp_015 | DROID-SLAM + U-Shape Transformer (Peng 2023) | NTNU MCLab (mclab_2) | 15528 | 1.161 | 1.528 | 0.027 | 1.01 | — |
| exp_016 | DROID-SLAM + Semi-UIR (Huang CVPR 2023) | NTNU MCLab (mclab_1) | 15528 | 0.478 | 1.599 | 0.027 | 1.01 | — |
| exp_016 | DROID-SLAM + Semi-UIR (Huang CVPR 2023) | NTNU MCLab (mclab_2) | 15528 | 0.478 | 1.599 | 0.027 | 1.01 | — |
| exp_020 | DPVO | NTNU MCLab (mclab_1) | 15528 | 0.663 | 0.435 | 0.054 | — | — |
| exp_020 | DPVO | NTNU MCLab (mclab_2) | 15528 | 0.663 | 0.435 | 0.054 | — | — |
| exp_021 | DPVO + CLAHE (classical) | NTNU MCLab (mclab_1) | 15528 | 0.714 | 0.778 | 0.076 | — | — |
| exp_021 | DPVO + CLAHE (classical) | NTNU MCLab (mclab_2) | 15528 | 0.714 | 0.778 | 0.076 | — | — |
| exp_022 | DPVO + HE+Denoise (classical) | NTNU MCLab (mclab_1) | 15528 | 0.786 | 0.377 | 0.114 | — | — |
| exp_022 | DPVO + HE+Denoise (classical) | NTNU MCLab (mclab_2) | 15528 | 0.786 | 0.377 | 0.114 | — | — |
| exp_023 | DPVO + CLAHE+Sharpen (classical) | NTNU MCLab (mclab_1) | 15528 | 0.756 | 0.999 | 0.036 | — | — |
| exp_023 | DPVO + CLAHE+Sharpen (classical) | NTNU MCLab (mclab_2) | 15528 | 0.756 | 0.999 | 0.036 | — | — |
| exp_024 | DPVO + FUnIE-GAN (Islam 2020) | NTNU MCLab (mclab_1) | 15528 | 0.745 | 1.188 | 0.035 | — | — |
| exp_024 | DPVO + FUnIE-GAN (Islam 2020) | NTNU MCLab (mclab_2) | 15528 | 0.745 | 1.188 | 0.035 | — | — |
| exp_025 | DPVO + U-Shape Transformer (Peng 2023) | NTNU MCLab (mclab_1) | 15528 | 0.630 | 0.214 | 0.105 | — | — |
| exp_025 | DPVO + U-Shape Transformer (Peng 2023) | NTNU MCLab (mclab_2) | 15528 | 0.630 | 0.214 | 0.105 | — | — |
| exp_026 | DPVO + Semi-UIR (Huang CVPR 2023) | NTNU MCLab (mclab_1) | 15528 | 0.722 | 0.580 | 0.082 | — | — |
| exp_026 | DPVO + Semi-UIR (Huang CVPR 2023) | NTNU MCLab (mclab_2) | 15528 | 0.722 | 0.580 | 0.082 | — | — |

## Trajectory Figures

### exp_001: TartanVO on TartanAir Ocean (in-domain — best results, scale≈1.0)

![P000](paper_assets/figures/exp_001_P000_trajectory.png)

![P004](paper_assets/figures/exp_001_P004_trajectory.png)

![P008](paper_assets/figures/exp_001_P008_trajectory.png)

### exp_002: TartanVO on NTNU Dumbbell (scale=0.033, catastrophic failure)

![dumbbell](paper_assets/figures/exp_002_dumbbell_trajectory.png)

### exp_003: TartanVO on NTNU MCLab — air intrinsics, no undistortion (wrong)

![mclab_1](paper_assets/figures/exp_003_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_003_mclab_2_trajectory.png)

### exp_003b: TartanVO on NTNU MCLab — underwater intrinsics + fisheye undistortion (corrected)

![mclab_1](paper_assets/figures/exp_003b_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_003b_mclab_2_trajectory.png)

### exp_004a: TartanVO + Barometer Z on NTNU MCLab

![mclab_1](paper_assets/figures/exp_004a_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_004a_mclab_2_trajectory.png)

### exp_004b: TartanVO + Rangefinder Z on NTNU MCLab

![mclab_1](paper_assets/figures/exp_004b_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_004b_mclab_2_trajectory.png)

### exp_004c: TartanVO + Alphasense IMU (Loose EKF) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_004c_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_004c_mclab_2_trajectory.png)

### exp_005: ReAqROVIO on NTNU MCLab

![mclab_1](paper_assets/figures/exp_005_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_005_mclab_2_trajectory.png)

### exp_006a: TartanVO + CLAHE on NTNU MCLab

![mclab_1](paper_assets/figures/exp_006a_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_006a_mclab_2_trajectory.png)

### exp_006b: TartanVO + HE+Denoise on NTNU MCLab

![mclab_1](paper_assets/figures/exp_006b_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_006b_mclab_2_trajectory.png)

### exp_002b: TartanVO on NTNU Dumbbell

![dumbbell](paper_assets/figures/exp_002b_dumbbell_trajectory.png)

### exp_006c: TartanVO + CLAHE+Sharpen on NTNU MCLab

![mclab_1](paper_assets/figures/exp_006c_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_006c_mclab_2_trajectory.png)

### exp_007a: TartanVO + FUnIE-GAN on NTNU MCLab

![mclab_1](paper_assets/figures/exp_007a_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_007a_mclab_2_trajectory.png)

### exp_007c: TartanVO + U-Shape Transformer on NTNU MCLab

![mclab_1](paper_assets/figures/exp_007c_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_007c_mclab_2_trajectory.png)

### exp_007d: TartanVO + Semi-UIR on NTNU MCLab

![mclab_1](paper_assets/figures/exp_007d_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_007d_mclab_2_trajectory.png)

### exp_010: DROID-SLAM on NTNU MCLab

![mclab_1](paper_assets/figures/exp_010_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_010_mclab_2_trajectory.png)

### exp_011: DROID-SLAM + CLAHE (classical) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_011_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_011_mclab_2_trajectory.png)

### exp_012: DROID-SLAM + HE+Denoise (classical) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_012_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_012_mclab_2_trajectory.png)

### exp_013: DROID-SLAM + CLAHE+Sharpen (classical) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_013_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_013_mclab_2_trajectory.png)

### exp_014: DROID-SLAM + FUnIE-GAN (Islam 2020) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_014_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_014_mclab_2_trajectory.png)

### exp_015: DROID-SLAM + U-Shape Transformer (Peng 2023) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_015_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_015_mclab_2_trajectory.png)

### exp_016: DROID-SLAM + Semi-UIR (Huang CVPR 2023) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_016_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_016_mclab_2_trajectory.png)

### exp_020: DPVO on NTNU MCLab

![mclab_1](paper_assets/figures/exp_020_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_020_mclab_2_trajectory.png)

### exp_021: DPVO + CLAHE (classical) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_021_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_021_mclab_2_trajectory.png)

### exp_022: DPVO + HE+Denoise (classical) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_022_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_022_mclab_2_trajectory.png)

### exp_023: DPVO + CLAHE+Sharpen (classical) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_023_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_023_mclab_2_trajectory.png)

### exp_024: DPVO + FUnIE-GAN (Islam 2020) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_024_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_024_mclab_2_trajectory.png)

### exp_025: DPVO + U-Shape Transformer (Peng 2023) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_025_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_025_mclab_2_trajectory.png)

### exp_026: DPVO + Semi-UIR (Huang CVPR 2023) on NTNU MCLab

![mclab_1](paper_assets/figures/exp_026_mclab_1_trajectory.png)

![mclab_2](paper_assets/figures/exp_026_mclab_2_trajectory.png)
<!-- AUTO-GENERATED-END -->

---

## Quick Start

```bash
pip install -r requirements.txt
python scripts/run_tartanvo.py --all
python scripts/run_tartanvo_mclab.py --all --undistort  # exp_003b
python scripts/show_results.py --table
python scripts/generate_paper_assets.py
```

---

## Paper Writing Protocol

After any new experiment:

```bash
python scripts/generate_paper_assets.py
git add results/experiment_log.json paper_assets/ README.md
git commit -m "exp_XXX: [model] on [dataset] -- [key result]"
git push
```

Paper tables:
- paper_assets/tables/results_summary.csv -- Excel/spreadsheet
- paper_assets/tables/results_summary.tex -- LaTeX tabular block
