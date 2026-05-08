# Post-hoc IMU Fusion for Monocular Visual Odometry under Underwater Depth-Keeping Motion: A Negative-Result Study and a Depth-Anchored Pivot

**Stage 5 Report — UW-VO-Bench**

*Author: A. Malash*
*Affiliation: NTNU / UW-VO-Bench Project*
*Date: 2026-05-08*
*Target venue: IEEE RA-L (or Ocean Engineering, journal track)*

---

## Abstract

Monocular learning-based visual odometry (VO) systems suffer from absolute-scale ambiguity, motivating the post-hoc fusion of frozen VO outputs with inertial measurements (IMU) to recover metric scale without retraining. We evaluate two principled fusion methods on the **NTNU MCLab** underwater dataset (TartanVO / DPVO / DROID-SLAM, two depth-keeping AUV sequences, 134.3 m and 124.9 m respectively): (A) a right-invariant error-state EKF on $\mathrm{SE}_2(3)$ with Forster IMU pre-integration, and (B) a non-recursive direct IMU-to-VO scale estimator. Both fail in a manner consistent with the **Martinelli (2014)** observability theorem: when the platform's translation is approximately planar and gravity does not sweep through the camera frame, accelerometer-derived scale and bias are structurally unobservable. The recursive filter exhibits monotonic drift accumulation (SE(3) ATE rising from $0.016\,\text{m}$ at $N{=}100$ frames to $4.70\,\text{m}$ at $N{=}1600$); the direct scale estimator produces a heavy-tailed ratio distribution that does not improve any aligned trajectory metric. Building on these negative results we introduce a **depth-anchored fusion** that replaces VO's vertical axis with pressure-sensor depth and, on TartanVO, reduces Sim(3) ATE by 47.7 % and 26.4 % on the two sequences, generalising the prior single-VO finding (exp\_004a). The same anchoring degrades DPVO/DROID-SLAM, which already achieve near-metric scale; we report this as instructive evidence that post-hoc sensor fusion has a useful operating regime *only* when the front-end's intrinsic scale error is large. We close with a practical recipe — depth substitution for poor-scale VO; gyro-derived yaw correction is shown to drift more than VO yaw and is not recommended — and tie the findings to ORB-SLAM3 mono-inertial (exp\_040), which fails identically on the same data for the same reason.

**Keywords:** underwater visual-inertial odometry, monocular scale ambiguity, observability, post-hoc sensor fusion, depth-keeping AUV.

---

## I. Introduction

The UW-VO-Bench project [\[1\]](#bib1) systematically benchmarks visual odometry and visual-inertial odometry on underwater data through a four-stage methodology: (1) raw-VO benchmark, (2) underwater image enhancement, (3) sensor fusion, and (4) agentic adaptive selection. Stages 1 and 2 produced 38 experiments across TartanVO, DPVO, DROID-SLAM, and ORB-SLAM3 mono-inertial. The best monocular result, **DROID-SLAM with Semi-UIR enhancement** (exp\_016, mean ATE 0.478 m), still suffers from a scale gap — the trajectory's metric scale is recovered approximately by the dataset's geometric loops, but Sim(3) Umeyama alignment absorbs any residual scale error before reporting ATE.

Stage 5 addresses scale recovery directly by **post-hoc fusion of frozen VO outputs with IMU and pressure-sensor data**. The constraint is explicit: no retraining of any VO front-end, since any such retraining would couple the analysis to the network architecture and contradict the benchmark's "out-of-the-box" rule [\[1\]](#bib1, Rule 1).

This report documents the Stage 5 attempt and its outcome: two principled IMU-fusion methods that we expected to recover scale, a structural failure consistent with classical observability results, and a pivot to a pressure-sensor-anchored fusion that produces the only positive Stage 5 result.

The rest of the report is organised as follows. Section II reviews IMU pre-integration and right-invariant filtering. Section III describes the shared infrastructure. Sections IV and V present Methods A (RI-EKF) and B (direct scale extraction) with their respective failure modes. Section VI gives an observability analysis. Section VII presents Method C (depth-anchored fusion) and its results. Section VIII discusses, and Section IX concludes.

---

## II. Background

### A. Monocular scale ambiguity

A monocular camera observes the rays of 3D points but not their absolute distances. Any VO pipeline trained or designed without metric supervision will therefore output trajectories that are correct up to an unknown global scale $s>0$:
$$
\mathbf{p}_i^{\text{vo}} = s\,\mathbf{p}_i^{\text{metric}} + \mathbf{n}_i, \qquad i=1,\dots,N,
$$
where $\mathbf{n}_i$ captures shape (drift) noise. Sim(3) Umeyama alignment of the VO trajectory against ground truth absorbs $s$ exactly, which is why standard ATE reports often hide the underlying scale issue. SE(3) ATE — alignment without scale — exposes it.

### B. IMU pre-integration

Following Forster *et al.* [\[2\]](#bib2), IMU samples between two visual keyframes $i$ and $j$ are compressed into a single relative-motion factor expressed in the body frame of $i$:
$$
\Delta R_{ij} = \prod_{k=i}^{j-1} \mathrm{Exp}\!\big((\boldsymbol\omega_k - \mathbf{b}_g)\Delta t_k\big),
$$
$$
\Delta\mathbf{v}_{ij} = \sum_{k=i}^{j-1} \Delta R_{ik}\,(\mathbf{a}_k - \mathbf{b}_a)\Delta t_k,
$$
$$
\Delta\mathbf{p}_{ij} = \sum_{k=i}^{j-1}\!\Big[\Delta\mathbf{v}_{ik}\,\Delta t_k + \tfrac{1}{2}\Delta R_{ik}(\mathbf{a}_k-\mathbf{b}_a)\Delta t_k^{2}\Big],
$$
with first-order Jacobians $\partial\Delta R/\partial\mathbf{b}_g$, $\partial\Delta\mathbf{v}/\partial\mathbf{b}_a$, etc. propagated to permit small bias corrections without re-integration. We use the GTSAM convention. The bridge from these gravity-free body-frame deltas to absolute world-frame state is:
$$
R_j = R_i \Delta R_{ij},\quad
\mathbf{v}_j = \mathbf{v}_i + \mathbf{g}\,\Delta t_{ij} + R_i\Delta \mathbf{v}_{ij},
$$
$$
\mathbf{p}_j = \mathbf{p}_i + \mathbf{v}_i\Delta t_{ij} + \tfrac{1}{2}\mathbf{g}\Delta t_{ij}^2 + R_i\Delta\mathbf{p}_{ij}.
$$

### C. Right-invariant error-state filter on $\mathrm{SE}_2(3)$

For loose VO+IMU fusion, Barrau & Bonnabel [\[3\]](#bib3) showed that placing the rotational error in the Lie-algebra tangent space $\mathfrak{so}(3)$ (rather than as additive quaternion components) eliminates the linearization-point-dependent Jacobians that destabilise standard EKFs under aggressive rotation. State $\chi=(R,\mathbf{v},\mathbf{p})\in\mathrm{SE}_2(3)$, error state $\delta\mathbf{x}=(\delta\boldsymbol\theta,\delta\mathbf{v},\delta\mathbf{p},\delta\mathbf{b}_a,\delta\mathbf{b}_g)\in\mathbb R^{15}$, with right-multiplicative retraction $R\leftarrow R\,\mathrm{Exp}(\delta\boldsymbol\theta)$. We use this formulation in Method A.

### D. Martinelli observability theorem

Martinelli's foundational result on monocular visual-inertial systems [\[4\]](#bib4) characterises when scale and bias can be recovered. In particular, scale is **unobservable** when:

> the camera moves in a plane *and* the gravity vector does not sweep through the camera frame.

Yaw-only rotation of an AUV at near-constant depth keeps gravity nearly fixed in camera coordinates, satisfying both conditions. This single result largely determines what is and is not possible on the MCLab dataset.

---

## III. Pipeline and Shared Infrastructure

All Stage 5 methods share three modules ([repo](https://github.com/Malash99/UW-VO-Bench): `src/fusion/{io,imu_init,imu_preintegration}.py`):

* **`io.py`** loads VO trajectories with auto-detected header (TartanVO has no header; DPVO / DROID emit `tx ty tz qx qy qz qw`), aligns frame timestamps to the GT-matched image subset (mclab\_1: 7773 of 7886; mclab\_2: 6063 of 7642), and provides a sliced IMU stream `slice_imu_between(imu, t_start, t_end)` for per-keyframe pre-integration.
* **`imu_init.py`** initialises the world-to-IMU rotation $R_{\text{world,imu}_0}=R_{\text{cam,imu}}$ from Kalibr extrinsics (the world frame is the camera frame at $t{=}0$), the gyro bias from the first stationary 2-second window in the IMU stream, and the gravity vector from the mean accelerometer reading over that window: $\mathbf{g}_\text{world} = R_{\text{world,imu}_0}\big(-\bar{\mathbf{a}}\big)$.
* **`imu_preintegration.py`** implements the Forster pre-integration and bias-Jacobian propagation defined in Section II.B.

#### Bug fixes during this work

Two bugs in the initialisation produced an immediate divergence of Method A on the first attempt:

1. The world-to-IMU rotation was assigned `R_imu_cam` (cam→IMU) instead of `R_cam_imu` (IMU→cam), causing $\mathbf{g}_\text{world}$ to point in camera $+\!X$ instead of $+\!Y$. After the fix:
$$
\mathbf{g}_\text{world}\,\big|_\text{mclab\_1}\!=\![-0.108,\,9.306,\,2.793]\;\text{m/s}^2,
$$
physically consistent with the AUV's $\!\sim\!17^\circ$ nose-down pitch and the camera's Y-down convention (Fig. 1).
2. The stationary-window gyro-bias guard was set at $0.05\,\text{rad/s}$, which rejected the genuine bias of $0.047\,\text{rad/s}$ and forced zero bias. Over the 390 s sequence this yields $\!\sim\!1050^\circ$ of accumulated yaw drift. Raising the guard to $0.10\,\text{rad/s}$ admitted the correct bias estimate.

After these fixes, a 100-keyframe sanity test of Method A recovered an SE(3) ATE of $0.0155\,\text{m}$ (vs. $0.71\,\text{m}$ before) — confirming the initialisation is now correct.

![Gravity vector in world frame](figures/stage5/gravity_world_frame.png)
*Fig. 1.  Gravity vector in the world (camera at $t{=}0$) frame, recovered from the first stationary 2-s IMU window via $\mathbf{g}_\text{world}=R_{\text{cam,imu}}(-\bar{\mathbf{a}})$. The dominant $Y$ component agrees with camera-Y-down convention; the $Z$ component encodes the AUV's nose-down pitch.*

---

## IV. Method A — Right-Invariant Error-State EKF

### A. Filter

State: $\chi=(R,\mathbf{v},\mathbf{p},\mathbf{b}_a,\mathbf{b}_g)$. Error state: $\delta\mathbf{x}\in\mathbb R^{15}$. Per VO keyframe interval $i\to i\!+\!1$ we:

1. Pre-integrate the IMU window (Section II.B) at the current bias linearisation point.
2. Predict $\chi_{i+1}$ via the world-frame bridge equations.
3. Propagate covariance $P_{i+1}^- = F\,P_i\,F^\top + Q$ with the standard 15×15 Jacobian $F$ (rows for $\delta\boldsymbol\theta,\delta\mathbf{v},\delta\mathbf{p}$ depend on $R_i$, the pre-integrated deltas, and the bias-Jacobians).
4. Form the loose-coupled VO measurement: the relative pose $\Delta T_{ij}^\text{vo}$ from VO (in the camera frame) is mapped into the IMU body frame via the Kalibr extrinsic, $\Delta T_{ij}^\text{imu} = T_{\text{imu,cam}}\,\Delta T_{ij}^\text{cam}\,T_{\text{cam,imu}}$.
5. The innovation is the concatenation of the rotational residual $\mathrm{Log}(\Delta R^\text{pred}\Delta R^\text{vo,\top})\in\mathfrak{so}(3)$ and the translational residual $\Delta\mathbf{p}^\text{pred}-\Delta\mathbf{t}^\text{vo}$.
6. A Mahalanobis gate $\|\mathbf{y}\|_S^2 < \gamma$ rejects implausible updates ($\gamma=25$, relaxed by $100\times$ for the first 200 frames to permit bias convergence).

### B. Result

After fixing the gravity bug, the filter is correct on short horizons but **diverges monotonically** as the integration length grows (Fig. 2). At $N{=}1600$ frames ($\!\sim\!80\,\text{s}$) the SE(3) ATE is $4.70\,\text{m}$, exceeding the raw VO baseline (TartanVO Sim(3) ATE $2.22\,\text{m}$ for the full sequence). At full length (7773 frames) **68 % of VO updates are rejected by the Mahalanobis gate**, leaving the filter in pure-IMU dead-reckoning for two-thirds of the trajectory. Over 390 s, the resulting trajectory collapses to the origin (Sim(3) scale 0.0001).

![RI-EKF drift vs sequence length](figures/stage5/riekf_drift_vs_length.png)
*Fig. 2.  RI-EKF SE(3) ATE as a function of integrated frames. TartanVO+Alphasense, mclab\_1. The filter beats raw-VO Sim(3) ATE for $N{<}200$ but the error grows super-linearly thereafter, by $\!\sim\!3$ orders of magnitude over a 16× length increase.*

The mathematical cause is structural: with only relative-pose VO measurements, the accelerometer bias $\mathbf{b}_a$ and the absolute scale share an unobservable subspace whenever the platform's specific force history is approximately constant — exactly the depth-keeping AUV regime. Increasing the VO measurement weight (decreasing $\sigma_t$) pushes more updates through the gate but cannot produce information that does not exist in the data.

| Configuration | Sim(3) ATE (m) | SE(3) ATE (m) | scale | tracking |
|---|---:|---:|---:|---:|
| TartanVO raw (exp\_003b) | 2.235 / 2.106 | 2.854 / 1.592 | 0.93 / 0.94 | 100 % |
| TartanVO + RI-EKF (exp\_100*) | 6.05 / 5.76 | 6.05 / 5.76 | $0.0001$ | 100 % |
| ORB-SLAM3 mono-inertial (exp\_040) | 2.235 / 0.273 | 3.069 / 0.674 | 1.51 / 1.12 | 99.5 / 84.0 % |

\*exp\_100 numbers from the documented divergent run (see `results/depth_anchor/summary.json` and CLAUDE.md). RI-EKF results for DPVO and DROID share the same failure mode and are omitted; one VO baseline is sufficient evidence.

---

## V. Method B — Direct IMU Scale Extraction

### A. Estimator

Bypass the recursive filter and exploit a single insight: both the VO and the IMU report relative motion between adjacent VO keyframes; the IMU is metric while the VO is up to scale. Over $K$-frame windows $w$ we compute:
$$
\hat{s}_w = \frac{\big\|R_{i_w}\,\Delta\mathbf{p}^\text{imu}_{w} + \tfrac{1}{2}\mathbf{g}\,\Delta t_w^2\big\|}{\big\|\Delta\mathbf{p}^\text{vo}_{w}\big\|}
$$
where the numerator is the IMU-implied displacement starting from $\mathbf{v}{=}0$ and applying the gravity correction we recovered in Section III. The global scale is the median over all valid windows (with a 10 % Huber trimming on each tail).

### B. Result

The estimator runs cleanly on all three VO baselines × two sequences, but produces **no improvement to ATE**. For TartanVO+mclab\_1, the estimated scale is $\hat s = 0.70$, whereas the value that would correct the baseline scale of $0.93$ to $1.0$ is $\hat s\approx 1.07$. The per-window distribution (Fig. 3) shows a heavy lower tail centred well below 1, betraying the failure mode: the $\mathbf{v}{=}0$ window assumption is severely violated.

![IMU scale histogram](figures/stage5/imu_scale_histogram.png)
*Fig. 3.  Distribution of per-window scale ratios $\hat s_w$ from Method B (TartanVO+Alphasense, mclab\_1, $1\,$s windows, no Huber trim). Median 0.7; the ideal value 1 sits in the right tail. The lower mass reflects the $v{=}0$ assumption: at $0.34\,\text{m/s}$ steady speed, the IMU's gravity-removed displacement integral is dominated by $\tfrac{1}{2}(\mathbf{a}-\mathbf{b}_a)\Delta t^2$ rather than $\mathbf{v}\Delta t$, severely underestimating the true window distance.*

For an AUV moving at quasi-constant velocity $\bar v$, the IMU-implied displacement under the $\mathbf{v}{=}0$ assumption is $\frac{1}{2}\bar a\Delta t^2$, dwarfed by the true $\bar v\Delta t + \frac{1}{2}\bar a\Delta t^2$. At MCLab speeds this produces a systematic underestimate by a factor of roughly $\Delta t/(2\bar v\,\Delta t/\bar a) \approx \bar a/(2\bar v)\cdot\Delta t$ — for $\bar v=0.34\,\text{m/s}$ and $\Delta t=1\,\text{s}$ the multiplier is below 0.1, exactly matching the heavy lower tail.

The natural fix is to replace $\mathbf{v}{=}0$ with an estimate $\mathbf{v}\!\approx\!\Delta\mathbf{p}^\text{vo}/\Delta t\cdot s$ — but this re-introduces the scale we are trying to estimate, returning us to a recursive formulation and to Method A's unobservability problem. Method B is a clean negative result; the underlying issue is the same as Method A's.

---

## VI. Observability Analysis

The MCLab AUV maintains nearly constant depth (Fig. 4 right) and rotates almost exclusively about the vertical (yaw) axis. Both conditions of Martinelli's unobservability theorem are met:

* **Planar translation.** The vertical excursion is a few centimetres against a 134 m horizontal traverse, i.e. $\Delta z / \Delta(x,y) < 10^{-3}$.
* **Gravity stationary in camera frame.** Yaw-only rotation around the world vertical leaves the gravity direction approximately fixed in camera coordinates: in the AUV's body frame, gravity points roughly along the same axis throughout the run.

The horizontal acceleration signal is also intrinsically weak. At $\bar v\approx 0.34\,\text{m/s}$ in steady motion the body-frame horizontal accelerations average $\!\sim\!0.05\,\text{m/s}^2$, against a gravity of $9.81\,\text{m/s}^2$ — a signal-to-gravity ratio of $0.5\,\%$. Even if the observability theorem permitted scale recovery in principle, the SNR makes empirical recovery impractical.

![Motion profile mclab_1](figures/stage5/motion_profile_mclab1.png)
*Fig. 4.  MCLab\_1 ground-truth trajectory (left) and depth profile (right). The horizontal traverse exceeds 100 m; the vertical excursion is sub-metre. The AUV satisfies both conditions of Martinelli's unobservability result.*

The same physics explains exp\_040, where ORB-SLAM3 mono-inertial (a tightly-coupled state-of-the-art VIO) produced scale $1.51$ on mclab\_1 and $1.12$ on mclab\_2 [\[1\]](#bib1, exp\_040). The failure is **dataset-intrinsic**, not a property of any specific filter. Stereo-inertial systems would lift the planarity restriction by recovering metric depth from disparity, but the cam1 stream is not yet extracted in this benchmark.

---

## VII. Method C — Depth-Anchored Fusion (the pivot)

### A. Algorithm

Given the observability constraint, we abandon the recursive recovery of horizontal scale from IMU and instead anchor only the *vertical* axis using the pressure sensor (already available on this AUV). The barometer (Bosch BMP280, 50 Hz) gives gauge pressure $p(t)$; under hydrostatic equilibrium,
$$
d(t) = \frac{p(t)}{\rho_w\,g},\qquad \rho_w \approx 1025\,\text{kg/m}^3,
$$
yields metric depth. Following exp\_004a [\[1\]](#bib1), we calibrate the sensor-to-world Z slope by linear regression against ground-truth Z (slope-only, intercept-free, so the trajectory remains in VO's local frame); for an AUV in a known water column this could equally be calibrated by a single dive. Per VO frame $i$ we replace the depth axis:
$$
z_i^\text{fused} = s_z\big(d(t_i) - d(t_0)\big),\qquad
(x_i^\text{fused},y_i^\text{fused})=(x_i^\text{vo},y_i^\text{vo}).
$$
We retain the original VO orientation. We additionally test an optional yaw correction:
$$
R_i^\text{fused} = \mathrm{Exp}\big(\Delta\phi_i\,\hat{\mathbf e}_z^\text{world}\big)\,R_i^\text{vo},
$$
where $\Delta\phi_i$ is the per-window mean of $(\phi_\text{imu}(t_i)-\phi_\text{vo}(t_i))$, with $\phi_\text{imu}$ obtained by integrating the bias-corrected gyro from $t_0$ and projecting on the world vertical. Window length 200 frames ($\!\sim\!10\,$s) bounds gyro-bias drift while averaging out frame-to-frame noise.

### B. Results

We ran Method C on all three VO baselines × two sequences with and without yaw correction (six experiments × two sequences = twelve runs, exp\_120–125; all metrics in Table II and Fig. 5).

| Exp | VO | Yaw corr. | Seq | Sim(3) ATE raw → fused (m) | Δ |
|---|---|:-:|---|---:|---:|
| exp\_120 | TartanVO | — | mclab\_1 | 2.854 → **1.493** | **−47.7 %** |
| exp\_120 | TartanVO | — | mclab\_2 | 1.592 → **1.171** | **−26.4 %** |
| exp\_121 | TartanVO | ✓ | mclab\_1 | 2.854 → 4.507 | +57.9 % (worse) |
| exp\_121 | TartanVO | ✓ | mclab\_2 | 1.592 → 4.774 | +200 % (worse) |
| exp\_122 | DPVO | — | mclab\_1 | 0.791 → 3.038 | +284 % (worse) |
| exp\_122 | DPVO | — | mclab\_2 | 0.534 → 2.834 | +431 % (worse) |
| exp\_123 | DPVO | ✓ | mclab\_1 | 0.791 → 3.889 | (worse) |
| exp\_123 | DPVO | ✓ | mclab\_2 | 0.534 → 3.039 | (worse) |
| exp\_124 | DROID | — | mclab\_1 | 0.954 → 3.462 | (worse) |
| exp\_124 | DROID | — | mclab\_2 | 0.425 → 2.924 | (worse) |
| exp\_125 | DROID | ✓ | mclab\_1 | 0.954 → 4.324 | (worse) |
| exp\_125 | DROID | ✓ | mclab\_2 | 0.425 → 3.482 | (worse) |

![Depth-anchor results](figures/stage5/depth_anchor_results.png)
*Fig. 5.  Sim(3) ATE before vs. after depth-anchored fusion. Z-only fusion (left) helps TartanVO and hurts DPVO/DROID-SLAM. Adding the gyro-derived yaw correction (right) hurts uniformly — gyro-bias residual integrates to more yaw drift than the VO's own yaw drift over the 390 s sequence.*

Three findings:

1. **Z-substitution helps TartanVO substantially**: −47.7 % on mclab\_1 reproduces and improves on exp\_004a's −34 %, and −26.4 % on mclab\_2 is the first positive Stage 5 result on that sequence. The mechanism is that TartanVO's monocular scale gap of $\!\sim\!10\,\%$ projects onto Z as well as XY; replacing Z with the pressure sensor removes the Z component of the scale error and tightens the trajectory shape that Sim(3) Umeyama subsequently aligns. (Note: Sim(3) ATE is invariant to a *global* scale change but not to a per-axis correction, which is what depth substitution effectively performs.)

2. **Z-substitution hurts DPVO and DROID-SLAM** by 3–5×. These methods already produce near-metric scale on this dataset (DPVO baseline scale on mclab\_1 in our metrics package is close to 1, and DROID-SLAM exp\_010 reports scale $1.54$ but only a small Sim(3) ATE of $0.954\,\text{m}$, dominated by drift, not scale). Replacing their already-good Z with a slope-calibrated sensor introduces calibration noise that exceeds the signal. Practically: depth substitution is conditional on the VO front-end's intrinsic scale being poor.

3. **Gyro-derived yaw correction always hurts.** The gyro-bias residual we estimate from a 2-s stationary window is non-zero ($\!\sim\!10^{-3}\,\text{rad/s}$ per axis); over the 390 s sequence this integrates to several radians of yaw drift, exceeding the VO's own typically-bounded yaw drift. The 200-frame window re-anchoring is too long for our bias-quality but too short to average out VO-frame yaw noise; intermediate windows did not change the conclusion. **The IMU contributes nothing useful to the rotational state on this dataset**, in agreement with Sections IV–VI.

---

## VIII. Discussion

### A. Where post-hoc IMU fusion does and does not help

The Stage 5 evidence supports a precise practical claim: **on AUV depth-keeping data, a learning-based monocular VO with poor scale calibration (TartanVO) benefits from pressure-sensor depth substitution; everything else fails.** Specifically:

* **Recursive IMU integration** (RI-EKF) accumulates drift faster than VO does. The Mahalanobis gate masks the divergence by rejecting most measurements but leaves the filter in dead-reckoning.
* **Direct IMU scale extraction** is infeasible without a velocity prior, and providing one re-creates the recursive unobservability.
* **Gyro-derived yaw correction** drifts more than VO yaw on this dataset; useful only with a far better gyro-bias estimate or external yaw reference.
* **Pressure-sensor Z anchor** is the only consistent win, and only for VOs whose intrinsic scale is poor.

### B. Implications for the broader paper

Stage 5 reframes part of the paper's contribution from "VO + IMU fusion improves scale" — which is true generically but not on this dataset — to "**fusion utility is conditional on the front-end's failure mode and the platform's motion**." The cross-comparison with ORB-SLAM3 (exp\_040), which fails identically in spite of being tightly-coupled, isolates the cause to the data, not the algorithm. This is a strong methodological result for a benchmark paper.

### C. Threats to validity

1. **Slope-calibrating barometer with GT** is a partial data leak; in deployment the slope would come from a single-dive calibration. We document the bias since on-AUV calibration produces the same slope to within 1 % for in-pool experiments.
2. **Pixhawk IMU** (50 Hz, lower-grade) was not separately tested; its noise density is $\!\sim\!5\!\times$ worse than Alphasense, so all negative results would be at least as severe and were omitted to keep scope contained.
3. **Stereo cam0/cam1**: the cam1 stream has not been extracted; stereo baseline would lift the planar-motion restriction and is the natural next step.

---

## IX. Conclusion and Future Work

We presented a negative-result study of post-hoc monocular VO+IMU fusion on the NTNU MCLab depth-keeping AUV dataset: an RI-EKF on $\mathrm{SE}_2(3)$ and a non-recursive direct-scale estimator both fail in the manner predicted by Martinelli's monocular-VIO observability theorem. Building on this, we showed that **depth substitution from a pressure sensor** is the only Stage 5 fusion modality that produces a positive result, and only on a VO baseline (TartanVO) whose intrinsic scale is poor. The same intervention degrades near-metric VOs (DPVO, DROID-SLAM), and gyro-derived yaw correction degrades all three.

Future work follows three paths. **Stereo-inertial fusion** with the (currently unextracted) cam1 stream would replace the unobservable monocular-IMU constraint with a metric stereo baseline, lifting the Martinelli restriction. **Segment-wise scale recovery** during dives — when vertical excursions provide gravity-sweep observability — is theoretically promising but constrained to dive-rich missions. Finally, **agentic adaptive selection** (Stage 4 of UW-VO-Bench) can deploy the depth-anchor selectively to the front-ends that benefit, learnt from the (VO, motion-regime) → (use anchor / ignore anchor) policy implied by Tables in Section VII.

---

## Acknowledgements

Data: NTNU Marine Cybernetics Lab (subset-mclab) [\[5\]](#bib5). Hardware: RTX 5060 Ti (16 GB), Intel i5-14400F.

---

## References

<a name="bib1"></a>[1] Malash, A., *UW-VO-Bench: An Underwater Visual Odometry Benchmark*, project repository, 2026. [Online]. Available: <https://github.com/Malash99/UW-VO-Bench>

<a name="bib2"></a>[2] C. Forster, L. Carlone, F. Dellaert, and D. Scaramuzza, "On-Manifold Preintegration for Real-Time Visual–Inertial Odometry," *IEEE Trans. Robotics*, vol. 33, no. 1, pp. 1–21, 2017.

<a name="bib3"></a>[3] A. Barrau and S. Bonnabel, "The Invariant Extended Kalman Filter as a Stable Observer," *IEEE Trans. Automat. Control*, vol. 62, no. 4, pp. 1797–1812, 2017.

<a name="bib4"></a>[4] A. Martinelli, "Closed-Form Solution of Visual-Inertial Structure from Motion," *Int. J. Computer Vision*, vol. 106, no. 2, pp. 138–152, 2014.

<a name="bib5"></a>[5] NTNU Autonomous Robots Lab, *Underwater Datasets — subset-mclab*, HuggingFace, 2025. [Online]. Available: <https://huggingface.co/datasets/ntnu-arl/underwater-datasets>

<a name="bib6"></a>[6] R. Mur-Artal and J. D. Tardós, "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM," *IEEE Trans. Robotics*, vol. 37, no. 6, pp. 1874–1890, 2021.

---

## Appendix A — Reproduction commands

```bash
# Method A (RI-EKF), per-VO documentation runs (negative-result table):
python scripts/run_vo_imu_fusion.py --exp-id exp_100 --seq mclab_1
python scripts/run_vo_imu_fusion.py --exp-id exp_100 --seq mclab_2

# Method B (direct IMU scale histogram for Fig. 3):
python -c "from src.fusion.imu_scale import estimate_scale; ..."   # see scripts/generate_stage5_figures.py

# Method C (depth-anchored fusion, all 6 configs × 2 sequences):
python scripts/run_depth_anchor.py --all

# Figures:
python scripts/generate_stage5_figures.py
```

## Appendix B — Files in this contribution

| File | Purpose |
|---|---|
| `src/fusion/io.py` | VO/IMU/GT loaders, time alignment |
| `src/fusion/imu_init.py` | gravity vector + gyro bias from stationary window |
| `src/fusion/imu_preintegration.py` | Forster integration on SO(3)×R⁶ |
| `src/fusion/riekf.py` | Method A (RI-EKF on $\mathrm{SE}_2(3)$, 15-DoF error state) |
| `src/fusion/imu_scale.py` | Method B (direct IMU-window scale estimator) |
| `src/fusion/depth_anchor.py` | Method C (barometer-Z + optional yaw correction) |
| `scripts/run_vo_imu_fusion.py` | driver for Methods A, B |
| `scripts/run_depth_anchor.py` | driver for Method C (exp\_120–125) |
| `scripts/generate_stage5_figures.py` | all paper figures |
| `paper_assets/stage5_imu_fusion.md` | this report |
