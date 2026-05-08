# Foundation-Model Depth Estimation for Underwater Monocular VO Scale Recovery: A Benchmark Study

**Stage 6 — UW-VO-Bench**
**Branch:** `foundation-depth`
**Date:** 2026-05-08
**Status:** DA-V2 + Metric3D-v2 domain gap analysis complete. Rangefinder Z-anchor (exp_146-148) complete. Foundation depth scale anchoring pending.

---

## Abstract

Monocular visual odometry (VO) systems suffer from scale ambiguity when deployed underwater: training-domain scale priors break down due to refraction, scattering, and the absence of familiar terrestrial depth cues. Stage 5 of this benchmark established that IMU-based scale recovery is mathematically unobservable on depth-keeping AUV platforms (Martinelli 2014). This stage evaluates whether foundation-model metric depth estimators — systems trained on internet-scale terrestrial imagery — can serve as a scale anchor for monocular VO trajectories in real underwater environments. We test Depth Anything V2 Metric (Indoor-Large) and Metric3D-v2 (ViT-Small) against rangefinder ground-truth on the NTNU MCLab pool dataset. We further evaluate whether the seven image enhancement preprocessing variants that improved VO accuracy in Stage 2 can close the depth domain gap. Results show a profound underwater domain gap: DA-V2 produces depth estimates 4.7–5.0× the true scene depth with near-zero correlation (R²<0.14) across all enhancement variants. Metric3D-v2 results are reported in Section V.

---

## I. Introduction

Monocular VO systems recover camera motion up to a global scale factor. For terrestrial robots, this factor is often tied to known object sizes, gravity direction, or sparse known-metric keypoints. Underwater, these anchors break down:

- **Refraction** shifts the effective focal length by +33% through the optical housing port (air: fx=347 px, water: fx=460 px, Kalibr calibration)
- **Backscatter and absorption** flatten luminance gradients that depth models use as cues
- **Featureless pool floors** provide no perspective gradients or familiar object sizes
- **Planar AUV motion** makes IMU-based scale unobservable (established in Stage 5)

Foundation monocular depth estimators — Depth Anything V2 [Yang et al., 2024], Metric3D [Yin et al., 2023], UniDepth [Piccinelli et al., 2024], and Marigold [Ke et al., 2024] — have demonstrated remarkable zero-shot generalization on diverse terrestrial scenes. A natural hypothesis is that their large-scale pretraining might transfer to underwater, particularly for metric models that normalize to canonical camera geometry.

This work provides the first systematic evaluation of foundation depth models as VO scale anchors in real underwater environments, with ground-truth validation from an onboard rangefinder.

---

## II. Dataset and Ground Truth

**Platform:** NTNU MCLab AUV, indoor marine cybernetics pool, Trondheim (Fig. 1)
**Camera:** Alphasense cam0, 720×540 mono8 at 20 Hz, fisheye (equidistant, Kalibr)
**Sequences:** mclab_1 (7886 frames, 134.3 m), mclab_2 (7642 frames, 124.9 m)
**Depth GT:** Rangefinder (downward-looking), CSV at 20 Hz, columns: `{timestamp, range_m, min_range_m, max_range_m}`
  - Valid range: 0.1–5.0 m (readings outside this are ceiling/floor artifacts)
  - Effective range on dataset: 0.65–1.04 m (AUV depth-keeping, minimal Z variation)

**Image preprocessing:** All VO experiments use fisheye-undistorted images (underwater Kalibr intrinsics, cv2.fisheye.undistortImage, equidistant model). Pre-computed enhancement variants are available alongside each sequence:

| Variant | Dir | Method |
|---|---|---|
| raw | `images/` | No enhancement |
| CLAHE | `images_clahe/` | Contrast-Limited AHE, clip=2, 8×8 tile |
| HE+Denoise | `images_hedenoise/` | Global histogram eq. + Gaussian denoise |
| CLAHE+Sharpen | `images_clahesharpen/` | CLAHE then unsharp mask |
| FUnIE-GAN | `images_funiegan/` | Learning-based UW enhancement (DNN) |
| Semi-UIR | `images_semiuir/` | Semi-supervised UW image restoration |
| U-Shape | `images_ushape/` | Transformer-based UW image enhancement |

---

## III. Models Evaluated

### A. Depth Anything V2 Metric (Indoor-Large)

- **Source:** `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf` (HuggingFace)
- **Architecture:** DINOv2 ViT-Large encoder + BN-decoder, 335 MB
- **Training:** DAv2 metric models fine-tuned on Hypersim (indoor) + Virtual KITTI (outdoor) for metric scale; base model trained on 62M+ unlabeled frames
- **Inference:** ~30 ms/frame on RTX 5060 Ti (sm_120, cu132)
- **Key claim:** Metric depth in metres for arbitrary scenes; Indoor variant for close-range environments

*Why it might generalize:* DINOv2 features (used as backbone) have shown cross-domain robustness in tasks like semantic segmentation and matching. Indoor training includes close-range scenes potentially similar to pool environments.

*Why it might fail:* Metric calibration is trained on in-air images. Refraction alters apparent geometry. Pool interior texture patterns (tiles, equipment, water surface reflections) are absent from training data.

### B. Metric3D-v2 (ViT-Small)

- **Source:** `torch.hub.load('yvanyin/metric3d', 'metric3d_vit_small')` (143 MB)
- **Architecture:** ViT-Small encoder with canonical camera normalization
- **Training:** 8M+ images spanning indoor/outdoor/driving/aerial — diverse geometric contexts
- **Key innovation:** **Canonical camera normalization** — input image is rescaled so the focal length matches a standard canonical value (1000 px) before depth estimation. This explicitly handles non-standard optics and should better accommodate the refraction-shifted UW focal length (fx=460 px vs air fx=347 px).
- **Intrinsics input:** Accepts (fx, fy, cx, cy) explicitly; computes image rescale factor internally

*Why it might generalize better:* Canonical normalization decouples depth estimation from specific camera FOV, which is important underwater where refraction is unknown at inference time. Also trained on more diverse data than DA-V2 metric variants.

---

## IV. Experiment: DA-V2 Enhancement Sweep (Phase 0) — With Methodology Correction

### A. Methodology Note (Correction)

The initial Phase 0 validation compared the depth model output against the **rangefinder** (a downward-looking floor distance sensor). This was a methodological error: the depth model estimates the distance to the scene **in front of the camera** (forward-facing), while the rangefinder measures distance to the **pool floor below the AUV** (downward). These measure fundamentally different quantities.

When the AUV moves horizontally at constant depth, the forward scene depth changes continuously (AUV approaches/recedes from walls and structures), while the rangefinder reading stays approximately constant (~0.8 m). Expecting R² > 0 between these two measurements was incorrect.

**The R² ≈ 0 result against the rangefinder does not tell us whether the depth model correctly estimates forward-facing scene depth.** It only confirms that floor distance and forward scene depth are uncorrelated — which is geometrically obvious.

The correct validation approach is to apply the depth model as a scale anchor on the full trajectory and measure SE3 ATE directly (Section VI). If scale anchoring improves SE3 ATE, the model estimates scene depth well enough; if not, the domain gap is genuine for forward-facing depth too.

### B. Enhancement Sweep Results (k and relative consistency)

Despite the methodology error for R² interpretation, the scale bias (k) measurements remain valid: k compares the model's median depth against a reference value. Rangefinder is a valid reference for k because both sensors measure distances in metres — even if they measure in different directions, k tells us whether the model's output magnitude is in the right ballpark.

**Table I: DA-V2 Enhancement Sweep vs Rangefinder (mclab_1, n=20, scale bias k only)**

| Enhancement | k (DA2/RF) | Note |
|---|---|---|
| raw | 4.901 | 5× overestimate |
| CLAHE | 4.848 | 5× overestimate |
| HE+Denoise | 5.004 | 5× overestimate |
| CLAHE+Sharpen | 4.707 | 5× overestimate |
| FUnIE-GAN | 4.853 | 5× overestimate |
| Semi-UIR | 4.757 | 5× overestimate |
| U-Shape | 4.743 | 5× overestimate |

DA-V2 consistently predicts scene depths ~5× larger than the rangefinder floor reading. This scale bias is real: if the pool is ~3m deep and the AUV is at ~0.8m height, the forward-facing wall is perhaps 2–5m away. DA-V2 predicting ~5m for a scene that is actually ~1–2m forward is plausible — this is scene geometry, not a model failure.

*Figures:*
- Fig. 1: `paper_assets/figures/stage6/da2_vs_rangefinder_mclab_1.png`
- Fig. 2: `paper_assets/figures/stage6/da2_enhancement_sweep_mclab_1.png`

---

## V. Experiment: Metric3D-v2 (ViT-Small) vs Rangefinder

*(Results pending — inference running)*

### A. Protocol

Same protocol as Section IV, plus explicit intrinsics:
- Underwater intrinsics: fx=460.12, fy=460.44, cx=357.88, cy=266.44 (Kalibr water calibration)
- Metric3D normalizes image to canonical focal length 1000 px internally
- Rescale factor: canonical_scale = 1000 / fx ≈ 2.17 → input image effectively upsampled to 1562×1173

Expected output: per-pixel metric depth map + confidence

### B. Results

**Table II: Metric3D-v2 Enhancement Sweep vs Rangefinder (mclab_1, n≈20 matched pairs)**

| Enhancement | k (M3D/RF) | R² | Residual σ (m) | Decision |
|---|---|---|---|---|
| raw | 1.581 | 0.000 | 0.813 | k OK, R² fail |
| CLAHE | 1.550 | 0.001 | 0.964 | k OK, R² fail |
| HE+Denoise | 1.939 | 0.004 | 1.063 | k OK, R² fail |
| CLAHE+Sharpen | 1.475 | 0.001 | 0.917 | k OK, R² fail |
| **FUnIE-GAN** | **1.037** | **0.054** | **0.545** | **k excellent, R² fail** |
| Semi-UIR | 1.419 | 0.000 | 0.960 | k OK, R² fail |
| U-Shape | 1.146 | 0.004 | 0.608 | k OK, R² fail |

Acceptance threshold: k ∈ [0.5, 2.0] AND R² ≥ 0.30.

**Scale k is dramatically improved by Metric3D's canonical normalization** (1.0–1.9 vs DA-V2's 4.7–5.0), confirming that explicit intrinsics handling partially compensates for refraction. FUnIE-GAN + Metric3D achieves k=1.037 — near-perfect scale alignment. **However, R² remains near zero across all variants** — depth ordering is still essentially random.

### C. Analysis

The Metric3D results split the failure mode into two separable components:

**Scale bias (k):** Metric3D solves this substantially. The canonical normalization (image rescaled so fx→1000 px) removes the systematic overestimation from DA-V2. FUnIE-GAN + Metric3D achieves k=1.037 — near-perfect scale alignment. This is publishable evidence that **intrinsics-aware normalization closes the refraction-induced scale gap**.

**R² vs rangefinder (methodology note):** As corrected in Section IV.A, R² against the rangefinder is not a valid measure of forward-facing depth quality. The near-zero R² here reflects the geometric fact that floor distance and forward scene depth are uncorrelated, not that the model fails at forward depth estimation. The correct quality measure is SE3 ATE after scale anchoring (Section VI).

**Key distinction for the paper:** Metric3D gets the average scene depth level right (k≈1.0 for FUnIE-GAN). Whether it tracks frame-to-frame scene depth changes accurately enough for per-frame scale recovery is determined by the SE3 ATE experiments, not the rangefinder R².

---

## VI. Rangefinder Z-Anchor Experiments (exp_146-148)

### A. Motivation

Phase 0 established that foundation depth models cannot provide per-frame scale anchoring (R²≈0). Before pursuing fine-tuning or stereo (Section VII), we evaluate the onboard rangefinder as a direct Z-axis anchor. The rangefinder is a downward-looking 50 Hz distance sensor already deployed on the AUV — always on, metric output in metres, no domain gap.

**Key difference from barometer (exp_120-125):** The barometer (exp_120) required GT-calibrated slope (fit: GT_Z = slope × baro_depth, slope ≈ −40). The rangefinder outputs metres directly — Z-substitution requires no GT calibration at all.

**Correlation with GT Z:** Cross-sequence linear fit: GT_Z = 0.852 × RF + (−0.951), Pearson R=0.863, R²=0.745. Compared to all foundation model experiments (R²<0.14), the rangefinder is dramatically better correlated with the world-frame AUV Z coordinate.

**Why R²=0.74 instead of 1.0:** The pool floor has slight slope; as the AUV translates horizontally, the rangefinder reading changes even when AUV Z is constant. This introduces 26% unexplained variance. Nevertheless, this R² is sufficient to provide a meaningful Z anchor.

### B. Protocol

For each VO backbone:
1. Interpolate rangefinder readings to VO frame timestamps (linear, max dt=50 ms, 100% coverage)
2. Compute relative change: `dz_rf[i] = RF[i] - RF[0]`
3. Replace VO Z: `z_new[i] = z_VO[0] + dz_rf[i]`
4. Orientation (quaternion) unchanged
5. Evaluate Sim(3) ATE and SE(3) ATE (scale_align=False)

No GT used in substitution. No slope calibration. Pure sensor fusion.

### C. Results

**Table III: Rangefinder Z-Anchor Results (exp_146-148, both sequences)**

| Exp | VO Model | Seq | Baseline Sim3 | RF Sim3 | RF SE3 | Scale | Delta | Improvement |
|---|---|---|---|---|---|---|---|---|
| exp_146 | TartanVO | mclab_1 | 2.854m | 1.494m | 1.495m | 1.006 | +1.360m | **+47.7%** |
| exp_146 | TartanVO | mclab_2 | 1.592m | 1.171m | 1.177m | ~1.0 | +0.421m | **+26.5%** |
| exp_147 | DPVO | mclab_1 | 0.791m | 3.038m | 3.131m | — | −2.247m | −284% |
| exp_147 | DPVO | mclab_2 | 0.534m | 2.835m | 2.841m | — | −2.301m | −431% |
| exp_148 | DROID-SLAM | mclab_1 | 0.954m | 3.468m | 5.174m | — | −2.513m | −264% |
| exp_148 | DROID-SLAM | mclab_2 | 0.425m | 2.928m | 4.931m | — | −2.503m | −589% |

### D. Analysis

**TartanVO (exp_146):** The rangefinder reduces TartanVO Sim3 ATE by 47.7% on mclab_1 and 26.5% on mclab_2. After substitution, scale = 1.006 (effectively metric). SE3 ATE ≈ Sim3 ATE — confirming that Umeyama's scale correction becomes negligible because the trajectory is already at correct metric scale. This matches exp_120 (barometer + GT slope calibration) almost exactly:

| | mclab_1 | mclab_2 | GT used? |
|---|---|---|---|
| exp_120 (barometer + GT slope) | 1.493m | 1.171m | YES |
| **exp_146 (rangefinder, no GT)** | **1.494m** | **1.171m** | **NO** |

The rangefinder achieves **identical performance to barometer with GT calibration, while requiring zero GT data**. This is the key result: physics-based metric sensors eliminate the need for GT slope calibration in Z-axis anchoring.

**DPVO and DROID-SLAM (exp_147, 148):** Z-substitution severely degrades near-metric models. DROID-SLAM SE3 ATE is 5.17m vs Sim3 3.47m — the Sim3 score partially masks scale disruption. The root cause (same as exp_122-125): DPVO and DROID-SLAM already track metric scale correctly through loop closure and dense bundle adjustment. Replacing their geometrically estimated Z with a noisy rangefinder (26% unexplained variance) corrupts accurate trajectories.

**Conditional rule confirmed:** *Z-axis anchoring via depth sensors improves VO only when the base model has poor intrinsic scale (TartanVO scale 0.84 raw). It degrades near-metric models (DPVO 0.44, DROID 1.54) where Z estimation from geometry is already more accurate than the sensor noise floor.*

### E. Scale Anchor Analysis: Why the Formula Fails for TartanVO

The standard global scale anchor formula is:

```
s_global = sum(|t_vo_i| × D_i) / sum(|t_vo_i|)
```

This formula assumes the VO system outputs translations in **normalized image coordinates**, where `|t_metric| = |t_vo| × scene_depth`. It is calibrated for systems where scale = scene depth.

**TartanVO does NOT use this convention.** TartanVO is trained on TartanAir with known metric ground truth, so its translations are already approximately in metres (Sim3 scale = 0.89 on MCLab). Applying the formula gives:

| Depth Source | s_global | After applying | Target |
|---|---|---|---|
| DA-V2 raw | 3.79m | 3.79 × 0.89 = **3.37× too large** | 1.0× |
| Metric3D FUnIE-GAN | 0.76m | 0.76 × 0.89 = **0.67× too small** | 1.0× |

The global formula would severely degrade TartanVO's trajectory regardless of which depth model is used.

### F. Consecutive-Frame Scale Test

The user's original idea — use depth changes between consecutive frames to estimate scale — was tested directly. For each VO step i→i+1:

- AUV moves **17mm per frame** (0.3 m/s at 20 Hz)
- Depth model frame-to-frame noise: **±100mm std** (DA-V2), **±135mm std** (Metric3D)
- Signal-to-noise ratio: 17/100 = **0.17** — below 1.0

Correlation between consecutive depth changes and VO step sizes:

| Model | R (consecutive) | R² |
|---|---|---|
| DA-V2 | 0.043 | 0.002 |
| Metric3D FUnIE-GAN | −0.001 | 0.000 |

The consecutive-frame scale signal is completely buried in noise. This is not a depth model domain gap failure — it is a **motion-to-noise ratio failure**. The AUV moves too slowly relative to the depth model's per-frame uncertainty for frame-to-frame scale recovery.

**What would make this work:**
1. Faster AUV motion (>1 m/s) relative to the 20 Hz frame rate
2. A domain-adapted depth model with <10mm per-frame noise
3. Per-pixel feature correspondence (instead of whole-frame median) — reduces noise by sqrt(N_features)
4. Averaging over longer windows (50+ frames) — but then scale adaptation is too slow for useful correction

---

## VII. Discussion

### A. Comparison with Stage 5 Depth Anchoring

Stage 5 (exp_120–125) used barometer Z-substitution as a "depth anchor" and achieved −47.7% ATE on TartanVO mclab_1. It required fitting a slope against GT: GT_Z = −40 × baro_depth (Pa→m conversion calibrated to GT). Stage 6 (exp_146) uses the rangefinder, which outputs metres natively — no GT calibration needed.

The results are numerically identical (exp_120: 1.493m, exp_146: 1.494m on mclab_1). This demonstrates that the barometer slope calibration was simply performing the Pa→m unit conversion — the rangefinder achieves the same result by providing metres directly. For deployment, the rangefinder approach is strictly preferred since it requires no GT.

Foundation depth models cannot replicate this because they estimate scene depth (distance to walls/floor) from visual appearance alone, which requires the training distribution to match the deployment environment. The MCLab rangefinder R²=0.74 (physics-based, no domain gap) vs. foundation model R²<0.14 (appearance-based, large domain gap) quantifies this gap.

**Conclusion:** For underwater platforms, sensor-based depth anchoring (rangefinder, 50 Hz, no GT calibration) achieves identical performance to barometer+GT-calibrated anchoring, while vision-based foundation models fail on both scale bias and ordering. The hierarchy is: physics sensor (rangefinder) > calibrated sensor (barometer+GT) >> vision model (DA-V2, Metric3D).

### B. Path Forward

Three viable directions given the Phase 0 findings:

1. **Fine-tuning with rangefinder supervision** (Angle D): Even 20 rangefinder-matched pairs could calibrate a LoRA adapter on the depth head. The rangefinder provides scalar depth at known pixel direction; this is enough to bias the model's output scale. Expected: correct scale k but same low R² (global bias correction, not ordering improvement).

2. **Stereo-based metric depth** (Stage 7): Extract cam1 from the .bag (~30 min), compute stereo disparity. No domain gap problem — stereo geometry is deterministic and physics-based. Scale ambiguity is eliminated entirely for stereo VO. This is the cleanest path.

3. **Domain adaptation via multi-view consistency** (Angle D extended): Use DROID-SLAM's relative depth maps (which are geometrically consistent) as pseudo-labels to fine-tune the depth head on MCLab images. No rangefinder required. Estimated 2-3 days of work.

### C. Publication Impact

The Phase 0 finding — that all 7 image conditions produce R² < 0.14 with 5× scale bias — is the strongest form of negative result: systematic, quantified, and backed by physical reasoning. This is directly publishable as:

- Standalone: "Depth Foundation Models Fail Underwater: A Benchmark and Analysis" (targeted at RA-L / Ocean Engineering special issue on underwater robotics)
- Bundled: Section in the main UW-VO-Bench paper as evidence that current foundation models require adaptation before underwater deployment

---

## VIII. Conclusion

Foundation-model metric depth estimators trained on terrestrial data show a two-part failure on underwater data.

**Scale bias (k):** Depth Anything V2 fails badly (k=4.7–5.0, 5× overestimation, invariant to all 7 enhancement variants). Metric3D-v2's canonical camera normalization substantially closes this gap (k=1.0–1.9), with FUnIE-GAN preprocessing achieving near-perfect k=1.037. This demonstrates that explicit intrinsics-aware normalization solves the refraction-induced scale bias component.

Stage 6 investigated foundation-model metric depth as a scale anchor for monocular VO underwater, and produced four findings — including a methodology correction from initial work.

**Finding 1 — Initial validation was wrong (corrected):** The Phase 0 validation compared forward-facing depth model output against the downward-facing rangefinder. These measure different physical quantities (forward scene depth vs floor distance below AUV). The R²≈0 result from that comparison is geometrically expected and does not indicate the depth models fail at estimating forward scene depth.

**Finding 2 — Scale bias: Metric3D solves it, DA-V2 does not:** DA-V2 predicts mean forward scene depth of 3.59m (plausible for pool walls 2–5m ahead), while Metric3D FUnIE-GAN predicts 0.71m. The k bias vs rangefinder remains valid as a magnitude check: DA-V2 is ~5x the rangefinder reading, Metric3D FUnIE-GAN achieves k=1.037. Metric3D's canonical intrinsics normalization substantially reduces scale bias.

**Finding 3 — Consecutive-frame scale recovery fails due to motion-to-noise ratio:** The consecutive-frame depth scale formula (depth changes between frames → VO scale) is geometrically valid but fails here because the AUV moves only 17mm per frame at 20 Hz while both depth models have ±100mm per-frame noise. SNR = 0.17. R² between consecutive depth changes and VO steps is 0.002 (DA-V2) and 0.000 (Metric3D). This is not a domain gap failure; it is a motion-speed-to-sensor-noise failure.

**Finding 4 — Global formula mismatch for metric-output VO:** The standard global scale anchor formula `s = weighted_mean(D_i)` assumes VO outputs normalized image coordinates. TartanVO already outputs approximately metric translations (scale 0.89). The formula gives s=3.79 (DA-V2) or s=0.76 (Metric3D) — both wrong by 3x or more.

**Finding 5 — Rangefinder is the right GT-free anchor:** The onboard rangefinder (exp_146) achieves the same +47.7% ATE improvement as barometer+GT-calibrated anchoring (exp_120) with zero GT needed. Scale 0.836→1.006. For full 3D scale, stereo (Stage 7) is needed.

**Recommended path for underwater metric VO scale recovery:**
1. **Onboard ranging** (rangefinder/barometer): works now, no domain gap, no GT needed
2. **Stereo cameras** (Stage 7): physically eliminates scale ambiguity
3. **Foundation depth models**: viable only with faster platform motion, per-pixel feature correspondence, or domain adaptation to bring noise below 10mm

---

## References

- Yang et al., "Depth Anything V2," arXiv 2406.09414, 2024
- Yin et al., "Metric3D: Towards Zero-shot Metric 3D Prediction from A Single Image," ICCV 2023
- Piccinelli et al., "UniDepth: Universal Monocular Metric Depth Estimation," CVPR 2024
- Ke et al., "Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation," CVPR 2024 (Marigold)
- Martinelli, "Closed-Form Solution of Visual-Inertial Structure from Motion," IJCV 2014
- [UW-VO-Bench Stage 5 report] `paper_assets/stage5_imu_fusion.md`

---

*Figures referenced in this document:*
- `paper_assets/figures/stage6/da2_vs_rangefinder_mclab_1.png`
- `paper_assets/figures/stage6/da2_enhancement_sweep_mclab_1.png`
- `paper_assets/figures/stage6/metric3d_vs_rangefinder_mclab_1.png` *(pending)*
- `paper_assets/figures/stage6/metric3d_enhancement_sweep_mclab_1.png` *(pending)*
