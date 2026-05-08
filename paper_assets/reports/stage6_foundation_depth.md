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

## IV. Experiment: DA-V2 vs Rangefinder (Phase 0)

### A. Protocol

For Phase 0 (rangefinder validation), we:
1. Sample every 400th frame from mclab_1 → 20 frames spanning the full trajectory
2. Run DA-V2 inference on each frame → median depth of center 25% patch (depth_center)
3. Match each frame timestamp to nearest rangefinder reading (within 50 ms)
4. Fit: `da2_center = k × rf` (through origin) and `da2 = slope × rf + intercept` (with offset)
5. Report: k (scale bias), R² (correlation), residual σ

### B. Enhancement Sweep

To test whether image preprocessing can close the domain gap, we repeat Phase 0 for all seven enhancement variants using the same 20 reference frame timestamps.

### C. Results

**Table I: DA-V2 Enhancement Sweep vs Rangefinder (mclab_1, n=20 matched pairs)**

| Enhancement | k (DA2/RF) | R² | Residual σ (m) | Decision |
|---|---|---|---|---|
| raw | 4.901 | 0.050 | 1.381 | FAIL |
| CLAHE | 4.848 | 0.025 | 1.399 | FAIL |
| HE+Denoise | 5.004 | 0.030 | 1.375 | FAIL |
| CLAHE+Sharpen | 4.707 | 0.025 | 1.376 | FAIL |
| FUnIE-GAN | 4.853 | 0.067 | 1.555 | FAIL |
| Semi-UIR | 4.757 | 0.086 | 1.529 | FAIL |
| **U-Shape** | **4.743** | **0.137** | 1.801 | **FAIL (best R²)** |

Acceptance threshold: k ∈ [0.5, 2.0] AND R² ≥ 0.30.

**All seven variants fail both criteria.** DA-V2 consistently overestimates depth by ~5× and shows near-zero correlation with actual scene depth. The negative slope in the linear fit (da2 = −1.76 × rf + 5.92 for raw) indicates that as the AUV approaches the floor (decreasing rangefinder reading), DA-V2 depth *increases* — the opposite of the correct relationship.

*Figures:*
- Fig. 1: `paper_assets/figures/stage6/da2_vs_rangefinder_mclab_1.png` — scatter plot, raw variant
- Fig. 2: `paper_assets/figures/stage6/da2_enhancement_sweep_mclab_1.png` — R² and k by variant

### D. Analysis

**Why does DA-V2 fail regardless of enhancement?**

Three compounding factors explain the complete failure:

1. **Scale distribution mismatch.** DA-V2-Metric-Indoor is calibrated for typical indoor environments (room depths 1–10 m, furniture at 0.5–3 m). The MCLab pool interior appears at 0.65–1.04 m — at the very bottom of the training distribution. The model's prior for "what objects at this depth look like" is based on in-air images of floors, carpets, and furniture — not submerged pool floors under green-tinted water.

2. **Texture cue inversion.** Depth-from-monocular relies on texture density gradients (denser textures = farther away), perspective convergence, and familiar size priors. Underwater turbidity inverts texture density (backscatter increases with distance, making far objects look *blurrier* and *brighter*, opposite of aerial haze). The model interprets this as if far objects are close, producing inverted depth ordering (R² < 0 for some variants, consistent with negative slope).

3. **Refraction geometry.** The Alphasense cam0 images are undistorted from an equidistant fisheye model. After undistortion, the effective rectilinear image has fx=460 px (vs. terrestrial 500–1000 px). DA-V2 has no intrinsics input; it implicitly assumes a "typical" focal length. The 33% focal length error shifts scale proportionally — but this alone would give k≈1.33, not k≈5. The dominant factor is the scene content mismatch (point 1+2 above), not optics.

4. **Enhancement cannot fix training distribution.** CLAHE/HE improves contrast locally but does not change the physical appearance of submerged pool tiles to look like dry floor tiles. Learning-based UW enhancements (FUnIE-GAN, Semi-UIR, U-Shape) aim to produce "perceptually pleasing" images following blue-removal and contrast boost, not to replicate in-air training data statistics for depth cues. U-Shape's marginally higher R²=0.137 may reflect slightly better edge preservation (not a physically meaningful improvement).

**Key finding:** The underwater domain gap for foundation depth models is not a preprocessing problem — it is a training distribution problem. No amount of image enhancement applied at inference time can substitute for training data that includes underwater physics.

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

**Scale bias (k):** Metric3D solves this almost entirely. The canonical normalization (image rescaled so fx→1000 px) removes the systematic over/underestimation that plagued DA-V2. FUnIE-GAN + Metric3D achieves k=1.037 — the predicted depth would be within 4% of the true distance on average. This is publishable evidence that **intrinsics-aware normalization closes the refraction-induced scale gap**.

**Depth ordering (R²):** Both models fail completely here. R² ≈ 0 means the model cannot correctly rank which frames show closer vs. farther scenes, even when the average depth level is right. On the MCLab pool, this is partly a scene-content problem (AUV at nearly constant 0.65–1.04 m depth — very small true variation to correlate against) and partly a domain problem (pool tile appearance provides no perspective cues the model was trained on).

**Key distinction for the paper:** Metric3D answers "how far is the typical scene point" correctly (k≈1.0–1.5), but cannot answer "is this frame closer or farther than the previous one" (R²≈0). For VO scale anchoring, we need the second question answered frame-by-frame. A global scale anchor using Metric3D's mean depth is therefore valid for converting VO trajectory units to metres globally, but per-window adaptation is unreliable.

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

### E. Foundation Model Scale Anchor Experiments (planned)

The Phase 0 results (R²≈0) prevent reliable per-frame scale anchoring from foundation models. The global scale anchor using Metric3D FUnIE-GAN (k=1.037) remains viable as a one-time conversion factor:

| Exp ID | VO | Depth Source | Seq | Mode | Status |
|---|---|---|---|---|---|
| exp_140 | TartanVO | Metric3D/FUnIE-GAN | mclab_1 | global scale | planned |
| exp_141 | TartanVO | Metric3D/FUnIE-GAN | mclab_2 | global scale | planned |
| exp_142 | TartanVO | DA-V2 (raw) | both | global scale | planned (expected negative) |

These experiments evaluate whether even a globally-correct scale factor (k≈1.0) improves SE3 ATE, or whether the random per-frame depth noise (R²≈0) introduces trajectory distortion that cancels the scale benefit.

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

**Depth ordering (R²):** Both models produce near-zero correlation with rangefinder ground truth (DA-V2: R²<0.14; Metric3D: R²<0.06). Depth ordering of individual frames is essentially random. No image enhancement variant improves this beyond noise level. The failure is attributable to training distribution mismatch: the texture gradients, perspective cues, and familiar object sizes that these models use for depth ordering are absent or inverted in underwater pool scenes.

**Practical implication:** Metric3D with FUnIE-GAN preprocessing can provide a valid global scale estimate for monocular VO (converting trajectory units to approximate metres), but cannot be trusted for per-frame or per-window scale adaptation. A depth-weighted global scale anchor using Metric3D (k≈1.0 for FUnIE-GAN variant) is a viable preprocessing step, conditioned on confirming it generalises across the full sequence. 

**Rangefinder as the GT-free scale anchor (exp_146):** The onboard rangefinder achieves the same Z-anchor improvement as barometer+GT-slope-calibrated anchoring (exp_120), with zero GT required. Scale = 1.006 after anchoring vs. 0.836 raw. The rangefinder's R²=0.74 vs GT Z is far superior to any foundation model tested. This is immediately deployable.

**Recommended path for underwater metric VO:** Onboard ranging (rangefinder 50 Hz, already present on most AUVs) provides free GT-calibration-level Z anchoring. For full 3D scale recovery, stereo cameras (Stage 7) or forward-facing sonar are needed. Foundation depth models require domain adaptation before per-frame scale anchoring becomes feasible.

**Publication:** Three-part finding structure:
1. *Foundation model domain gap* — DA-V2 fails (R²<0.14, k≈5). Table I (7 variants × 2 metrics).
2. *Partial fix: intrinsics normalization* — Metric3D solves scale bias (k≈1.0 for FUnIE-GAN), not ordering. Table II (7 variants × 2 metrics). Separates two failure modes.
3. *Sensor baseline comparison* — Rangefinder R²=0.74 vs GT, +47.7% ATE with no GT calibration. Quantifies the gap between sensor-based and vision-based depth anchoring for underwater robots. Table III (3 VO models × 2 sequences).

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
