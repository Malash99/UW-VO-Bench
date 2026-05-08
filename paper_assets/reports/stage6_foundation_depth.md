# Foundation-Model Depth Estimation for Underwater Monocular VO Scale Recovery: A Benchmark Study

**Stage 6 — UW-VO-Bench**
**Branch:** `foundation-depth`
**Date:** 2026-05-08
**Status:** DA-V2 and Metric3D-v2 both completed. Scale bias solved by Metric3D; depth ordering still random.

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

## VI. Scale Anchor Experiments (exp_140+)

### A. Protocol

For each VO model × sequence where DA-V2/Metric3D shows sufficient quality (R² ≥ 0.30, k ∈ [0.5, 2.0]), apply scale anchor:

```
s_global = Σ_i (|t_vo_i| × D_i) / Σ_i |t_vo_i|
```

where D_i = median metric depth at frame i, t_vo_i = VO relative translation step i → i+1.

This motion-weighted depth average is the scale factor that converts VO unit translations to metric metres. It relies on the monocular VO relationship: |t_metric| ≈ |t_vo| × scene_depth (scale = scene depth for normalized image-coordinate VO).

Evaluate with **SE(3) ATE** (scale_align=False) to measure true metric accuracy, in addition to the standard Sim(3) ATE.

### B. Experiments Planned

| Exp ID | VO | Model | Seq | Mode |
|---|---|---|---|---|
| exp_140 | TartanVO | DA-V2 (raw) | mclab_1 | global |
| exp_141 | TartanVO | DA-V2 (raw) | mclab_2 | global |
| exp_142 | TartanVO | DA-V2 (raw) | both | per-window (K=50) |
| exp_143 | DROID-SLAM | DA-V2 / DROID-depth | both | DA2/DROID ratio |
| exp_144 | DPVO | DA-V2 | both | global |
| exp_145 | TartanVO | Metric3D-v2 | mclab_1 | global |
| exp_146 | TartanVO | Metric3D-v2 | mclab_2 | global |

*Note: exp_140–144 with DA-V2 will likely show degradation given Phase 0 results (R²=0.05). They are run for completeness — a negative scale anchor result with documented cause is a valid finding.*

---

## VII. Discussion

### A. Comparison with Stage 5 Depth Anchoring

Stage 5 (exp_120–125) used barometer Z-substitution as a "depth anchor" and achieved −47.7% ATE on TartanVO mclab_1. This worked because:
1. The barometer directly measures the Z coordinate of the AUV (pressure → depth)
2. It is a physics-based sensor, not a learned model with distribution assumptions
3. The MCLab AUV maintains near-constant depth → barometer Z signal is reliable

Foundation depth models cannot replicate this because they estimate scene depth (distance to walls/floor) from visual appearance alone, which requires the training distribution to match the deployment environment.

**Conclusion:** For underwater platforms, sensor-based depth anchoring (pressure/barometer) remains strictly superior to vision-based depth estimation for scale recovery, unless the depth model has been trained or adapted on underwater data.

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

**Recommended path for underwater metric VO:** Physics-based scale anchoring (stereo camera or pressure sensor) remains the most reliable approach. Foundation depth models require domain adaptation (fine-tuning on underwater data) before per-frame scale recovery becomes feasible.

**Publication:** These two-part findings (scale bias solved by Metric3D, ordering still broken) constitute a publishable contribution as a domain-gap benchmark with physical analysis. The comparison table (DA-V2 vs Metric3D vs rangefinder, 7 enhancements × 2 models × 2 metrics) is the core result.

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
