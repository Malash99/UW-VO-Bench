# Stage 6 Brainstorm — Foundation-Model Depth as a Scale Anchor for Monocular Underwater VO

**Status:** planning document, not a paper draft.
**Author:** A. Malash
**Date:** 2026-05-08
**Goal:** identify the strongest publishable contributions Stage 6 could make using monocular metric-depth foundation models (Depth Anything V2, Marigold, Metric3D, UniDepth, etc.) on top of the frozen VO outputs from UW-VO-Bench.

---

## 1. Motivation in one paragraph

Stage 5 demonstrated that **post-hoc IMU fusion is structurally unable to recover monocular VO scale on AUV depth-keeping data** (Martinelli 2014 unobservability). The natural follow-up is to abandon the kinematic argument entirely and recover scale from a **completely different signal: per-frame metric depth predicted by a vision foundation model.** Since 2024, depth foundation models trained on ~100M images output metric depth in absolute meters, not just relative depth — making them a candidate for the scale anchor we need. Whether they generalise to underwater is itself a research question and a contribution.

---

## 2. Candidate models (2025-2026 state of the art)

| Model | Year | Release | Metric? | UW-trained? | Inference cost |
|---|---|---|---|---|---|
| Depth Anything V2 (Metric) | 2024 | open, Apache | ✅ | partial — some natural scenes | ~30 ms / 720×540 on RTX 5060 Ti |
| Marigold (LDM-based) | 2024 | open, MIT | relative + scale-rec | ❌ | ~3 s / image (10-step DDIM) |
| Metric3D-v2 | 2024 | open | ✅ | mostly outdoor air | ~80 ms |
| UniDepth-v2 | 2024 | open | ✅ + intrinsics-aware | ❌ | ~120 ms |
| ZoeDepth | 2023 | open | ✅ | ❌ | ~50 ms |

**Best first pick: Depth Anything V2 Metric (large) — fastest deployable, strongest air-domain accuracy, easy to finetune.** Marigold as a second comparison for the slow-but-careful angle.

---

## 3. Publishable angles, ranked by paper strength

### A. (Strongest, lowest risk) "Depth-Anchored Monocular VO: Where Visual-Inertial Fails"

**Pitch.** Direct comparison: Stage 5 (IMU fusion) fails on AUV depth-keeping motion due to fundamental observability. Foundation depth models recover scale because they bypass the kinematic argument entirely. Same dataset, same VOs, complementary failure modes.

**Method.** For each VO frame $i$, run Depth Anything V2 to obtain per-pixel metric depth $\hat D_i(u,v)$. The VO's monocular triangulation gives an internal "depth in VO units" for the same pixels (recoverable from any standard VO; for DPVO/DROID it is in their patch graph). The scale ratio
$$
\hat s_i = \mathrm{median}_{(u,v)}\; \frac{\hat D_i(u,v)}{D^\text{vo}_i(u,v)}
$$
aggregated over all frames (median or RANSAC) gives a global scale. Apply $\mathbf p_i^\text{metric} = \hat s\,\mathbf p_i^\text{vo}$.

**Experiments.**
- 3 VOs × 2 seqs × {Depth Anything raw, Depth Anything finetuned on UW data, Marigold} = 18 entries (exp_140–149 + 150–157).
- Baseline: Stage 5 results (already done).
- Cross-comparison with ORB-SLAM3 mono-inertial (exp_040) and DROID-SLAM (exp_010, near-metric).

**Expected result.** TartanVO scale gap (~10 %) is closed → mean ATE drops from 2.22 m to <1 m (better than Stage 5's 1.49 m and much better than ORB-SLAM3 mono-inertial's 1.25 m). DPVO/DROID see modest improvement (already near-metric). The headline plot is a 3-bar group: raw VO, Stage 5 fusion, Stage 6 depth anchor.

**Venue.** RA-L or IROS direct.

**Risk.** Depth Anything is out-of-domain underwater; predictions may be biased. Bias is acceptable as long as the *ratio* $\hat D / D^\text{vo}$ is consistent across frames (i.e. the foundation model is biased but not noisy). This is empirical — measure it before claiming the result.

**Effort.** ~3 days. Reuses everything from Stage 5 plus a 50-LOC depth-anchor module.

---

### B. "Underwater Domain Gap of Depth Foundation Models — A Benchmark"

**Pitch.** Foundation depth models generalise from air to many domains. *How well* do they generalise to underwater, where the imaging model itself changes (refraction, attenuation, scattering)? Quantify it.

**Method.**
- Run 4 foundation depth models (Depth Anything V2 metric, Marigold, Metric3D, UniDepth) on cam0 frames of mclab\_1+2.
- For each frame, compare predicted depth at sparse points against:
  - Rangefinder (gives altitude, ground-truth distance to floor, 1 D)
  - Stereo cam0+cam1 triangulation (after extracting cam1)
  - SfM-COLMAP triangulation on ReAqROVIO trajectory (used as GT in our benchmark)
- Report relative error, scale bias, and coverage as a function of:
  - Distance (depth from camera) — does close-range depth work? far-range?
  - Image quality — clear pool vs. low-light frames vs. dumbbell-style very dark frames
  - Texture density — feature-rich tile floor vs. blank water

**Experiments.** ~4 models × 2 seqs × 5 quality bins = 40 cells.

**Expected result.** A clear "operating envelope" for each model — e.g. Depth Anything is reliable to 2 m / 50 lux but degrades beyond. A natural finding: refraction-induced focal-length shift (fx 347→460 underwater) makes raw foundation depth biased by a factor of 460/347 ≈ 1.33 in absolute units; this is a *systematic, correctable bias* and motivates angle C.

**Venue.** Ocean Engineering, IEEE J. Oceanic Eng., or T-RO benchmark track.

**Effort.** ~1 week + cam1 extraction time.

---

### C. "Refraction-Aware Depth Foundation Models for Underwater Imagery"

**Pitch.** Depth Anything assumes a pinhole camera. Underwater equidistant fisheye + refraction breaks that assumption. Develop a correction.

**Method.**
- Fundamentally: the foundation model is conditioned on (or implicitly learns) a fixed focal length. When the actual focal length shifts (air→water), depth predictions scale inversely.
- **Concrete claim** (testable): pre-compute the refraction-induced effective focal length $f_\text{eff}$ from Snell's law + known port geometry, then apply a multiplicative correction $\hat D_\text{corrected} = \hat D \cdot f_\text{eff}/f_\text{air}$.
- Or train a thin adapter (single linear layer or LoRA on Depth Anything's output head) using rangefinder readings as supervision.

**Experiments.** Depth Anything raw vs. + Snell correction vs. + LoRA adapter, on mclab + dumbbell + (later) fjord.

**Expected result.** 30–50 % reduction in depth bias; mostly a correction of the systematic error identified in angle B.

**Venue.** Workshop at CVPR/ICCV underwater session, or T-PAMI short.

**Effort.** ~2 weeks (LoRA training requires careful ablation).

---

### D. "Self-Supervised Underwater Depth Fine-Tuning via VO Multi-View Consistency"

**Pitch.** Most strongest. Use the frozen VO outputs themselves to supervise Depth Anything fine-tuning — no GT depth needed.

**Method.**
- For each consecutive frame pair $(i, j)$ with VO-predicted relative pose $T_{ij}^\text{vo}$ (assumed scale-correct after Stage 6 angle A's anchoring), reproject pixel $u_i$ from frame $i$ to frame $j$ using foundation-predicted depth $\hat D_i(u_i)$ and $T_{ij}$.
- Compute photometric error between $I_i(u_i)$ and $I_j(\pi(T_{ij}\cdot \hat D_i(u_i) \cdot \mathbf K^{-1}u_i))$.
- Backprop into Depth Anything (LoRA adapter on output head) to minimise photometric error.
- This is the same training objective as monocular self-supervised depth (Monodepth2), but with a *pre-trained* foundation model and a *frozen* VO providing the pose.

**Experiments.** Train LoRA on mclab\_1, evaluate on mclab\_2 + dumbbell + fjord.

**Expected result.** Depth predictions specific-to-underwater after a few hundred fine-tuning steps. Generalises across underwater venues (pool → fjord). Anchor scale recovery improves correspondingly.

**Venue.** Top-tier — CVPR / ICRA. Strong novelty: "foundation depth + frozen VO = self-supervised UW depth without any GT depth sensor."

**Effort.** ~3 weeks (training, ablation, fjord eval).

---

### E. "Hybrid IMU + Foundation Depth Fusion in a Factor Graph"

**Pitch.** IMU contributes high-rate but unobservable scale; foundation depth gives observable but slower scale. Combine them.

**Method.**
- Factor graph (or RTS smoother on top of the existing RI-EKF code in `src/fusion/`):
  - IMU pre-integration factors (already implemented in `imu_preintegration.py`).
  - Depth Anything per-frame metric scale factor: $\hat s_i$ as a soft anchor on the trajectory length.
  - Optional: barometer Z factor (already shown to help in Stage 5 exp\_120 for poor-scale VO).
- Solver: Levenberg-Marquardt with our existing GTSAM-free RTS smoother infrastructure.

**Experiments.** Compare Stage 5 RI-EKF, Stage 6 depth anchor, and Stage 6E hybrid. The hybrid should beat both on aggregate metrics.

**Expected result.** Hybrid wins by a few %. The interesting finding may be *when* IMU helps within the hybrid (the gyro rotation is reliable; only the accel/scale link is broken).

**Venue.** RA-L or IROS.

**Effort.** ~1 week (factor graph is small, mostly bookkeeping).

---

### F. (Stretch) "Foundation Depth as the New Front-End: VO from Depth Maps Alone"

**Pitch.** Skip the VO networks entirely. Use foundation depth maps + classical relative-pose estimation (ICP / point-to-plane) as a pure VO pipeline. Compare with TartanVO/DPVO/DROID-SLAM.

**Method.** Per frame, predict metric point cloud → register consecutive frames via point-to-plane ICP with robust kernels.

**Experiments.** Evaluate alongside our existing benchmark (3 VOs + 2 VIOs, same metrics).

**Expected result.** Probably worse than DROID-SLAM (which has dense BA) but with two compelling properties: (1) zero training on any VO data — pure transfer from foundation depth, (2) inherently metric — no scale ambiguity by construction.

**Venue.** Strong if it works, modest if not. CVPR / ICCV.

**Effort.** ~2 weeks.

**Risk.** May fail catastrophically; fits the project's "honest negative results" pattern though.

---

## 4. Recommended path: a Stage 6 paper that bundles A + B + E

A single paper section / standalone paper combining:
- **Section I:** the Stage 5 negative result (already written) as motivation
- **Section II–III:** angle A (depth anchor) + angle B (UW domain gap benchmark) — the core contribution
- **Section IV:** angle E (IMU+depth hybrid) — the practical "best-of-both-worlds" result
- Defer angles C, D, F to follow-up papers (each is a paper on its own merits).

This bundle has:
- a clear motivation (Stage 5 doesn't work)
- a clear method (depth anchor)
- a clear benchmark (UW domain-gap study)
- a clear "best result" (hybrid IMU+depth)
- ~6 weeks of work for a single first-author paper at RA-L or IROS

---

## 5. Risks and how to retire them early

| Risk | Mitigation | When to know |
|---|---|---|
| Depth Anything UW depth is noise, not just biased | First sanity test: predict depth at first 100 mclab\_1 frames; compare with rangefinder; if R² > 0.5, proceed. | Day 1 |
| Refraction-induced focal-length shift kills raw model | Apply pinhole-equivalent intrinsics correction (use undistorted images at f=460) | Day 1 |
| Computation cost is prohibitive for 7773 frames | Subsample to keyframes (every 5th frame); inference at 0.5 Hz adequate for a scale anchor | Day 2 |
| Per-frame scale estimates have unbounded variance | RANSAC + Huber + temporal smoothing across 100-frame windows | Day 3 |

---

## 6. Concrete next sprint (if approved)

**Day 1:** Smoke test Depth Anything V2 metric on mclab\_1 frames 0, 100, 1000, 5000. Plot predicted depth vs. rangefinder. Decide: does this signal exist?

**Day 2–3:** Build `src/fusion/depth_foundation.py`, mirror of `depth_anchor.py`, with the median-ratio scale estimator (angle A only).

**Day 4:** Run on 3 VOs × 2 seqs (exp\_140–145). Plot bar-chart comparison with Stage 5.

**Day 5:** Write angle A as a paper section (or append to existing `paper_assets/stage5_imu_fusion.md` as a "Stage 6 preview").

**Week 2+:** Domain-gap benchmark (angle B) and hybrid (angle E).

---

## 7. Out of scope for Stage 6 (explicitly)

- Training a new VO front-end (violates project Rule 1).
- Tightly-coupled VIO with foundation depth (would need surgery on a VO front-end, also violates Rule 1).
- Any GAN / diffusion-based image enhancement on top of depth (Stage 2 territory).
- Real-time deployment on the AUV onboard (deferred to a separate engineering paper).
