# Stage 9 Phase A PoC — Metric-Depth Distillation: Full Architecture Explainer + Plan

> **Where this design came from (honesty note):** This architecture is **Claude's proposal from
> 2026-06-12**, NOT the original pre-plan. The pre-plan (fine-tune TartanVO's pose head) had a flaw
> discovered during feasibility checking: TartanVO's pose head only sees **optical flow**, never the
> images — and optical flow is geometrically **scale-blind** (the same pixel motion can come from
> slow-and-near or fast-and-far). A student that cannot see the images is handicapped at the exact
> skill we are testing. The user approved switching to the depth-distillation design below.

---

# PART 1 — The big picture in one paragraph

We want to prove that a **single-camera (monocular) network can output real-world metric scale** if,
during training only, it learns from a sensor that physically measures scale. Our privileged sensor
is the **stereo camera pair**: two cameras 0.30 m apart are a built-in ruler — geometry converts
their image differences into **true depth in meters**. We train a mono network to predict that
metric depth from ONE image. At test time, the network sees only one camera, predicts metric depth,
and that depth is used to **fix the scale** of a normal VO trajectory. If it works where an
identical-but-scale-denied control network fails, the gate is passed (GO).

---

# PART 2 — The cast of components (term → plain words → role here)

### 1. Stereo matching / SGBM → the "ruler" that makes training labels
- **Term:** *Semi-Global Block Matching (SGBM)* computes **disparity** — how many pixels a point
  shifts between the left and right image. Depth follows from `Z = f·B / disparity`
  (focal length × baseline ÷ disparity). For us: `Z = 320 × 0.30 / disp = 96/disp` meters.
- **Plain words:** hold a finger in front of your face, close one eye then the other — the finger
  jumps. Near things jump a lot, far things barely move. Because we know exactly how far apart the
  two "eyes" are (0.30 m), the jump size tells us the distance **in meters**. No learning involved —
  pure geometry. This is classical, decades-old, reliable.
- **Role here:** runs on our osl12 stereo pairs to produce a **metric depth map for every training
  image**. These maps are the **training labels** — the privileged information. Note: at TEST time
  there is no SGBM and no right camera. Stereo exists only in training.

### 2. Depth Anything V2 Small → the student's "brain" (starting point)
- **Term:** a *monocular depth estimation foundation model* — a neural network pre-trained on tens
  of millions of images to predict a depth map from a single image. We **fine-tune** it (continue
  training from its pretrained weights instead of starting from zero).
- **Plain words:** this network already knows how to guess "what is near, what is far" from one
  photo, the way you can with one eye closed — it learned that from a huge pile of images. What it
  does NOT know is the *absolute* distances in OUR underwater world. Fine-tuning teaches it that
  last step using our SGBM labels.
- **Why not train from scratch:** a fresh network might fail to learn anything on 18k images, and
  then we couldn't tell "distillation doesn't work" from "our net was too weak". Starting from a
  proven brain removes that ambiguity. (Stage 6 already used this exact model family, so the project
  knows it.)
- **Why the Small size:** fits comfortably in the 16 GB GPU for training.

### 3. The TREATMENT student vs the CONTROL student → the actual experiment
- **Term:** *treatment* and *control* arms differ in exactly ONE variable (the rest — architecture,
  data, schedule, seed — identical), so any outcome difference is attributable to that variable.
- **The one variable = the loss function:**
  - **Treatment (metric loss):** the network is graded on predicting depth **in meters**
    (`L1(d_pred, d_label)`). Metric scale flows in.
  - **Control (scale-invariant loss):** before grading, both prediction and label are divided by
    their own median — so only the *relative pattern* of near/far is graded, never the absolute
    size. **The control is architecturally denied metric information**; it cannot learn scale even
    in principle.
- **Plain words:** two identical students study the same textbook; one textbook has the distances
  printed in meters, the other has all numbers replaced by "2× nearer than average / 3× farther
  than average". Both can learn the shape of the world; only one can learn its size.
- **Why we need the control:** if the treatment looks metric, a skeptic says "maybe ANY network
  trained on this narrow sim looks metric" (memorized priors). The control answers that: it is the
  same network on the same sim — if IT can't produce scale and the treatment can, the scale
  provably came through the metric supervision channel.

### 4. DROID-SLAM (frozen) → the trajectory backbone
- **Term:** a learning-based monocular *SLAM* system, used **frozen** (zero-shot, not retrained).
  It outputs a trajectory AND its internal per-frame *disparity/depth maps* — both in the same
  arbitrary "gauge" (internal unit).
- **Plain words:** DROID is an excellent navigator that draws the **shape** of the path beautifully
  but with a made-up unit — its map might say "the path is 14 blops long" without knowing what a
  blop is in meters. Crucially, its depth maps use the SAME blops. Already one of this project's
  canonical baselines (exp_010).
- **Role here:** provides the trajectory whose scale our student must fix.

### 5. The scale anchor → where student meets trajectory
- **Term:** per-window ratio anchoring: `s = median( D_student / D_droid )` over each ~50-frame
  window; multiply the trajectory's translations by `s` (rotations untouched).
- **Plain words:** the student says "that rock is 3.2 **meters** away"; DROID's internal map says
  "that rock is 0.8 **blops** away". Therefore 1 blop = 4 meters. Multiply DROID's whole path by 4 →
  a path in real meters. The median over thousands of pixels and many frames makes this robust to
  noise in any single pixel.
- **Why this exact formula (Stage 6 lesson):** Stage 6 tried a formula that assumed how VO outputs
  are scaled, and it came out 3× wrong. The ratio above makes no assumption — it compares depth to
  depth in the SAME gauge as the trajectory. This is the geometrically correct way.

### 6. Evaluation: scale ratio + SE(3) ATE → how we score the gate
- **Terms:** after anchoring, align predicted to ground-truth trajectory. *Umeyama Sim(3)
  alignment* reports the leftover **scale ratio s** (perfect = 1.0). *SE(3) ATE* is the position
  error **without** letting the alignment fix scale.
- **Plain words:** scale ratio answers "is the map the right size?" (1.0 = yes). SE(3) ATE answers
  "how far off are the positions, with the size error included?". We banned Sim(3) ATE as a gate
  metric because it silently repairs the size error — hiding exactly the thing we're measuring.
- **Pre-registration:** the pass/fail thresholds are written down BEFORE running anything (below),
  so we can't move the goalposts after seeing results.

---

# PART 3 — The full flow

```
══════════════════ TRAINING TIME (osl12 train seqs 0000–0008) ══════════════════

  stereo pair (L+R, 0.30 m apart)            <- privileged: exists only in training
        │  SGBM stereo matching (pure geometry, no learning)
        ▼
  METRIC depth labels (meters)               <- the "ruler" / privileged signal
        │
        ├──> TREATMENT student:  DAv2-Small fine-tuned,  loss in METERS
        └──> CONTROL student:    DAv2-Small fine-tuned,  loss after median-normalize
             (identical twins; one line of code differs)

══════════════════ TEST TIME (osl12 val seqs 0009/0010/0011 — incl. held-out day) ══

  LEFT camera only (mono!) ──┬──> DROID-SLAM (frozen) → trajectory + depth, in "blops"
                             │
                             └──> student → depth in METERS
                                        │
                  s = median( meters / blops )  per window
                                        │
                  trajectory × s  →  METRIC trajectory
                                        │
                  compare to GT:  scale ratio (→1?) + SE(3) ATE

══════════════════ THE VERDICT TABLE (one row per anchor source) ══════════════════

  exp_173  no anchor (raw DROID)            -> scale wrong   (proves problem exists)
  exp_174  DAv2 zero-shot (no distillation) -> ? (foundation baseline to beat)
  exp_175  CONTROL student                  -> must FAIL     (kills the confound)
  exp_176  TREATMENT student                -> scale ≈ 1?    ===== THE GATE =====
  exp_177  SGM stereo at test (privileged)  -> upper bound   (best anchoring can do)
```

**What each row proves:** 173 = the disease exists; 174 = what you get for free without our method;
175 = the placebo (must fail or the experiment is confounded); 176 = the treatment (the thesis);
177 = the ceiling (how good the anchor mechanism itself can be when scale is perfect).

**Pre-registered GO criteria** — on ALL 3 val seqs: exp_176 scale s ∈ [0.9, 1.1] AND exp_176
SE(3) ATE < exp_173 AND exp_175 fails (s outside [0.8, 1.25] or erratic) AND exp_176 ≥ exp_174.

---

# PART 4 — Why this design over the alternatives (considered and rejected)

| Alternative | Why rejected |
|---|---|
| TartanVO pose-head fine-tune (old pre-plan) | Pose head input = optical flow only → scale-blind input; 2.5 cm/frame motions → weak signal; a failed gate would be ambiguous (architecture vs science). |
| Scratch end-to-end pose network | "Can't learn at all" risk confounds "can't learn scale"; no literature safety net. |
| Fine-tune DROID/DPVO internals | Heavyweight; scale entangled in BA machinery; hard to build a clean one-variable control. |
| 3D foundation models (MASt3R/VGGT) | Powerful but heavy (ViT-L), Python-version conflicts (3.11 vs host 3.13), integration cost too high for a gate experiment. |
| **Depth distillation (chosen)** | Proven literature path (stereo-supervised monodepth ≙ privileged distillation); dense per-pixel supervision; immune to tiny per-frame motion; reuses Stage 6 anchor machinery; the SAME mechanism runs on real NTNU mono images in Step 3. |

---

# PART 5 — Implementation plan (technical)

New module `src/distill/` (host python env — torch cu132 + transformers + DROID all present):

1. `src/distill/labels_sgbm.py` — SGBM labels: cameras are parallel with pure 0.30 m lateral
   offset and fx=fy=320 (FOV 90°, 640×480) → already rectified; `Z = 96.0/disp`. Subsample every
   5th frame (~18k train / ~6k val labels) → `E:/UW-SIM-OUTPUT/holoocean/osl12/_depth_sgbm/`.
   Sanity-check labels against the sim's DVL beam ranges (sensors.csv) + visual spot-check;
   reject frames with <30 % valid disparity.
2. `src/distill/depth_dataset.py` — (left image, depth label) pairs over the manifest split.
3. `src/distill/train_depth_student.py` — fine-tune **Depth-Anything-V2-Metric-Indoor-Small-hf**
   (HF loading pattern from `scripts/run_da2_inference.py` lines 35–45). AdamW (encoder 5e-6 /
   head 5e-5), batch 8, ~10 epochs, early stop on val loss, fixed seed. `--mode metric|scalefree`
   = the one-line loss difference (masked L1 on meters vs masked L1 after per-image median
   normalization of both pred and target).
4. `scripts/run_droid_osl12.py` — adapt `scripts/run_droid_mclab.py` to osl12 (no undistortion;
   native pinhole) + dump per-keyframe disparity maps + timestamps.
5. `src/distill/anchor_droid.py` — per-window `s = median(D_student/D_droid)` (global-median as
   secondary); apply s to translations only (pattern: `src/fusion/depth_foundation.py:129`
   `apply_scale_da2`); same code path consumes all four anchor sources (174–177).
6. `src/distill/eval_phaseA.py` — depth metrics (AbsRel; per-image scale-factor distribution:
   treatment ≈ 1, control arbitrary) + trajectory metrics via `src/evaluation/metrics.py`
   (`umeyama_alignment` → s, `compute_ate(scale_align=False)`, `compute_rpe`) + plots via
   `src/utils/trajectory.py::plot_trajectory`; emits the 5×3 verdict table.

**Execution order (gated):**
1. SGBM labels + sanity checks (cheap; everything depends on label quality).
2. exp_173 DROID zero-shot on val (validates DROID on sim; records raw scale; produces disparities).
   Fallback if DROID misbehaves on sim: DPVO + patch depths.
3. Overfit-one-seq smoke for the treatment arm (loss ↓; that seq's scale-factor → 1).
4. Train treatment + control (identical except the loss line).
5. Depth-level eval (AbsRel + scale-factor distributions) — early gate read.
6. Anchor + evaluate exp_174–177 → verdict table vs pre-registered criteria → **GO/NO-GO**.
7. Document + commit: experiment_log.json (173–177), CLAUDE.md, memory, report
   `paper_assets/reports/stage9_phaseA_poc.md`, push. Also save THIS explainer into the repo as
   `paper_assets/reports/stage9_phaseA_architecture.md` for the user's reference.

**Verification:** SGBM labels pass DVL + visual checks; exp_173 runs with logged raw scale ≠ 1;
overfit smoke passes; final 5×3 table + verdict in `results/distill_poc/` + report committed.

**Risks:** SGBM noise on textureless patches (masked loss + ≥30 % valid threshold; probe-guaranteed
stereo health 2.25–4.39 makes labels viable) · DROID-on-sim (likely fine; DPVO fallback named) ·
sim-only conclusion (Phase A proves the mechanism in-domain; Phase B sensor-net teacher + Step 3
real NTNU remain — the report must say so) · VRAM (batch 8 fine; drop to 4 if needed).
