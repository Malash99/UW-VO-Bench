# Technical audit of `uwvo_jirs.pdf` (paper v1.1) and of the code that produced its numbers

**Date:** 2026-09-01. **Branch:** `paper-jirs-v1` at `81b21a1`. **Scope:** (A) every number and claim in the PDF traced to the canonical results and to the stored trajectories; (B) the implementation audited for correctness: extraction, calibration, each estimator's configuration and wrapper, enhancement streams, scoring, anchoring, motion statistics; (C) scientific soundness of the arguments; (D) references.

**Method.** Re-ran `scripts/rescore_benchmark.py` into a scratch directory and diffed against the committed CSV; re-implemented Umeyama Sim(3)/SE(3) from scratch and re-scored 8 cells from the raw trajectory files; re-derived the motion statistics from the pGT and from the IMU; checked the gravity alignment and the anchored trajectories numerically against the pGT and the barometer; four independent read-only code audits (ORB-SLAM3, VINS-Fusion, DROID/DPVO + enhancement + extraction, TartanVO) with the dataset drive mounted. Nothing in the repo was modified. The internal referee report of 2026-08-27 (`review_v1_internal.md`) was not used as a source; items it raised are only noted where the fix did or did not land.

Verdict codes: **CONFIRMED** (reproduced numerically or by reading the executed code path), **PLAUSIBLE** (evidence strong but one link not directly reproducible), **NOT REPRODUCED** (claim not supported by the data/code).

---

## 0. What is verified correct (no fabrication, no hallucinated numbers)

These are the positive results of the audit. They matter as much as the findings below.

| Check | Result |
|---|---|
| Canonical CSV reproducible from stored trajectories | `rescore_benchmark.py` re-run → 88 rows, **0 differences** in status, ATE, scale, RPE, yield, counts. |
| Independent Umeyama re-implementation (written fresh, not the repo's) | DPVO, ORB-SLAM3, VINS-Fusion, TartanVO raw cells, both sequences: Sim(3) ATE, SE(3) ATE and ŝ agree with the CSV to 6 significant digits. |
| Manuscript numbers = macros = CSV | `verify_manuscript_numbers.py` exits 0 (122 numeric tokens, 0 unaccounted). Every table cell, every macro and all five figures were cross-checked against the CSV by hand; no hand-typed result number remains. |
| Counts in the text | 70 cells, 58 pass, 12 fail; ORB-SLAM3 8 fail (5 learned, 3 classical), VINS-Fusion 4 fail (3 learned, 1 classical); 30/36 poses for exp_044/045; 79 % MC-2 coverage. All CONFIRMED. |
| Gates as described | Time yield (gaps > 1 s uncovered, threshold 0.5), collapse (ŝ < 0.01 or Sim(3) ATE ≥ 0.9 × pGT spread), scale flag outside [0.1, 10]: code matches the text; every FAIL cell was checked against the rule that the text says triggered it. |
| ORB-SLAM3 configuration | `IMU.T_b_c1` = inverse of Kalibr `T_cam_imu` (max diff 5e-10, i.e. the correct direction); KannalaBrandt8 with the underwater Kalibr values to full precision; IMU CSV gyro-then-accel in ns as the EuRoC loader expects; noise = Kalibr file, no inflation; IMU continuous (no gaps > 20 ms), starts before the first image; stock binary, no source patches (`git diff` empty); enhanced frames fed **distorted**, as the fisheye model requires. |
| VINS-Fusion configuration | `body_T_cam0` = inverse of `T_cam_imu` (max diff 4e-11); KANNALA_BRANDT with k1..k4 mapped to k2..k5 in the right order; `td = +0.0017656` has the correct sign (Kalibr's file states t_imu = t_cam + shift, same as VINS); `estimate_extrinsic 0`; noise = Kalibr, no inflation; parameters otherwise identical to the EuRoC mono-IMU example; `vio.csv` column order (qw first) confirmed from source and cross-checked against `odom.csv`; IMU copied byte-identical into enhanced bags; **no frame drops** (all 14 cells have exactly 0.100 s pose spacing and end on the last image). |
| DROID-SLAM / DPVO | Undistorted pinhole `K_new` used; DROID resize to 512×384 with fx,cx scaled by 512/720 and fy,cy by 384/540 (identical to the released demo); DPVO at native resolution with a bottom/right crop to 720×528 (principal point unchanged); both run **all** frames at stride 1, then keep the pGT-matched subset (nearest within 50 ms, no interpolation); camera-to-world poses stored without further transformation; all solver parameters equal the released demo defaults; released checkpoints. |
| TartanVO scale-free | The `motion` key is never placed in the sample when `--no-gt-scale` is set; the log contains "scale is not given" exactly once per frame pair (13 834 = 7 772 + 6 062); intrinsics layer (K_new, crop offsets, /4 downscale) equals the reference implementation to 1e-16; pose accumulation and NED convention correct. **The GT-contamination of the legacy cells is fully removed.** |
| Extraction | Images: header stamps, mono8 bytes written unchanged. pGT: byte-identical copy of the NTNU `*_baseline.tum`. IMU: fields copied verbatim (m/s², rad/s). All three streams share the same ROS clock; no offsets applied. |
| Gravity alignment (corrected anchoring) | The IMU gravity vector in the cam0 frame is [-0.11, 9.31, 2.79] (|g| 9.72), consistent with a forward-looking camera pitched ~16°. After `R_up`, the DPVO/DROID z-axis maps onto the pGT vertical with cosine 0.998–1.000 (both sequences). The gravity alignment itself is correct. |
| Figures | All five result figures were regenerated-consistent with the CSV (titles, ŝ, ATE values, FAIL cells). |
| References | All 31 entries were DOI/Crossref-verified on 2026-08-27 (`bib_verification.md`, prior session); the SVIn2/Joshi conflation is fixed in the PDF; Wu et al. 2017 was web-verified in this session. The descriptions of each cited system/dataset in Sects. 2 and 4 were checked against the reviewer's knowledge of those papers, **not by re-reading them in this session**; no inconsistency was noticed, but this is the weakest check in the audit (see Sect. 6). |

**No evidence of fabricated, interpolated or AI-invented results was found.** Every number in the PDF traces to a stored trajectory produced by the estimator named.

---

## 1. CRITICAL findings (a published conclusion rests on an incorrect computation)

### C1. The "corrected" depth anchoring (exp_197–199, Sect. 6.3, Table 7, Sect. 7.2, Conclusion, Abstract (iii) last clause) did not substitute a metric depth. It substituted an almost constant value.

**Verdict: CONFIRMED (independently by two audits).**

- `src/fusion/depth_anchor.py:27-28,51-52` converts `barometer.csv::pressure_pa` with the nominal water gain ρg = 1025 × 9.81 = 10 055 Pa/m.
- The column is **not** in water-column Pascal. Values are 2607–2782 (MC-1) and 2601–2792 (MC-2); a least-squares fit against the pGT z gives **251 / 248 units per metre** (corr −0.993 / −0.988). Against the *independent* down-looking range finder (0.33–1.15 m) the sensitivity is 213–230 units/m. The nominal conversion is therefore wrong by a factor of **~40**.
- Consequence, measured on the stored files: the substituted z in `results/depth_anchor/exp_19{7,8,9}/*_fused.tum` spans **0.017 m (MC-1) and 0.019 m (MC-2)** against a true vertical excursion of **0.70 / 0.78 m** (Table 1 of the paper itself). The fused files are exactly `-(depth - depth0)` (max diff 0.0000), so the code did what it says; the input unit is wrong.
- What the results then mean: for DPVO/DROID the vertical coordinate was replaced by a nearly flat line, which changes almost nothing because the vehicle is depth-keeping; for TartanVO the Sim(3) improvement 2.95 → 1.95 m (MC-1) and 1.80 → 1.44 m (MC-2) is the effect of **deleting** its vertical drift, not of injecting depth. The sentences "z is replaced by −(d−d0) where d is the depth from the nominal ρg conversion", "the substitution changes almost nothing", "it visibly helps an estimator whose vertical drift is large", and "in no cell does depth anchoring produce a metric trajectory from a non-metric one" are all untested as written.
- Why it was not caught: the legacy cells (exp_004a, 120–125, 147–148) fitted the gain against the reference z (`depth_anchor.py:163`), which absorbed the unit silently; the corrected path removed the fit (correctly, to avoid reference leakage) but kept the wrong constant.
- The underlying topic is `/mavros/imu/static_pressure` (`sensor_msgs/FluidPressure.fluid_pressure`, `extract_ntnu_mclab_sensors.py:97-124`). The physical unit of this field on this vehicle could not be determined from the repo; only that it is not Pa-of-water.

**Required action.** (1) Determine the gain reference-free: the range finder over a flat basin floor is a metric sensor available without the pGT; fit pressure vs. range (this assumes a flat floor; the range-vs-pGT-z slope of 0.88–0.90 suggests ~10 % floor unevenness or tilt, so state the assumption). Alternatively identify the MAVLink/mavros unit of the field and state it, or fit the unit once against the pGT and disclose it as a one-time unit calibration (it is a unit constant, not a per-run scale). (2) Re-run exp_197–199 with the corrected gain and re-score. (3) Rewrite Sect. 6.3, Table 7, Sect. 7.2, the Conclusion clause and the Abstract clause from the new numbers. (4) The Stage 5 report `paper_assets/stage5_imu_fusion.md` (not in the manuscript) inherits the same problem for all barometer cells.

---

## 2. MAJOR findings (a claim is mis-described, overstated, or a reported number is wrong)

### M1. The acceleration statistic in Table 1 is not what the caption says, and it is not an upper bound (Sect. 3.1 Table 1, Sect. 7.1).

**Verdict: CONFIRMED.**

- Caption and Sect. 7.1: "obtained by double-differencing 20 Hz positions and is therefore noise-inflated (an upper bound)"; "the 95th-percentile acceleration is at most 0.124–0.128 m/s², about one percent of gravity".
- Code (`make_paper_tables.py::motion_macros`, line "a = np.gradient(np.convolve(v1, ones(20)/20), dt)"): it differentiates the **magnitude** of a 1-s displacement speed that is then **smoothed over a further 1 s**. It is a tangential acceleration of a doubly low-passed speed. It (i) is not a double difference of positions, (ii) discards the centripetal component entirely, (iii) is heavily low-pass filtered, so it is a **lower**-bound-like quantity, not an upper bound.
- Recomputed from the same data:

| Quantity (p95, m/s²) | MC-1 | MC-2 |
|---|---|---|
| Paper's statistic (reproduced) | 0.124 | 0.128 |
| pGT vector acceleration, velocity smoothed 1.0 s | 0.60 | 0.66 |
| pGT vector acceleration, velocity smoothed 0.25 s (noise-inflated) | 1.36 | 1.57 |
| Centripetal v·ω_yaw alone (0.5 s smooth) | 0.22 | 0.23 |
| **IMU** specific force rotated into the world frame with the pGT orientation, gravity + constant bias removed, 1.0 s smooth | **0.33** | **0.32** |
| same, 0.25 s smooth (stationary-window noise floor at this smoothing is 0.32) | 0.43 | 0.41 |

(The naive statistic \|‖f‖ − g\| must **not** be used: the norm of specific force is first-order insensitive to horizontal acceleration, ‖g + a⊥‖ ≈ g + a⊥²/2g, so on a depth-keeping vehicle it measures bias and noise, not excitation.)

The honest figure is p95 ≈ 0.3–0.6 m/s² (3–6 % of g) depending on source and smoothing, i.e. 2.5–5× the paper's 0.12, and the paper's own tangential 0.12 plus its centripetal 0.22 already add to about 0.25. The qualitative conclusion (weak excitation) survives, but the number, the "upper bound" wording and "about one percent of gravity" must be corrected. **Recommendation:** report the pGT vector acceleration with the smoothing window stated, or the world-frame IMU acceleration as above with its noise floor stated; say which and drop "upper bound". A by-product of this check: the mean world-frame specific force is [0.02, −0.02, 9.72] on both sequences, which is positive evidence that the pGT is expressed in the IMU/body frame with z up (see m8).

### M2. "The gravity vector is not swept through the camera frame" is overstated (Sect. 7.1, Abstract (iii)).

**Verdict: PLAUSIBLE overstatement.** Table 1 itself reports a p5–p95 tilt band of 11.3–12.2° and tilt rates with p95 of 14 °/s. A tilt excursion of 11–12° *is* a gravity sweep of 11–12° in the body frame, which is not negligible for separating accelerometer bias from gravity (Martinelli 2014 requires rotation, not a particular magnitude). The correct statement is that the sweep is *limited to about 12°* and yaw-dominated. Also, the degeneracy for planar/constant-velocity motion that the section relies on is most directly established in Wu, Guo, Georgiou & Roumeliotis, "VINS on Wheels", ICRA 2017 (pp. 5155–5162), which Huang 2019 cites; add it (verified to exist).

### M3. TartanVO was fed only the reference-covered frames; its "yield" column is a runner artefact (Table 3, Sect. 5 "Yield and coverage", Table 4 "--").

**Verdict: CONFIRMED.**

- `run_tartanvo_mclab.py:65,102` iterates `NTNUSequence`, whose `__len__`/`get_image_path` (`ntnu_bench.py:90-99`) expose only `valid_indices` (frames with a pGT sample within 50 ms). DROID/DPVO glob all PNGs. Hence `n_emitted == n_matched` (7773 / 6063) for every TartanVO cell and time yield = pGT span / image span = 0.7979 by construction.
- On MC-2 the pGT-less time is a **33.8 s head (675 frames) plus a 43.5 s tail (869 frames)**, not "an interval" as Sect. 3.3 says; so TartanVO started 33.8 s into the sequence and never saw the tail. There is no mid-sequence jump (max pair spacing 0.100 s), so the ATE/scale/RPE values are not corrupted, but Table 3's 0.80 is presented next to DPVO's 1.00 as if it were "an estimator property", which Sect. 5 explicitly claims yield to be. 35 (MC-2) / 33 (MC-1) isolated skipped frames also give 0.1 s pairs (median step 1.2–1.5× normal).
- **Action:** re-run the 14 scale-free cells over all frames (stateless, ~7 min/seq) or footnote that TartanVO was fed the covered interval only and blank its yield. Fix "an interval" → head and tail.

### M4. VINS-Fusion: three statements about the run are wrong (Sect. 4.1, Sect. 5, Sect. 6.5).

**Verdict: CONFIRMED.**

- (a) Half-rate output. `estimator.cpp:178-186` in multi-thread mode pushes **every second tracked frame** into the estimator; KLT feature tracking runs on all 20 Hz frames, but the optimiser, pre-integration intervals and keyframe test run on a 10 Hz stream. This is upstream default behaviour and the estimator dropped nothing under load (verified: uniform 0.100 s spacing in all 14 cells, last pose = last image, no "wait for imu"). But it is not "a property of their output interface, not of tracking": frames are discarded *before* the estimator, not after it. Say so; it also qualifies "all systems run on the full-rate 20 Hz stream" (Sect. 4.1).
- (b) "VINS-Fusion required 552 s ... 1.4 times slower than real time on this CPU". The wall-clock wraps the whole `docker run`; the logs show **≈150 s elapsed before 3.3 s of bag time had played** (bag open/index on the bind mount), then 1× real-time playback that VINS kept up with. The estimator is real-time or faster; the reported ratio is an I/O artefact. Remove or re-measure. (`VINSFusionRTRatioOne` also divides by a hard-coded 389.)
- (c) Only `vins_node` was launched; **`loop_fusion` never ran**. ORB-SLAM3 mono-inertial ran with loop closing active by default. The comparison is VIO-without-loop-closure vs SLAM-with-loop-closure and the text does not say so. Disclose.

### M5. Fig. 3 caption contradicts the tables and Sect. 7.3.

**Verdict: CONFIRMED.** "DPVO with U-Shape has the lowest Sim(3) ATE of the grid on MC-2" (0.397 m). VINS-Fusion + CLAHE+Sharpen scores 0.251 m and three ORB-SLAM3 cells score 0.273–0.285 m on MC-2. Sect. 7.3 correctly calls VINS + CLAHE+Sharpen "the best MC-2 result of the grid". Fix the caption ("lowest among the learned monocular VO cells").

### M6. The learned-enhancement streams deviate from the authors' inference protocols, and the resolution confound is stronger than the text implies (Sect. 4.2, 6.2).

**Verdict: CONFIRMED.** `enhance_dataset.py`: all three networks run at 256×256 with an **anisotropic** bicubic downsample of a 720×540 frame (aspect not preserved), then bicubic upsample. U-Shape's own test code uses linear resize and per-image min–max output normalisation (repo: bicubic and clamp); Semi-UIR's own test code runs at **native resolution** (repo: 256×256). "With the authors' released checkpoints" is true; "at each network's training resolution" is defensible for Semi-UIR only by reference to training crops. The paper already flags the resample confound (Sect. 6.2, Limitations); it should additionally say the streams do not follow the authors' test-time protocols, and a resample-only control stream (4 cells) would settle finding (ii).

### M7. The seven image streams are not identical across estimators (Sect. 4.2 "each estimator sees seven image streams").

**Verdict: CONFIRMED, low-to-medium.** `enhance.py:16-36`: for 3-channel input (what DROID/DPVO/TartanVO pass, grey replicated to BGR) CLAHE is applied to the L\* channel of a CIELAB conversion; for 1-channel input (what is materialised for ORB-SLAM3/VINS) it is applied to grey. Mean pixel difference 1.5 levels, max 10. The CLAHE and CLAHE+Sharpen streams seen by the learned VO are therefore not the same images seen by the inertial systems. Additionally, four MC-1 frames in every VINS enhanced bag fell back to the raw image (filename rounding mismatch, `rewrite_bag_with_enhanced.py:50-54,105-109`). Neither changes a conclusion; both should be stated, and the enhancement should be unified (apply on grey for all).

---

## 3. MINOR findings (wording, provenance, small inaccuracies)

| # | Location | Issue | Evidence |
|---|---|---|---|
| m1 | Sect. 3.2 | "camera–IMU extrinsic and time offset are taken from the air calibration" — the 1.77 ms offset was applied to VINS-Fusion only; ORB-SLAM3 has no such parameter and the staged IMU stamps were not shifted. Negligible (~0.5 mm), but the sentence is false for ORB-SLAM3. | `stage_mclab_for_orbslam3.py`; `configs/orbslam3/MCLab_mono_inertial.yaml:18` |
| m2 | Sect. 4.2 | "Classical enhancement is applied on the fly after undistortion" and learned output "upsampled ... before undistortion" is true for the learned-VO path only; ORB-SLAM3/VINS received enhanced **distorted** frames (correct behaviour, wrong description). | `materialize_classical_enhancements.py:33-49`; NCC test in VINS audit |
| m3 | Sect. 4.1 | "ORB-SLAM3 ... v1.0" — the build is upstream master commit `4452a3c` (post-v1.0). "Default parameters" — `ORBextractor.nFeatures 1500` is the TUM-VI fisheye example value, not the EuRoC default (1000). Say "TUM-VI example settings". | `external/ORB_SLAM3` git log; yaml:67 |
| m4 | Sect. 6.3 | "the scale factor is unchanged to three decimals" — DROID MC-1 changes 1.146 → 1.150. Moot after C1. | CSV exp_010/199 |
| m5 | Sect. 3.1, Table 1 | Duration 389 / 303 s is N × 0.05 s of matched frames; the timestamp span of the evaluated subset is 390.2 / 304.8 s (CSV `eval_duration_s`). Choose one and say which. | `motion_macros()`; CSV |
| m6 | Sect. 6.5 | DROID 21 fps / DPVO 13 fps and the 4.2 / 0.9 GB peaks are **front-end only**: the timer and the memory read stop before `terminate()` (global BA, trajectory filler). State it. | `run_droid_mclab.py:253-269`; `run_dpvo_mclab.py:198-231` |
| m7 | Sect. 6.2 | TartanVO "shape error essentially unchanged by the classical operators (2.956–3.240 vs 2.949)" — CLAHE and CLAHE+Sharpen raise it by 10 %. Say "changed by at most 10 %". | Table 6 |
| m8 | Sect. 3.3 / 5 | The pGT is in the IMU/body frame with z up (rotating the raw accelerometer by the pGT orientation gives a mean specific force of [0.02, −0.02, 9.72] on both sequences; the ~120° camera-to-body offset for DROID/DPVO agrees) but this is never stated; the 7 cm lever arm is ~0.1 m worst case, not negligible against the 0.25–0.28 m MC-2 cells. State it. | M1 check; CSV `cam_body_offset_deg` |
| m9 | Sect. 5 | Nearest-within-50 ms association duplicates 19 (MC-1) / 13 (MC-2) pGT samples at gap edges. Negligible; mention "without interpolation; duplicates possible". | DROID/DPVO audit |
| m10 | Sect. 4.2 | "HE+Denoise" is histogram equalisation + a 3×3 Gaussian blur (σ auto) — not denoising; unsharp amount 1.5 is unstated. | `enhance.py:39-78` |
| m11 | Sect. 6.1 / Table 3 | DROID MC-1 RPE_t 0.217 m RMS vs median 0.031 m (7× tail) is the most anomalous entry in Table 3 and is not discussed. | CSV |
| m12 | Sect. 7.1 | VINS-Fusion's scale recovery is presented as evidence for "continuous refinement" — with loop closure off and only 10 Hz input (M4) the architectural contrast with ORB-SLAM3 has two more confounds. Keep as hypothesis (the text already does) but list the confounds. | M4 |
| m13 | repo only | `configs/paths.yaml:49` comments the timeshift as `t_cam = t_imu + timeshift`; Kalibr's own results file says `t_imu = t_cam + shift`. Consumers of that comment (`src/fusion/imu_init.py::load_timeshift`, `run_loose_ekf.py`) would apply the wrong sign. Not used by any paper cell. | Kalibr `results-imucam-*.txt` |
| m14 | repo only | `results/experiment_log.json` narrative fields still say DROID "recovers metric scale from loop closure" (it has no loop closure; ŝ = 1.93) and ORB-SLAM3 "never lost the map" (80 / 146 map resets in the logs, 14 % / 26 % of frames lost to initialisation). The paper does not quote these; the log should be corrected before the repo is cited as a data release. | logs |
| m15 | Sect. 6.2 | Failures "by loss of tracking within the first two seconds" is correct (eval 1.4–1.7 s), and ORB-SLAM3 also lost 54 s / 101 s to initialisation in the *raw* cells (first pose at 53.7 s / 100.6 s). Worth one sentence: it explains the 0.86 / 0.74 raw yields. | `orbslam3.log` |

---

## 4. Scientific claims: statement-by-statement

| Claim (where) | Status |
|---|---|
| Learned mono VO gives good shape, non-metric scale; SE(3) error grows up to an order of magnitude (Abstract i, Sect. 6.1) | CONFIRMED (DPVO 11×, DROID 1.3–6.7×; TartanVO 36× but flagged). |
| No learned VO cell fails a gate; all TartanVO cells scale-flagged (Abstract ii) | CONFIRMED. |
| Inertial systems fail on a large fraction of enhanced streams, mostly learned restoration (Abstract ii, Sect. 6.2) | CONFIRMED as counts; the *cause* is confounded by resolution and by non-standard inference (M6) — the text says so for resolution only. |
| Classical enhancement lowers error in single runs (ORB CLAHE+Sharpen 0.676 vs 2.235 over a shorter interval; VINS CLAHE 0.679/0.335 vs 0.947/0.436) | CONFIRMED and correctly qualified (single runs, shorter evaluated path). |
| Motion is slow, planar, yaw-dominated (Table 1) | Speed, depth range, vertical fraction, yaw/tilt rates CONFIRMED; acceleration NOT REPRODUCED as described (M1); "gravity not swept" overstated (M2). |
| ORB-SLAM3 discrete init vs VINS continuous refinement explains the scale difference (Sect. 7.1) | Stated as hypothesis; acceptable, add the confounds in M4/m12. |
| Depth substitution in a gravity-aligned frame leaves horizontal scale untouched; helps TartanVO's vertical drift (Abstract iii, Sect. 6.3, 7.2) | Gravity alignment CONFIRMED correct; the depth substitution NOT REPRODUCED (C1). The horizontal-scale conclusion is trivially true by construction; the TartanVO "help" is an artefact. |
| VINS-Fusion + CLAHE recommended (Sect. 7.3) | Consistent with the tables; add "VIO only, no loop closure, 10 Hz estimator input". |
| Reference is pGT with unquantified error; shared IMU (Sect. 3.3, 8) | Correctly stated; bag audit in CHANGELOG supports "no external reference". |
| "Every number generated from a single canonical results file" (Abstract) | CONFIRMED. |

---

## 5. Required actions before submission, in order

1. **C1** — fix the barometer gain reference-free (range finder or documented unit), re-run exp_197–199, rewrite Sect. 6.3 / Table 7 / Sect. 7.2 / Conclusion / Abstract clause. Until then the anchoring section must not be submitted.
2. **M1/M2** — replace the acceleration statistic with a properly defined vector acceleration (pGT-derived with stated smoothing, or world-frame IMU with stated noise floor); delete "upper bound" and "about one percent"; reword the gravity-sweep sentence to "limited to ≈12°"; cite Wu et al. 2017.
3. **M3** — re-run TartanVO on all frames (or footnote and blank its yield); fix "an interval" → head and tail.
4. **M4** — reword the half-rate explanation; remove the 552 s / 1.4× claim; disclose no loop closure for VINS-Fusion.
5. **M5** — fix Fig. 3 caption.
6. **M6/M7** — state the deviations from the authors' inference protocols and the L\*/grey CLAHE difference; ideally unify CLAHE on grey and run the 4-cell resample-only control.
7. Minor items m1–m15 as wording edits; fix `paths.yaml:49` comment and the experiment-log narratives.

Re-run `make_paper_tables.py` and `verify_manuscript_numbers.py` after 1 and 3; expect changes only in the anchoring rows and the TartanVO yield/rate macros.

---

## 6. Limits of this audit

Estimators were not re-executed; wrappers, configs, logs and stored outputs were audited and the scoring was re-run. The raw DROID/DPVO cells (exp_010/020) were produced 16 h before the runner scripts' only content commit, so byte-identical code for those two cells is unverifiable (every reviewable element matches). The physical unit of `/mavros/imu/static_pressure` on this vehicle was not determined. The cited papers were not re-read in this session: the bibliography entries were DOI-verified in a prior session, Wu 2017 was verified now, and the correctness of what the manuscript *says about* each cited work rests on the reviewer's knowledge of those works. If the authors want that layer checked to the same standard as the numbers, each of the ~12 substantive attributions (Martinelli 2012/2014 conditions, Huang 2019, AQUALOC reference type, FLSea/SQUID scope, Joshi 2019 findings, the three enhancement networks' training regimes) should be checked against the source text.

---

## TL;DR

- **Nothing is fabricated.** All 88 canonical rows reproduce from the stored trajectories with zero differences; an independent Umeyama implementation matches the CSV; every number in the PDF comes from that CSV; all five figures match; the reference list is verified.
- **The estimators were run correctly.** ORB-SLAM3 and VINS-Fusion have the right extrinsic direction, the underwater fisheye calibration to full precision, correct IMU ordering/units/noise and correctly-timed data; DROID and DPVO use the right undistorted intrinsics, scaled correctly, with demo defaults; TartanVO is genuinely scale-free (the old GT leak is gone) and its intrinsics layer is exact. Enhanced frames went to the fisheye systems distorted, as they must.
- **One result is wrong and must be re-done:** the "corrected" depth-anchoring experiment (Sect. 6.3, Table 7, exp_197–199) converted the barometer with the nominal ρg gain, but the stored pressure column is off by ~40× from Pascal-of-water, so the substituted "depth" spans 1.7 cm instead of 0.7 m. The section's conclusions, including the TartanVO improvement, are untested.
- **One argument uses a mis-computed statistic:** Table 1's acceleration is a smoothed derivative of speed magnitude, not double-differenced position, ignores the centripetal term, and is a lower-bound-like quantity; proper pGT vector acceleration and world-frame IMU acceleration give p95 ≈ 0.3–0.6 m/s² (3–6 % of g), not 0.12 (1 %). The "gravity is not swept" claim ignores the paper's own 11–12° tilt band.
- **Three descriptions of how systems were run are inaccurate:** TartanVO saw only the reference-covered frames (its 0.80 yield is an artefact and MC-2 started 34 s late); VINS-Fusion ran on a 10 Hz estimator input by design, without loop closure, and the "1.4× slower than real time" figure is I/O time; Fig. 3's caption misstates the MC-2 grid best.
- Plus about fifteen wording-level corrections (timeshift not applied to ORB-SLAM3, "v1.0", enhancement order for the inertial systems, front-end-only fps, duration convention, L\* vs grey CLAHE, non-standard U-Shape/Semi-UIR inference, log narratives).
- Verdict as a referee: **major revision, but for correctness of two sections, not for integrity.** The benchmark grid (Tables 2–6, Sects. 6.1–6.2) stands.
