# Internal referee report — `uwvo_jirs.tex` (draft v1, 2026-08-27)

**Venue persona:** Journal of Intelligent & Robotic Systems, reviewer with VO/VIO + benchmarking background.
**Materials reviewed:** `uwvo_jirs.tex` (238 lines), `numbers.tex`, `tables/*.tex`, `uwvo_jirs.bib`, `paper_assets/reports/audit_2026-08-27.md`, `results/canonical/benchmark_rescored.csv`, plus (to check two claims) `src/fusion/depth_anchor.py` and `results/oracle_bound.json` / `scripts/compute_oracle.py`.
**Status of this document:** working draft written by an AI assistant for the authors' own internal use; every finding should be re-verified by a human before it is acted on. Line numbers refer to `uwvo_jirs.tex`. The pending TartanVO enhancement cells ("--") are deliberately **not** flagged.

**Overall recommendation (internal):** major revision. The protocol contribution and the failure taxonomy are genuinely useful and the draft is unusually candid about pGT and single runs. But the results text contradicts its own tables in two places (the DPVO scale range, and — more seriously — the depth-anchoring result, where the prose says anchoring hurts DPVO while Table `t_anchor` shows the SE(3) error falling from 9.0 m to 3.1 m), the anchoring implementation substitutes depth into an estimator axis that is not demonstrably vertical, one hand-typed number violates the paper's own "no hand-typed numbers" rule, and the "IMU does not resolve scale" storyline is in tension with VINS-Fusion recovering scale to within 6 % on both sequences.

---

## 1. Summary of claims

The manuscript benchmarks five unmodified open-source monocular systems (TartanVO, DPVO, DROID-SLAM, ORB-SLAM3 mono-inertial, VINS-Fusion mono-inertial) on the two NTNU MC-Lab sequences (134.3 m / 389 s and 124.9 m / 303 s evaluated) with the raw stream and six enhancement front-ends (CLAHE, HE+Denoise, CLAHE+Sharpen, FUnIE-GAN, U-Shape, Semi-UIR): 70 cells. Claimed contributions:

1. **Protocol** (Sect. 5): Sim(3) and SE(3) ATE reported side by side with the Umeyama scale ŝ; time-yield gate (≥ 0.5) and scale-collapse gate (ŝ < 0.01 or Sim(3) ATE ≥ 0.9× reference spread); dagger for intact shape with ŝ ∉ [0.1, 10]; RPE at a fixed 1 s horizon on the Sim(3)-aligned trajectory; yield and coverage separated; TartanVO run scale-free.
2. **Results** (Sect. 6): (i) learned monocular VO recovers shape not scale (DPVO ŝ 0.42/0.45, DROID 1.15/1.94, TartanVO 0.053/0.059); (ii) enhancement never breaks learned VO but causes 12 gate failures in the two inertial systems (8 ORB-SLAM3, 4 VINS-Fusion), concentrated in but not confined to learned restoration; a few classical cells help substantially (ORB-SLAM3 MC-1 2.235 → 0.676 m; VINS CLAHE 0.947 → 0.679 m, 0.436 → 0.335 m); (iii) post-hoc depth anchoring never turns a non-metric trajectory metric and (per the prose) degrades DPVO and DROID.
3. **Diagnosis** (Sect. 7): the vehicle's motion (p95 acceleration 0.124–0.128 m/s², vertical path fraction 8.8–9.3 %, yaw-dominated rotation) sits in the weakly observable regime of Martinelli/Huang, explaining the inertial systems' scale behaviour and the limited value of anchoring.
4. A cross-sequence oracle bound (~14 % mean gain) arguing against a learned selector; practical recommendation VINS-Fusion + CLAHE.

The evidence base is: 2 sequences, 1 basin, 1 vehicle, 1 camera, 1 run per cell, reference = ReAqROVIO output (pGT).

---

## 2. MAJOR issues

### M1. The depth-anchoring result in the prose contradicts Table `t_anchor` (Sect. 6.4 line 191, Sect. 7.2 line 207, Conclusion line 226)

Line 191: "For DPVO and DROID-SLAM, whose raw scale is within a factor of about two of the reference, **every anchoring variant increases the SE(3) error on both sequences**". Line 207 repeats it. Table `t_anchor` (from the canonical CSV, exp_020 vs exp_122/147/123) shows the opposite for DPVO:

| DPVO | SE(3) MC-1 | SE(3) MC-2 | ŝ MC-1 | ŝ MC-2 |
|---|---|---|---|---|
| raw | 8.977 | 7.254 | 0.424 | 0.447 |
| + barometer-Z | **3.131** | **2.840** | 1.148 | 1.037 |
| + rangefinder-Z | 3.131 | 2.841 | 1.148 | 1.037 |
| + Z + gyro-yaw | 3.899 | 3.040 | 1.054 | 1.010 |

SE(3) error *falls* by ~65 % and ŝ moves from 0.42 to ~1.1. Only DROID-SLAM is degraded (1.268 → 5.173, 2.858 → 4.930). The abstract's version ("post-hoc depth-sensor anchoring helps only estimators whose intrinsic scale error is large") is actually the one the table supports, while Sect. 6.4, 7.2 and the Conclusion ("limited value of post-hoc depth anchoring for estimators that are already near-metric" — DPVO at ŝ = 0.42 is not near-metric) say something else. The manuscript therefore has three mutually inconsistent statements of its own anchoring result. This must be resolved before anything else, and it also feeds M2.

Note also that the Sim(3) ATE of anchored DPVO gets *worse* (0.791 → 3.038 per CSV exp_122), so the SE(3) improvement is a scale effect bought at a shape cost; the table has no Sim(3) column to show this (see m7).

### M2. The anchoring implementation does not demonstrably replace the *vertical* coordinate (Sect. 6.4 line 191 vs `src/fusion/depth_anchor.py:126-131`)

The code writes the calibrated barometer depth into column 3 (z) of the estimator's *own* output trajectory. The paper itself reports (line 118, and CSV column `cam_body_offset_deg`) that the DPVO/DROID output frames are rotated ≈120° relative to the reference/body frame, i.e. their z axis is not world-vertical. Substituting a metric vertical signal into a non-vertical axis (a) corrupts a partly horizontal coordinate — consistent with DPVO's Sim(3) ATE quadrupling — and (b) makes the Umeyama scale jump to ~1.1 for reasons unrelated to "anchoring", since the substituted axis now carries a metric signal that the alignment fits in an axis where the original estimate carried arbitrary-scale horizontal motion. For ORB/VINS-style body-frame outputs this would be fine, but the anchoring is applied only to the learned VO (camera-frame) outputs. Additionally, the gyro-yaw correction (`depth_anchor.py:138-143`) rotates the (x, z) pair, i.e. treats **y** as the vertical axis, while the Z-anchor treats **z** as vertical — the two operations in the same function assume different up-axes.

Requested action: either (i) rotate each estimate into a gravity-aligned frame *before* substitution (e.g. using the already-computed constant camera-to-body rotation, or the first-frame Sim(3) alignment rotation), re-run exp_122–125/147/148/197, and re-derive Sect. 6.4/7.2; or (ii) if the authors can show the substituted axis *is* vertical for DPVO/DROID (e.g. quote the alignment rotation), state this explicitly and explain the DPVO ŝ jump. As written, the statement "In no cell does depth anchoring produce a metric trajectory from a non-metric one" (line 191) is not what the table shows (ŝ 0.42 → 1.15), and a reviewer will ask why.

### M3. The gain of the anchor is fitted against the reference (line 191) — a leakage that is disclosed but whose consequences are not

`np.polyfit(baro_depth, gt_z_at_vo, 1)` fits slope (and sign) of the barometer against the pGT z. The paper admits this ("the only place in the protocol where an estimate is calibrated against it"), but then uses the anchored cells to claim TartanVO's Sim(3) *shape* error is reduced (2.949 → 1.496 on MC-1; 1.799 → 1.582 on MC-2). Part of that gain is the reference leaking in. Since the barometer's physical gain is known (pressure→depth via ρg, sign fixed by convention) a reference-free version is trivial (`slope = -1.0` already exists in the code as the fallback). Requested action: report the reference-free variant as the primary anchor result, and the fitted-gain variant only as an upper bound, or drop the fitted variant. Also report the fitted slopes (are they ≈ ±1? If far from ±1 this is itself a diagnostic of the axis problem in M2).

### M4. "Why the IMU does not reliably resolve scale here" is contradicted by VINS-Fusion (Abstract (iii) line 32; Sect. 7.1 line 204; Conclusion line 226)

VINS-Fusion recovers ŝ = 1.056 / 1.031 raw and 0.97–1.05 on every passing enhanced stream (`\VINSFusionRawScaleErrMax` = 6 %). Only ORB-SLAM3 misestimates scale (1.51 / 1.12). The observability argument is presented as explaining "the inertial systems' scale behaviour" (plural, Conclusion) and "why the IMU does not reliably resolve scale" (Abstract), but the data show one architecture resolves it fine. The manuscript already softens this in line 204 ("consistent with single runs, not a result demonstrated by repetition"), but the Abstract and Conclusion do not carry that softening. Either (a) narrow the claim to ORB-SLAM3's discrete initialisation, or (b) present the weak-observability regime as a *risk factor* that VINS's continuous re-estimation tolerates. Also, p95 acceleration of 0.124 m/s² computed by double-differencing 20 Hz pGT positions is noise-inflated and is therefore only an *upper* bound on true excitation; say so (it strengthens the argument).

Related: the "rotation is dominated by yaw, which does not tilt gravity" statement (line 204) is asserted but only yaw rate is tabulated. Add roll/pitch rate statistics to Table `tab:motion` (p95 yaw rate 32–35 °/s is not negligible; the reviewer will want the pitch/roll numbers to accept "planar, no gravity sweep").

### M5. Results text contradicts the canonical numbers (line 157, DPVO)

"ŝ on MC-1 ranges from 0.107 (HE+Denoise) to 0.547 (CLAHE+Sharpen), which moves the SE(3) error between 5.502 and 54.845 m". From `t_enh_dpvo.tex`: the maximum ŝ on MC-1 is **FUnIE-GAN 0.559** (SE(3) **5.250** m), not CLAHE+Sharpen 0.547/5.502. The range quoted is wrong on both ends. This contradicts the paper's stated rule (line 112) that no number is typed by hand — the macros are correct but the *selection* of which macro is the extremum was made by hand. Suggest generating `\DPVOOneScaleMin/Max` macros (with labels) in `make_paper_tables.py`.

### M6. Hand-typed, non-canonical number from GT-contaminated runs (line 138)

"with that input the same runs report ŝ within 20 % of one". This figure comes from the legacy exp_003b runs that the audit (finding 3) declared GT-contaminated and excluded; it is not in `numbers.tex` or the CSV; and they are not "the same runs" (different runs, different code path). Either delete, or re-run TartanVO with `--gt-scale` under the new protocol, add the cell to the CSV as an explicitly labelled *contaminated control*, and cite the macro. As is, `verify_manuscript_numbers.py` should have flagged "20" — check why it did not.

### M7. ATE comparisons across cells with different evaluated subsets (line 159 and Table `t_raw`)

"CLAHE+Sharpen reduces ORB-SLAM3's Sim(3) ATE on MC-1 from 2.235 to 0.676 m" — but the raw run has time yield 0.86 / eval length 123.7 m, the CLAHE+Sharpen run has yield 0.67 / 91.9 m (CSV `eval_traj_len_m`). ATE is an RMS over *different* portions of the trajectory; a 33 % shorter evaluated path will typically have lower absolute drift regardless of enhancement. Same issue for ORB-SLAM3 MC-2 raw (yield 0.74) vs CLAHE (0.83). The "substantial improvement" (also in the Abstract) is therefore not established. Requested: either evaluate all passing cells of a system on the *common* covered interval, or report `eval_traj_len_m`/yield next to every ATE in the enhancement tables and qualify the sentence.

### M8. Learned-enhancement confound: 256×256 resampling (line 108 vs line 161)

Learned enhancement is applied at 256×256 and bicubically upsampled to 720×540 (a ~2.8× downsample-upsample), whereas classical enhancement runs at native resolution. The hypothesis in line 161 ("restoration networks smooth the high-frequency texture") is therefore confounded with the resampling itself, which removes exactly the same high-frequency content. This is a cheap, decisive control: run ORB-SLAM3/VINS on raw frames bicubically down-up-sampled through 256×256 with no network (2 systems × 2 sequences = 4 cells). Without it, the headline "learning enhancements break classical VIO" may be "low-resolution resampling breaks classical VIO". Also note the order differs: classical after undistortion, learned before.

### M9. Single runs of non-deterministic systems (throughout; Limitations line 218)

Acknowledged, but the paper still makes single-run *magnitude* claims in the Abstract ("improve them substantially", "collapse in scale on a large fraction") and Sect. 7.4 (recommendation). ORB-SLAM3's inertial initialisation is a known lottery; the difference between raw MC-1 (ŝ 1.51) and CLAHE+Sharpen MC-1 (ŝ 1.12) may be run-to-run variance. A JIRS reviewer will ask for ≥3 repeats on at least the raw and one enhanced stream for the two inertial systems (that is 8 cells × 2 extra runs ≈ 16 Docker runs of ~12 min each). If that is genuinely out of scope for v1, the Abstract must not use "substantially" and the recommendation section must be labelled a single-run observation.

### M10. Pseudo-ground-truth: "a few decimetres" is asserted without basis (lines 92, 217)

The paper says rankings differing by "a few decimetres" are not meaningful but gives no argument for that magnitude. Either cite an accuracy figure for ReAqROVIO from its own paper (on a sequence with external truth), or derive a bound (e.g. from the drift of the two independent IMU-based systems against it, or from loop-closure consistency), or state plainly that the threshold is a judgement. The shared-IMU correlation (line 92) is correctly raised; consider quantifying it by checking whether VINS/ORB error is temporally correlated with pGT covariance if available.

### M11. Oracle section (line 210) — metric and catalogue inconsistent with the protocol

`results/oracle_bound.json` (computed by `compute_oracle.py`) uses per-method **Sim(3)** ATE, includes gate-failed cells in the candidate set (e.g. "VINS-Fusion + FUnIE-GAN: 119 310 m"), and excludes TartanVO. The paper (a) insists SE(3) is the navigation-relevant metric, then reports the oracle in Sim(3); (b) says "the best of the *passing* systems" although the catalogue was not gated; (c) does not say which metric the 0.346/0.284 numbers are. Since the oracle is not a contribution, either drop the subsection or recompute on the gated catalogue with SE(3) and state the metric.

### M12. Gate definitions need justification and a sensitivity note (line 114)

Thresholds 0.5 (time yield), 0.01 (ŝ), 0.9× spread, [0.1, 10] are all reasonable but arbitrary; state that no cell changes status for yield ∈ [0.3, 0.7] or spread factor ∈ [0.7, 1.0] (or report which do — e.g. ORB-SLAM3 CLAHE+Sharpen MC-1 at yield 0.67 is near the gate). Also the scale gate as stated has two conditions: ŝ < 0.01 *or* Sim(3) ATE ≥ 0.9× spread — exp_041 (ŝ = 0.058, ATE/spread = 0.99) fails by the second; good, but exp_046 (ŝ = 0.011, ATE/spread 0.92) passes the first condition and fails only marginally on the second: say which condition triggered per cell in Table `t_status` or the CSV.

### M13. RPE definition (line 118) — state what the Sim(3)-aligned translational RPE measures

After Sim(3) alignment the estimate has been rescaled by ŝ, so the 1 s translational RPE is a *scale-normalised* drift, not a metric one — for TartanVO (ŝ = 0.05) the 0.16 m figure is meaningful only because the trajectory was first inflated 19×. Say this explicitly, and consider also reporting RPE on the SE(3)-aligned trajectory for the near-metric systems. Also "close to 120° for every cell" is false: CSV `cam_body_offset_deg` is ≈120° only for DPVO/DROID, 0.1–2.6° for ORB/VINS (body-frame output) and 5–7° for TartanVO. Finally, line 118 promises RMS *and* median but the tables show RMS only.

### M14. "Learned monocular VO systems pass every cell" (Abstract, line 129) hides TartanVO's dagger status

Four TartanVO cells are `SCALEOUT` (ŝ ≈ 0.05) and are counted among the 48 "pass" cells. A run whose scale is 19× off is a pass only under the paper's own definition. Say "no learned VO cell fails a gate (TartanVO cells are all scale-flagged)". Also the "up to 95 % (TartanVO)" scale-error metric in the Abstract is asymmetric and misleading: DROID at ŝ = 1.94 (2× too small) reads as 93 %, TartanVO at ŝ = 0.053 (19× too large) reads as 95 %. Use the ratio or |log ŝ|.

### M15. Missing related work / definitions

- No prior work on *image enhancement for underwater SLAM/VO* is cited, although this is contribution 2. At minimum: Cho & Kim (2017, "Visibility enhancement for underwater visual SLAM based on underwater light scattering model"), Hidalgo & Bräunl (2015, review of underwater SLAM techniques), and the recent evaluations of enhancement on feature matching/SLAM (e.g. Zhang et al. / Song et al. 2022–2024 on "does enhancement help SLAM"). Please verify exact references — do not cite from memory.
- No citation for the Sim(3)-vs-SE(3) evaluation issue beyond Zhang & Scaramuzza; the DROID-SLAM/DPVO papers themselves report Sim(3)-only — say so.
- AQUALOC itself fused pressure with VIO; relevant to Sect. 6.4 and should be cited there, not only as a dataset.
- Definitions missing: "time yield" is defined but "pose yield" appears in Table `t_raw` caption (line 143) — which is it? (CSV has both; VINS pose_yield ≈ 0.5, time_yield ≈ 0.99; the table shows 0.99, so it is time yield — fix the caption.)
- "Reference spread" (line 114) — define as RMS distance from centroid in the notation used elsewhere.

---

## 3. MINOR issues

- **m1 (line 32, Abstract):** DROID-SLAM is a SLAM system (loop closure, global BA), not a "learned monocular VO pipeline"; use "learned monocular VO/SLAM".
- **m2 (line 32):** "vertical path fraction below 9.3 %" — MC-1 *is* 9.3 %; write "at most 9.3 %" or "8.8–9.3 %".
- **m3 (line 68 vs 71 vs 92):** pGT rate is given as 20 Hz (Table caption), 50 Hz (line 92). Clarify: reference at 50 Hz, statistics computed on the image-matched 20 Hz subset.
- **m4 (line 89):** "camera–IMU extrinsic … unaffected by the medium" — the flat-port refraction shifts the effective pinhole centre by O(cm); say "assumed unaffected" or cite the refractive-model paper for the magnitude.
- **m5 (line 108):** "global histogram equalisation followed by a Gaussian blur" is called "HE+Denoise"; Gaussian blur is not denoising. Rename or state kernel size.
- **m6 (line 114):** "loss of tracking within the first few hundred frames" — exp_044/045 emitted 30/36 poses (≈1.5 s). Write "within the first two seconds".
- **m7 (Table `t_anchor`, line 194):** caption says "SE(3) ATE and alignment scale before and after"; the prose (line 191) refers to a Sim(3) value "in Table `tab:anchor`" that the table does not contain. Add a Sim(3) column. Also the TartanVO rows lack rangefinder and yaw variants although line 191 says all three VOs were run with all variants.
- **m8 (line 191):** "the pressure sensor and the range finder give practically identical results" (to 1 mm) — explain why (flat basin floor ⇒ altitude ≡ −depth + const; both fitted to the same reference z). Otherwise it reads as a copy-paste artefact.
- **m9 (line 199):** "DROID-SLAM and DPVO run near or above the 20 Hz frame rate (about 21 and 13 fps)" — 13 is not near 20. Also DPVO is normally faster than DROID; explain (synchronous back-end? resolution?).
- **m10 (line 151, Fig. caption):** "the inertial systems, when they initialise, sit near it" — ORB-SLAM3 MC-1 is 2.235 vs 3.069 m; qualify as "VINS-Fusion sits near it".
- **m11 (line 138):** "the estimate is about twenty times too large" — ŝ is reference/estimate = 0.053 ⇒ estimate is 19× too *large*; consistent, but ŝ < 1 meaning "too large" is counter-intuitive; restate the convention in the sentence.
- **m12 (line 138):** DROID MC-1 RPE_t = 0.217 m (RMS) vs median 0.031 m — a 7× tail, far worse than DPVO's 0.045; the text does not mention it although it is the most anomalous entry in Table `t_raw`. A sentence is needed (transient failure? loop-closure jump?).
- **m13 (line 129):** "\nGridFail{} fail" — sentence will read "12 fail and 0 are pending" after completion; the draftnote already flags this.
- **m14 (line 157):** "DROID-SLAM … on MC-2 all seven streams give a Sim(3) ATE within a few centimetres" — true (0.424–0.430) but ŝ ranges 1.65–2.03, so SE(3) ranges 2.35–3.00 m; say so, it supports the paper's own point.
- **m15 (line 204):** mean speed 0.34 < median 0.40 on MC-1 — mention the stationary segments that cause it (relevant to observability: stationary periods *help* bias estimation).
- **m16 (line 213):** "VINS-Fusion is the only system that passed the gates with a scale within a few percent … for the majority of the classical-enhancement streams" — 3 classical streams × 2 seqs = 6 cells, 5 pass; fine, but "few percent" — HE+Denoise MC-1 ŝ = 1.048; OK. Add the numbers.
- **m17 (citations):** `\citet{sturm2012tum}` and `\citet{zhang2018tutorial}` are used correctly as subjects; `\citep{umeyama1991}` fine. Line 231 `\citet{ntnu_underwater_dataset}` renders as an author-less misc entry ("ntnu-arl (2025)") — check the .bbl output. `wang2021tartanvo` booktitle says "Proceedings of the 2020 Conference on Robot Learning" with year 2021 — PMLR v155 is correct but harmonise. `randall2026flsea` year 2026 — FLSea appeared on arXiv in 2023; verify the journal version exists and the year. `qin2019vinsfusion` is a `@misc` (arXiv) — fine, but say "arXiv preprint" in the entry.
- **m18 (notation):** ŝ is defined as reference/estimate (line 116) — keep this convention in every caption (Table `t_raw` caption says "reference/estimate", good; `t_anchor` and enhancement captions do not restate it).
- **m19 (units):** RPE_r column header "[°]" — it is degrees per 1 s horizon; write "[° / 1 s]" or state in caption. Table `t_raw` "Rate [Hz]" — pose rate, not frame rate.
- **m20 (line 105 / 199):** GPU is "RTX 5060 Ti (16 GB)" — fine; add driver/PyTorch versions in the availability statement since the sm_120 stack is non-standard.
- **m21 (line 231):** "Docker images … are available" — confirm they are actually pushed to a registry before submission (repo notes list this as a to-do).
- **m22 (line 234):** Declarations are a draftnote; JIRS requires CRediT, funding, COI and (per Springer policy) an explicit AI-use statement — keep the sentence already drafted.
- **m23 (line 15–18):** `\ie`/`\eg` macros without `\xspace` — "\ie{} when" is fine but "\ie when" would swallow the space; already consistent, just noting.
- **m24 (Table `t_status`):** `\tiny` 15-column table will be hard to read in the two-column Springer layout; consider splitting per sequence.

---

## 4. Checklist of exact sentence changes

| # | Line | Current | Suggested replacement |
|---|---|---|---|
| 1 | 32 | "…and why post-hoc depth-sensor anchoring helps only estimators whose intrinsic scale error is large." | Keep only after M1/M2 are resolved; if the table stands: "…and why post-hoc depth-sensor anchoring lowers the SE(3) error of DPVO (whose scale is 2.4× too small) at the cost of trajectory shape, degrades DROID-SLAM, and leaves TartanVO non-metric." |
| 2 | 32 | "…which we use to explain why the IMU does not reliably resolve scale here" | "…which we use to explain why the discrete inertial initialisation of ORB-SLAM3 recovers scale unreliably here, whereas VINS-Fusion's continuous refinement does" |
| 3 | 32 | "…the recovered scale departs from unity by up to 58 % (DPVO), 93 % (DROID-SLAM) and 95 % (TartanVO…)" | "…the recovered scale factor is 0.42–0.45 (DPVO), 1.15–1.94 (DROID-SLAM) and 0.05–0.06 (TartanVO…), i.e. up to 2.4×, 1.9× and 19× from unity" |
| 4 | 32 | "vertical path fraction below 9.3 %" | "vertical path fraction 8.8–9.3 %" |
| 5 | 32 | "the learned monocular VO systems pass every enhancement cell" | "no learned monocular VO cell fails a gate (every TartanVO cell is scale-flagged)" |
| 6 | 32, 159 | "while a few classical-enhancement cells improve them substantially" | "while, in single runs, a few classical-enhancement cells lower their error (subject to the run-to-run variance discussed in Sect. 8)" |
| 7 | 118 | "it is close to 120° for every cell, consistent with the mounting" | "it is close to 120° for the camera-frame outputs of DPVO and DROID-SLAM and close to 0° for the body-frame outputs of ORB-SLAM3 and VINS-Fusion, consistent with the mounting" |
| 8 | 118 | "We report the root-mean-square and the median, because the distribution is heavy-tailed." | Either add median columns to the tables or: "We report the root-mean-square in the tables; medians are in the canonical results file." |
| 9 | 118 | "translation as the drift of the aligned estimate relative to the reference over 1 s in the aligned world frame" | append: "Because the estimate has been rescaled by ŝ, this translational RPE is scale-normalised; it measures shape drift, not metric drift." |
| 10 | 138 | "with that input the same runs report ŝ within 20 % of one" | Delete, or replace with a macro from a re-run contaminated-control cell: "with that input a control run reports ŝ = \TartanVOGTScaleOne{}" |
| 11 | 143 | "pose yield" (caption) | "time yield" |
| 12 | 157 | "ŝ on MC-1 ranges from 0.107 (HE+Denoise) to 0.547 (CLAHE+Sharpen), which moves the SE(3) error between 5.502 and 54.845 m" | "ŝ on MC-1 ranges from \DPVOHEDenoiseOneScale{} (HE+Denoise) to \DPVOFUnIEGANOneScale{} (FUnIE-GAN), which moves the SE(3) error between \DPVOFUnIEGANOneSeATE{} and \DPVOHEDenoiseOneSeATE\,m" (generate min/max macros) |
| 13 | 159 | "CLAHE+Sharpen reduces ORB-SLAM3's Sim(3) ATE on MC-1 from 2.235 to 0.676 m" | "On MC-1, ORB-SLAM3 with CLAHE+Sharpen scores 0.676 m against 2.235 m raw, but over a shorter evaluated path (91.9 m vs 123.7 m, time yield 0.67 vs 0.86); on the common interval the values are … [compute]" |
| 14 | 159 | "by loss of tracking within the first few hundred frames" | "by loss of tracking within the first two seconds (30–36 emitted poses)" |
| 15 | 161 | "A plausible hypothesis … is that the restoration networks smooth the high-frequency texture" | append: "; the 256×256 inference resolution of the three networks, followed by upsampling, removes the same high-frequency content, so the effect of the network cannot be separated from the effect of resampling without a resample-only control, which we have not run." (or run it, M8) |
| 16 | 191 | "For DPVO and DROID-SLAM … every anchoring variant increases the SE(3) error on both sequences" | Rewrite per M1 after M2 is settled; e.g. "For DROID-SLAM (ŝ = 1.15/1.94) every anchoring variant increases the SE(3) error on both sequences; for DPVO (ŝ = 0.42/0.45) the SE(3) error falls from 8.98 to 3.13 m and from 7.25 to 2.84 m while the Sim(3) shape error rises from 0.79 to 3.04 m and from 0.53 to 2.83 m" |
| 17 | 191 | "The gain and sign … are fitted by least squares against the reference" | "The barometer is converted to depth with the nominal gain (ρg) and a fixed sign; a variant with the gain fitted against the reference is reported as an upper bound only" (after implementing M3) |
| 18 | 191 | "replacing the vertical coordinate reduces the Sim(3) shape error (from 2.949 to the value in Table 8 on MC-1)" | Add a Sim(3) column to `t_anchor` and cite the macro: "(from \TartanVORawOneSimATE{} to \TartanVOAnchorOneSimATE\,m on MC-1)" |
| 19 | 191 | "In no cell does depth anchoring produce a metric trajectory from a non-metric one." | Only if M2 confirms; otherwise: "In no cell does depth anchoring produce a trajectory that is both metric and shape-preserving." |
| 20 | 199 | "DROID-SLAM and DPVO run near or above the 20 Hz frame rate … (about 21 and 13 frames per second" | "DROID-SLAM runs at about 21 frames per second and DPVO at about 13 on the RTX 5060 Ti" |
| 21 | 204 | "the 95th-percentile acceleration is 0.124–0.128 m/s², about one percent of gravity" | append: "(an upper bound, since it is obtained by double-differencing 20 Hz reference positions and is therefore noise-inflated)" |
| 22 | 204 | "and rotation is dominated by yaw, which does not tilt gravity" | "and rotation is dominated by yaw (median pitch/roll rates … °/s, Table 1), which does not tilt gravity" (add the statistics) |
| 23 | 210 | "An oracle that picks, per 10 s window, the best of the passing systems" | "An oracle that picks, per 10 s window, the best of the gated candidate systems by SE(3) ATE" (after recomputing) — or delete the subsection |
| 24 | 217 | "systems whose errors differ by a few decimetres cannot be ranked" | "systems whose errors differ by less than the (unquantified) error of the reference cannot be ranked; we treat differences below ≈ X m as unresolved, where X is [derived from …]" |
| 25 | 226 | "which explains both the inertial systems' scale behaviour and the limited value of post-hoc depth anchoring for estimators that are already near-metric" | "which is consistent with ORB-SLAM3's unreliable scale initialisation and with the failure of vertical-only anchoring to repair horizontal scale" |
| 26 | 32 (Abstract) | "two learned monocular VO pipelines (DPVO, DROID-SLAM)" | "two learned monocular VO/SLAM pipelines (DPVO, DROID-SLAM)" |
| 27 | 71 | "computed from the pseudo-ground-truth (20 Hz)" | "computed from the pseudo-ground-truth samples matched to the 20 Hz image stream" |
| 28 | 89 | "which is unaffected by the medium" | "which we assume unaffected by the medium (the refractive shift of the effective projection centre is not modelled)" |

---

## 5. Strengths (for balance)

- The protocol section is the best part of the paper: the yield gate (30-pose ORB-SLAM3 run scoring 6 mm), the scale-collapse gate, Sim(3)/SE(3)/ŝ side-by-side, and the fixed-horizon RPE are each motivated by a concrete defect the authors found in their own earlier pipeline. This is a real service to the community.
- Honest pGT treatment, single-run disclosure, negative results (anchoring, oracle) kept.
- Full failure taxonomy (yield / scale / crash) rather than silent omission.
- Every number macro-generated from one CSV — and the two prose errors found (M5, M6) are exactly the places where that discipline lapsed, which supports extending it to extremum selection.

## 6. Review limits

No trajectories were re-run or re-scored for this review; claims were checked only against `numbers.tex`, the tables, the canonical CSV, and two source files. The anchoring-axis concern (M2) is inferred from code reading and the `cam_body_offset_deg` column; the authors should confirm it numerically. Related-work suggestions in M15 must be verified against the actual papers before citing.
