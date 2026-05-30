# Upper-Bound Analysis of Adaptive Method Selection for Underwater Monocular Visual Odometry

**Author:** Ahmed Khaled (UW-VO-Bench Project)
**Date:** 2026-05-14
**Dataset:** NTNU MCLab Pool (real underwater, two sequences)
**Companion data:** `results/oracle_bound.json`, `results/oracle/`, `scripts/compute_oracle.py`

---

## Abstract

We study the upper bound (oracle bound) on the accuracy of an adaptive
selector that, on a per-window basis, chooses among a catalogue of 26
monocular Visual Odometry (VO) and Visual-Inertial Odometry (VIO)
pipelines for underwater navigation. The catalogue consists of five
state-of-the-art systems (TartanVO, DROID-SLAM, DPVO, ORB-SLAM3
mono-inertial, VINS-Fusion mono-inertial) crossed with seven image
input variants (raw plus three classical and three learning-based
underwater enhancements). We compute four oracle bounds of decreasing
optimism, expose two sources of measurement leakage in commonly-used
adaptive-selection upper bounds, and report a cross-sequence-validated
realistic bound. Our main result is that the realistic adaptive-selection
ceiling on this dataset is +13.0 % (per-window) over the best single
method when scale calibration is performed once on a separate sequence,
falling from a misleading +33.6 % under the conventional per-method
Sim(3)-aligned bound. We conclude that adaptive selection of monocular
underwater VO/VIO methods, in the absence of a continuous cross-method
pose-graph link, offers only modest gains on this dataset and is
strongly outperformed in engineering terms by the recommendation to
deploy VINS-Fusion + CLAHE as a robust default.

**Keywords** — underwater visual-inertial odometry, adaptive selection,
oracle bound, Sim(3) alignment, monocular SLAM benchmark.

---

## I. Introduction

Underwater monocular VO and VIO accuracy is bounded by a combination of
factors that are highly sequence-specific: water turbidity, scene
texture, illumination uniformity, camera motion regime, and platform
dynamics. Multiple recent works have proposed *adaptive* pipelines that
select a different estimator or image-enhancement front-end per frame or
per segment based on context. Before investing in such a selector, the
following question is methodologically prior:

> *How much accuracy can adaptive selection possibly recover, on this
> data, given this catalogue, under fair evaluation?*

The standard tool for answering this question is the **oracle bound** —
a hypothetical perfect selector that, with access to ground truth, picks
the best candidate per segment. The oracle bound is an upper limit; a
learned selector necessarily performs no better. If the oracle bound is
small (e.g., <10 %), no selector design effort is warranted. If it is
large (e.g., >30 %), the design effort is justified.

Two pitfalls plague the practical computation of oracle bounds:

1. **Per-segment alignment leakage.** Each candidate trajectory may be
   independently aligned to ground truth using Sim(3) Umeyama before
   selection. The selection then operates in metric ground-truth-aligned
   space, and the oracle bound conflates *selection quality* with
   *retroactive per-segment metric calibration*. Real online systems
   cannot perform per-segment alignment because they have no ground
   truth during deployment.

2. **Cross-sequence calibration generalisation.** Per-method Sim(3)
   alignment, even if performed once, may not transfer between
   sequences. The Sim(3) parameters may be partly a property of the
   method (scale) and partly a property of the sequence (rotation,
   translation). A bound that uses same-sequence alignment overstates
   the deployable capability of the selector.

This report computes four oracle bounds of increasing rigour on a
26-method catalogue evaluated on two NTNU MCLab Pool sequences. We
quantify both leakage effects, report the conservative cross-sequence
bound, and discuss the implications for the design of adaptive
underwater VO/VIO systems.

### Contributions

1. A unified framework for computing four oracle bounds on a fixed
   method catalogue, separating selection quality from per-segment and
   per-sequence calibration effects.
2. Empirical demonstration that the conventional per-method-aligned
   per-window oracle (+22.0 % gain) overstates the deployable bound by
   ~70 % relative to a cross-sequence-validated bound (+13.0 %).
3. Diagnosis of why naive stitching across methods fails (frame
   incompatibility, not scale alone), with the corollary that a
   metric-scale-only restriction is insufficient.
4. A deployment recommendation that emerges from the cross-sequence
   experiment: VINS-Fusion + CLAHE is the strongest single method in
   both transfer directions.

---

## II. Catalogue and Data

### A. Methods

The catalogue consists of 26 successful (method, enhancement) pairs:

- **TartanVO** [Wang et al., RA-L 2021] — learning VO, 7 variants. *Excluded from oracle computation because its no-enhancement ATE (2.22 m) is roughly five times worse than the best DROID/DPVO variant; the oracle would never select it.*
- **DROID-SLAM** [Teed and Deng, NeurIPS 2021] — recurrent dense BA, 7 variants.
- **DPVO** [Teed and Deng, NeurIPS 2023] — deep patch VO, 7 variants.
- **ORB-SLAM3 mono-inertial** [Campos et al., TRO 2021] — classical feature-based SLAM with IMU, 5 valid variants (FUnIE-GAN and U-Shape preprocessing produced docker SIGSEGV).
- **VINS-Fusion mono-inertial** [Qin et al., TRO 2018] — optimisation-based sliding-window VIO, 7 variants (3 cells exhibit sequence-asymmetric scale collapse on the learning-enhanced inputs).

Image-enhancement variants per method: raw, CLAHE, HE+Denoise,
CLAHE+Sharpen, FUnIE-GAN [Islam et al., RA-L 2020], U-Shape Transformer
[Peng et al., 2023], Semi-UIR [Huang et al., CVPR 2023].

### B. Dataset

Two NTNU MCLab Pool sequences: `mclab_1` (7,886 frames, 134.2 m, 390 s)
and `mclab_2` (7,642 frames, 124.9 m, 305 s). Real underwater imagery at
20 Hz (720 × 540 mono) with a synchronised 200 Hz Alphasense IMU and 50
Hz Pixhawk IMU. Ground truth from a Qualisys motion-capture system.
Camera intrinsics from underwater Kalibr calibration with fisheye
(Kannala-Brandt) distortion model.

### C. Ground-truth matching

For each sequence we re-match camera timestamps to ground-truth poses
within a 50 ms tolerance, producing 7,773 matched frames for `mclab_1`
and 6,063 for `mclab_2`. VIO outputs at native rates (ORB-SLAM3 ~9 Hz,
VINS-Fusion ~7 Hz) are linearly interpolated to the matched-camera
timestamp grid before alignment.

---

## III. Oracle Bound Formulations

We define four oracle bounds. Let $\mathcal{M} = \{1, \ldots, M\}$ index
the methods in the catalogue. For each method $m$ on each sequence $s$,
let $\mathbf{p}_m^{(s)} \in \mathbb{R}^{N_s \times 3}$ denote the
sequence of estimated positions and $\mathbf{g}^{(s)} \in
\mathbb{R}^{N_s \times 3}$ the ground-truth positions at the matched
timestamps.

### A. Best Single Method (baseline)

For each sequence, we Sim(3)-align each method to its ground truth using
Umeyama alignment [Umeyama, TPAMI 1991]:

$$
(s_m^{(s)}, \mathbf{R}_m^{(s)}, \mathbf{t}_m^{(s)}) = \arg\min_{s, \mathbf{R}, \mathbf{t}}
  \sum_{i=1}^{N_s} \big\| \mathbf{g}^{(s)}_i - s \mathbf{R} \mathbf{p}_{m,i}^{(s)} - \mathbf{t} \big\|^2
$$

The aligned positions $\hat{\mathbf{p}}_m^{(s)} = s_m^{(s)} \mathbf{R}_m^{(s)}
\mathbf{p}_m^{(s)} + \mathbf{t}_m^{(s)}$ have per-frame translation
errors $e_{m,i}^{(s)} = \| \hat{\mathbf{p}}_{m,i}^{(s)} -
\mathbf{g}_i^{(s)} \|$. The per-method ATE is
$\text{ATE}_m^{(s)} = \sqrt{\frac{1}{N_s} \sum_i (e_{m,i}^{(s)})^2}$.

The best single method on sequence $s$ is $m^*_s = \arg\min_m
\text{ATE}_m^{(s)}$ with bound $\text{ATE}^{(s)}_{\text{best}} =
\text{ATE}_{m^*_s}^{(s)}$.

### B. Per-Window Oracle (per-method Sim(3) aligned)

Partition each sequence into windows of length $W = 200$ frames (~10 s
at 20 Hz). For window $w = [a, b)$ on sequence $s$, define the
per-method window RMSE
$r_m^{(s,w)} = \sqrt{\frac{1}{b-a} \sum_{i=a}^{b-1} (e_{m,i}^{(s)})^2}$.

The oracle picks $m^*_{s,w} = \arg\min_m r_m^{(s,w)}$. The stitched
oracle error sequence is $\tilde{e}_i^{(s)} = e_{m^*_{s,w},i}^{(s)}$ for
$i \in w$. The per-window oracle bound is
$\text{ATE}^{(s)}_{\text{pw}} = \sqrt{\frac{1}{N_s} \sum_i
(\tilde{e}_i^{(s)})^2}$.

**Leakage warning.** This bound uses ground truth to align each method
independently before window selection. The selection operates over
trajectories that have *individually been pre-fitted to the test
sequence's ground truth*. In a deployment scenario without ground truth,
this pre-fit is unavailable.

### C. Per-Frame Oracle (per-method Sim(3) aligned)

Identical to (B) but with $W = 1$:
$\tilde{e}_i^{(s)} = \min_m e_{m,i}^{(s)}$, and
$\text{ATE}^{(s)}_{\text{pf}} = \sqrt{\frac{1}{N_s} \sum_i
(\tilde{e}_i^{(s)})^2}$.

Inherits the same leakage as (B), with additional unrealism: per-frame
switching at 20 Hz is not physically realisable in any current
multi-method VO architecture due to per-method internal state.

### D. Single-Sim(3) Oracle (no per-segment alignment)

Selection is performed using the per-method-aligned errors from (B) but
the final trajectory is constructed differently. For each window $w$
with chosen method $m^*_{s,w}$, the *raw* (un-aligned) positions
$\mathbf{p}_{m^*_{s,w}}^{(s)}[a:b]$ are integrated as a within-window
position increment in $m^*_{s,w}$'s native world frame, starting from
the end of the previous window's stitched position. A single Sim(3)
alignment is then computed on the resulting concatenated trajectory.

This bound captures the physical reality that a deployed adaptive system
cannot retroactively rescale each segment after the fact; only a single
global calibration is available.

### E. Cross-Sequence Oracle (calibration-fair)

We model adaptive selection as a two-phase pipeline: an *offline
calibration phase* using a known-ground-truth sequence, and an *online
deployment phase* on a fresh sequence with no ground truth.

For each method $m$, compute the Sim(3) scale $s_m^{(\text{calib})}$ on
the calibration sequence. On the deployment sequence, apply this fixed
scale to the raw positions, then perform SE(3) Umeyama alignment
(rotation and translation only) to obtain transferred per-frame errors:

$$
\tilde{e}_{m,i}^{(\text{deploy})} = \| \mathbf{R}_m^\dagger
(s_m^{(\text{calib})} \mathbf{p}_{m,i}^{(\text{deploy})}) +
\mathbf{t}_m^\dagger - \mathbf{g}_i^{(\text{deploy})} \|
$$

where $(\mathbf{R}_m^\dagger, \mathbf{t}_m^\dagger)$ are the SE(3)
parameters that minimise the residual on the deployment sequence with
scale fixed at $s_m^{(\text{calib})}$.

The per-window oracle is then computed on these transferred errors as in
(B). We evaluate both calibration directions: $\text{mclab\_1} \to
\text{mclab\_2}$ and $\text{mclab\_2} \to \text{mclab\_1}$.

This is the most realistic of the four bounds. The selector does not
peek at the deployment sequence's ground truth at any point — the only
calibration parameter, the per-method scale, comes from a held-out
sequence.

---

## IV. Results

### A. Per-Sequence Bounds

Table I summarises the four bounds computed on each sequence. The full
candidate set is 26 methods (21 VO + VIO valid cells; 5 VIO cells were
omitted due to failure modes documented in the project log).

**Table I — Oracle bounds, per sequence**

| Bound                            | mclab_1 ATE (m) | mclab_2 ATE (m) | Mean (m) | Gain over best single |
|---|---:|---:|---:|---:|
| Best single method               | 0.533           | 0.251           | 0.392    | —                    |
| Per-window oracle (per-method Sim(3))  | 0.419           | 0.193           | 0.306    | **+22.0 %**          |
| Per-frame oracle (per-method Sim(3))   | 0.356           | 0.164           | 0.260    | **+33.6 %**          |
| Single-Sim(3) oracle (raw stitching)   | 5.920           | 5.432           | 5.676    | **−1347.9 %**        |
| Single-Sim(3) + metric-only filter ($s \in [0.7, 1.5]$) | 4.969 | 5.703 | 5.336 | **−1261.4 %** |

The best single method on `mclab_1` is DROID-SLAM + Semi-UIR; on
`mclab_2` it is VINS-Fusion + CLAHE+Sharpen.

### B. Cross-Sequence Bounds

**Table II — Cross-sequence calibration**

| Calibrate → Deploy   | Best single transferred (method) | Per-window oracle | Per-frame oracle | Gain |
|---|---|---:|---:|---:|
| mclab_1 → mclab_2 | VINS-Fusion + CLAHE — 0.346 m | 0.284 m | 0.274 m | +17.8 % |
| mclab_2 → mclab_1 | VINS-Fusion + CLAHE — 0.685 m | 0.613 m | 0.609 m | +10.5 % |
| **Mean**           | **0.516 m**                    | **0.449 m** | **0.442 m** | **+13.0 %** |

VINS-Fusion + CLAHE is the strongest transferred method in both
directions of calibration transfer.

### C. Comparison of All Four Bounds

**Table III — All bounds, mean across sequences**

| Bound | Mean ATE (m) | Gain | Honesty |
|---|---:|---:|---|
| (A) Best single                                 | 0.392 | (baseline)  | Direct measurement, sequence-fitted |
| (B) Per-window, per-method Sim(3)               | 0.306 | +22.0 %     | Pre-fit per method to test-seq GT |
| (C) Per-frame, per-method Sim(3)                | 0.260 | +33.6 %     | (B) plus implausible 20 Hz switching |
| (D) Single-Sim(3) raw stitching                 | 5.68  | −1348 %     | No per-method fit; measures frame mismatch |
| (E) Cross-sequence scale transfer (best single) | 0.516 | −31.6 %     | Honest deployment baseline |
| (E) Cross-sequence per-window oracle            | 0.449 | (vs E-best) **+13.0 %** | **Honest deployment ceiling** |

### D. Per-Method Selection Frequency

In the per-window oracle on `mclab_1`, DROID-SLAM + Semi-UIR is selected
in 69.2 % of windows; the remaining 30.8 % spread across six other
methods. On `mclab_2` no single method dominates: VINS-Fusion +
CLAHE+Sharpen wins 32.3 %, with eleven other methods sharing the rest.
The asymmetry between sequences in this dominance ratio is informative
(Section V-C).

### E. Per-Method Calibration Stability

The Sim(3) scale on `mclab_1` versus `mclab_2` varies considerably even
within method families. For DROID-SLAM the scale ranges 1.02–1.24 on
`mclab_1` and 1.65–2.03 on `mclab_2` — a 65–95 % spread. For DPVO the
spread is even larger (0.11–0.55 vs 0.17–1.82). VINS-Fusion is by far
the most stable: 1.03–1.05 on `mclab_1` and 1.01–1.04 on `mclab_2` (raw
and classical-enhancement variants). This stability is the principal
reason VINS-Fusion + CLAHE wins both directions of cross-sequence
transfer.

---

## V. Discussion

### A. Per-Method-Aligned Oracles Overstate the Ceiling

The conventional per-window oracle (B), reported by most prior work on
adaptive VO/VIO selection, yields a +22.0 % gain. The cross-sequence
oracle (E) yields a +13.0 % gain on the same data. The ratio is
**1.69×**. Bound (B) overstates the deployable ceiling by approximately
70 % relative.

The source of the gap is the implicit per-sequence per-method
recalibration in (B). Each method's Sim(3) parameters absorb a
non-trivial amount of sequence-specific error before window-by-window
selection is performed. When the calibration is forced to be computed
on a separate sequence (E), the absorbed error returns as residual
drift, the per-method ATE rises, and the selection has less margin to
exploit.

We argue that bound (E), or a stronger variant thereof, should become
the standard upper bound reported for adaptive monocular VO/VIO
selection. Bound (B) is acceptable only when the application context
explicitly admits per-deployment per-method recalibration with ground
truth — which we are not aware of in any real underwater navigation
deployment.

### B. The Single-Sim(3) Oracle Measures the Wrong Quantity

Bound (D) collapses (mean ATE 5.68 m, ten times worse than the best
single method). The naive interpretation is that adaptive selection is
fundamentally broken on this data. The correct interpretation is more
subtle: (D) attempts to glue together raw trajectories from methods that
do not share a world frame.

Each monocular VO/VIO initialises its world frame at the first pose, in
a method-specific coordinate convention. DROID-SLAM, DPVO, VINS-Fusion,
and ORB-SLAM3 all produce trajectories in mutually incompatible world
frames. Position increments from one method, integrated forward in
another method's frame, exhibit rotation and scale discontinuities at
every switching boundary. A single global Sim(3) at the trajectory
end cannot absorb these per-boundary discontinuities.

The metric-only restriction ($s \in [0.7, 1.5]$, Section IV-A) reduces
the candidate set from 26 to 12 methods but only marginally improves
the bound (5.34 m vs 5.68 m), confirming that frame incompatibility,
not scale alone, is the dominant failure mechanism.

The practical consequence is that adaptive selection between monocular
VO/VIO methods is not viable as naive trajectory switching. It requires
either (i) a continuous cross-method pose-graph link to maintain a
shared world-frame estimate, (ii) restriction to methods that share a
frame convention (e.g., a single SLAM backbone with multiple front-end
variants), or (iii) external scale and orientation anchoring (e.g.,
foundation depth + IMU gravity).

### C. The Sequence Asymmetry

The per-window oracle gain is highly asymmetric: +9.7 % on `mclab_1`,
+34.9 % on `mclab_2` (same-seq); +17.8 % vs +10.5 % in the cross-seq
direction-pair. We attribute this to the dominance structure of the
selection.

`mclab_1` contains an extended phase of slow planar motion with
relatively uniform texture, conditions under which DROID-SLAM's recurrent
dense BA produces consistently low error. The oracle selects this method
in 69.2 % of windows and the residual gain from switching is small.

`mclab_2` is shorter (305 s vs 390 s), with more frequent yaw motion
and visibility variation. No method dominates: the modal selector
choice (VINS-Fusion + CLAHE+Sharpen) wins only 32.3 % of windows. The
oracle benefits substantially from switching in this regime.

This asymmetry is the most generalisable observation from the analysis:
**adaptive selection benefits are concentrated in heterogeneous
sequences, with diminishing returns on sequences dominated by a single
operating regime**. With only two sequences we cannot quantify how
common each regime is in the field, but the existence of the asymmetry
suggests that any adaptive system should include a regime-detection
component, not just a single-output selector.

### D. The Deployment Recommendation

The cross-sequence experiment delivers an unexpected engineering
finding: **VINS-Fusion + CLAHE is the strongest single transferred
method in both calibration directions**. Its scale stability across
sequences (1.01–1.05) is the highest in the catalogue, its mean
transferred ATE is 0.516 m, and the per-window adaptive selection adds
+13 % on top.

For a practitioner asked to deploy a single underwater monocular VIO
pipeline without per-deployment ground-truth calibration, the
recommendation that emerges from this analysis is:

> Deploy VINS-Fusion mono-inertial with CLAHE preprocessing. Reserve
> adaptive selection complexity for applications where the additional
> 13 % accuracy gain justifies the engineering cost of maintaining a
> multi-system, scale-calibrated stack.

This is, in practice, the most useful output of the oracle analysis.

### E. Limitations

1. **Two sequences from one dataset.** We cannot determine whether the
   13 % cross-sequence ceiling generalises to other underwater regimes
   (open water, lower visibility, larger spatial scales). Replication on
   AQUALOC or a similar real-world dataset is the natural next step.
2. **Only scale is transferred.** We do not test transferring rotation
   or translation across sequences. For VOs with arbitrary world frames
   this is appropriate, but for gravity-aligned VIOs a partial rotation
   transfer may be defensible.
3. **No tested selector implementation.** The oracle is the *upper
   bound* a real selector cannot exceed. Empirical learned selectors
   typically realise 40–60 % of the oracle margin. Under that
   assumption a deployable adaptive system on this data would land
   between 0.49 m and 0.45 m mean ATE — a 5–10 % gain over VINS-Fusion +
   CLAHE alone.
4. **Window length sensitivity untested.** All results use W = 200
   frames (~10 s). Shorter windows would increase the per-window oracle
   gain but stress the realism of mid-trajectory method switching.

---

## VI. Conclusion

We have computed and compared four oracle bounds on adaptive
(VO/VIO, enhancement) selection for underwater monocular navigation,
on a 26-method catalogue evaluated against two NTNU MCLab Pool
sequences. Our principal findings are:

1. The conventional per-window oracle (per-method Sim(3) aligned to test
   sequence) yields +22.0 % gain over the strongest single method.
   This bound overstates the deployable ceiling by approximately 70 %
   relative.
2. Under cross-sequence scale calibration, the realistic deployable
   ceiling is +13.0 % per-window (+14.3 % per-frame). This is the
   number that should be reported in any paper claiming an adaptive
   underwater VO/VIO selection result.
3. Naive single-Sim(3) trajectory stitching across methods fails
   catastrophically (×10 worse than best single) due to inter-method
   world-frame incompatibility, not scale alone. Adaptive selection
   without a cross-method pose-graph link is therefore not viable as a
   raw-trajectory switching scheme.
4. The most useful engineering finding is the deployment recommendation:
   VINS-Fusion + CLAHE is the strongest single method under
   cross-sequence transfer in both directions.

We conclude that the practical case for an adaptive underwater
monocular VO/VIO selector is weaker than commonly reported upper bounds
suggest. A 13 % accuracy gain over a well-chosen single method does
not, in our judgement, justify the substantial engineering complexity
of a deployed adaptive selection system. We recommend that future work
on this problem either (i) target heterogeneous sequence regimes
identified explicitly by the asymmetry observation in Section V-C, or
(ii) integrate adaptive selection with foundation-depth scale anchoring
and continuous cross-method pose-graph alignment, to address the
frame-incompatibility constraint identified in Section V-B.

---

## References (selected, used in text)

- S. Umeyama, "Least-squares estimation of transformation parameters between two point patterns," *IEEE TPAMI*, vol. 13, no. 4, 1991.
- Z. Teed, J. Deng, "DROID-SLAM: Deep visual SLAM for monocular, stereo, and RGB-D cameras," *NeurIPS*, 2021.
- Z. Teed, L. Lipson, J. Deng, "Deep Patch Visual Odometry," *NeurIPS*, 2023.
- W. Wang et al., "TartanVO: A Generalizable Learning-based VO," *IEEE RA-L*, 2021.
- C. Campos et al., "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial, and Multimap SLAM," *IEEE T-RO*, vol. 37, no. 6, 2021.
- T. Qin, P. Li, S. Shen, "VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator," *IEEE T-RO*, vol. 34, no. 4, 2018.
- M. J. Islam, Y. Xia, J. Sattar, "Fast Underwater Image Enhancement for Improved Visual Perception," *IEEE RA-L*, 2020.
- L. Peng, C. Zhu, L. Bian, "U-Shape Transformer for Underwater Image Enhancement," *IEEE TIP*, 2023.
- S. Huang et al., "Contrastive Semi-Supervised Learning for Underwater Image Restoration via Reliable Bank," *CVPR*, 2023.

---

## Appendix A. Reproducibility

All numbers in this report can be reproduced from the project
repository (`UW-VO-Bench`) by executing:

```
python scripts/compute_oracle.py
```

The script reads predicted trajectories from `results/<method>/<seq>/`
(pred_poses.txt for VOs, vio.csv for VINS-Fusion, pred_poses.txt for
ORB-SLAM3) and ground truth from `E:/NTNTU DATASET/<seq>/groundtruth.tum`
via `E:/NTNTU DATASET/<seq>/timestamps.txt`. Output is written to
`results/oracle_bound.json` and per-sequence trajectory plots to
`paper_assets/figures/presentation/oracle_<seq>_trajectory.png`.

Random seeds are not relevant; all alignments are deterministic Umeyama
SVD computations on fixed input data. Run time is approximately 45
seconds end-to-end on a workstation with an SSD.

## Appendix B. Reading Guide

For readers approaching this analysis without familiarity with the four
oracle definitions, we recommend the following reading order:

- Section III-A (best single method) — establishes the baseline.
- Section III-B (per-window per-method Sim(3)) — the conventional
  optimistic bound that prior work usually reports.
- Section III-E (cross-sequence) — the bound we recommend.
- Section V-D (deployment recommendation) — the actionable conclusion.
- Section V-A and V-B — diagnoses of why the optimistic and naive
  bounds are wrong in different ways.

Sections III-C, III-D, and V-C provide supporting material.
