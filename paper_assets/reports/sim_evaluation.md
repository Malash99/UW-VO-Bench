# Evaluation of Underwater Robotics Simulators for Multi-Sensor Learning Data Generation

**Author:** Ahmed Khaled (UW-VO-Bench Project)
**Date:** 2026-05-30
**Purpose:** Step 1 of the privileged-sensor teacher→student distillation plan
(`~/.claude/plans/so-look-the-needed-lexical-sky.md`). Select a simulator capable of
exporting synchronized multi-sensor underwater data (stereo + IMU + pressure + optional DVL +
ground-truth pose) for training a multi-sensor *teacher* network whose knowledge is distilled
into a monocular *student*.

> **Status: DRAFT — desk research stage.** The comparison below is compiled from official
> documentation, GitHub repositories, and published papers. Cells marked **(doc)** are claims
> from documentation that have **not yet been confirmed by hands-on testing** on our Windows 11 /
> RTX 5060 Ti machine. The hands-on spike (Section V) replaces these with measured results.

---

## I. Motivation

UW-VO-Bench established, on real NTNU MCLab underwater data, that monocular VO/VIO cannot recover
metric scale on a slow depth-keeping AUV (Martinelli unobservability; exp_040, exp_100, Stage 5/6).
A principled remedy is **learning using privileged information** (Vapnik & Vashist, 2009): train a
teacher that *sees* scale-bearing sensors (stereo, DVL, IMU, pressure), and distil that knowledge
into a monocular student that needs only one camera at inference.

This requires a source of synchronized multi-sensor underwater data with ground truth. Real
underwater datasets carrying *all* of these modalities with accurate pose ground truth are scarce
(our own NTNU rig has no DVL). A simulator is therefore the natural training-data source. The
purpose of this report is to choose one.

## II. Selection criteria

A simulator is fit for this project if it can:

1. **Export the required sensors, time-synchronized:** stereo cameras, IMU, pressure/depth,
   ground-truth pose. DVL is a bonus (enables a sim-only novelty ablation).
2. **Render plausible underwater appearance** (turbidity, backscatter, color attenuation) — this
   governs the sim-to-real gap, the project's #1 risk.
3. **Generate datasets programmatically** (scripted trajectories, headless/batch rendering).
4. **Run on Windows 11 + RTX 5060 Ti** with acceptable setup cost (native preferred; WSL2/Docker
   acceptable as a fallback).
5. **Be actively maintained** and have a usable license.

## III. Comparison (desk research)

| Simulator | Engine / visuals | Stereo | DVL | IMU | Pressure | Sonar | GT pose | API | Windows | Maintained | License |
|---|---|:--:|:--:|:--:|:--:|:--:|:--:|---|---|---|---|
| **HoloOcean** | UE5, photoreal (caustics, backscatter) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | native **Python**, ROS2 bridge | UE runs on Win; primarily Linux-deployed | active (v2.x, 2025) | MIT (+UE EULA) |
| **MARUS / marus-sensors** | Unity, turbidity/backscatter | ✅(doc) | ✅ | ✅ | ✅ | ✅ | ✅ | C#, gRPC, ROS2 | **native Unity on Win** | active (2025) | Apache-2.0 |
| **UNav-Sim** | UE5, best UW visuals | ✅ | ❌ | ❌ | ❌ | ✅ | ✅ | ROS1/2, AirSim Python | Windows-friendly | active | CC-BY-4.0 |
| **Stonefish** | custom OpenGL, Jerlov water | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | C++, ROS1/2 | **Linux only** (WSL2/Docker) | active (v1.6, ICRA'25 ML paper) | GPL-3.0 |
| DAVE | Gazebo, not photorealistic | ~(config) | ✅ | ✅ | ✅ | ✅ | ✅ | ROS1/2 (Gazebo) | WSL2 only | active (v2.0, 2025) | Apache-2.0 |
| UUV Simulator / Plankton | Gazebo, crude | ❌ | ✅ | ✅ | ✅ | ~ | ✅ | ROS1 / ROS2 | Linux | **archived 2023** | Apache-2.0 |
| URsim | Unity | ~ | ~ | ~ | ~ | ~ | ✅ | ROS1 | no | **dead ~2019** | Apache-2.0 |
| **Kinovea** | — | — | — | — | — | — | — | — | Windows app | active | — |

Legend: ✅ supported · ❌ not supported · ~ partial/unclear · (doc) claimed in docs, unverified.

### Notes on the instructor's link list
- **Kinovea is NOT a simulator** — it is a free video motion-analysis / annotation tool (manual
  frame tracking, geometric calibration on recorded video). Useful if we ever want to annotate real
  footage, but irrelevant to data generation. Flagged so it isn't mistaken for a candidate.
- **UUV Simulator** (`uuvsimulator.github.io`, `uuv_simulator`) is **archived (read-only since
  Feb 2023)**. Its ROS2 successor **Plankton** exists but shares the crude Gazebo rendering and has
  no stereo. Both are poor fits for a *vision* distillation project — avoid.
- **URsim** (SRM AUV student team) is **unmaintained since ~2019**, ROS1-only, no Windows — avoid.
- The **SWARMS / @swarmsproject819** YouTube channel and the **LinkedIn post** are context/landscape
  links, not tools.
- A recent third-party review of underwater simulators exists (arXiv:2504.06245) and broadly agrees
  with this table. Our contribution beyond it is the **hands-on, ML-data-export-focused** test on our
  specific hardware (Section V).

## IV. Recommendation

> **DECISION (2026-05-30): HoloOcean selected.** It passed every Step-1 criterion in hands-on testing
> (Section V) — native Windows, all required sensors exported synchronized and headless to E:. The
> provisional reasoning below is retained for record; MARUS stays as the documented fallback.

**Originally planned to spike these two first, in order:**

1. **HoloOcean** — the strongest *a priori* fit: native Python (no ROS required), the most complete
   sensor set including DVL, UE5 photorealism with explicit backscatter/caustics, and an explicit
   ML-data-generation heritage (used in published underwater perception papers). Main risk: it is
   primarily Linux-developed, so Windows setup needs validation.
2. **MARUS** — the strongest *Windows-native* fallback: full sensor suite runs inside the Unity
   editor on Windows, active, permissive Apache-2.0, gRPC/ROS2 export. Main risk: smaller perception-
   paper footprint; stereo via multi-camera config needs confirmation.

**Held in reserve:**
- **UNav-Sim** if photorealism turns out to be the binding constraint — but it lacks DVL/IMU/pressure,
  so it can only serve the *student* (appearance) side, not the multi-sensor *teacher*.
- **Stonefish** if both primary candidates stall — best recent ML pedigree (ICRA'25), full sensors,
  but Linux-only, so it costs a WSL2/Docker setup on our box.

**Avoid:** UUV Simulator, Plankton, URsim, DAVE-for-vision, Kinovea (per Section III notes).

## V. Hands-on spike results

### HoloOcean — TESTED 2026-05-30 — ✅ PASS (meets every Step-1 criterion)

| Field | HoloOcean (measured) |
|---|---|
| Install path | **Native Windows** (no WSL2/Docker). Python client cloned to `E:\sim-tools\HoloOcean`, installed into an isolated `uv` Python 3.11 venv (`E:\sim-tools\holoocean-venv`). Worlds redirected to E: via `HOLODECKPATH`. |
| Setup effort / blockers | ~1 session. One real gate: the repo is Unreal-EULA-locked → required linking Epic Games ↔ GitHub and accepting the org invite (interactive, user-done). Two minor install gotchas fixed: `uv` venvs ship no `pip` (use `uv pip install`); redirect var is `HOLODECKPATH` not `HOLOOCEANPATH`. |
| Version / Python | holoocean **2.3.0**, Python 3.11.15. `python_requires >=3.7` (host 3.13 too new → isolated 3.11). |
| Disk | client 1.3 GB + Ocean world **5.8 GB** (one-time, on E:). |
| Scene runs? | ✅ launches **headless** (`show_viewport=False`), world `Ocean/OpenWater`, 50 Hz, 300 ticks (~6 s sim) in well under a minute after first engine boot. |
| Scripted trajectory | ✅ 8-thruster command drives a forward depth-keeping run; GT pose moves x 0→4.32 m while **z held at −5 m** — matches the real NTNU AUV motion profile. |
| Stereo + IMU + pressure + GT, synchronized? | ✅ **300/300 frames for every sensor**, one row per tick (perfect sync). |
| DVL exported? | ✅ yes (velocity + beam ranges). Also RangeFinder (matches real rig) + VelocitySensor. |
| Headless / batch | ✅ fully scriptable, headless, no GUI interaction needed. |
| Image realism | RGB 480×640, non-black (frame means 72→132→142 as vehicle moves, max up to 244), **genuine stereo parallax (L−R mean abs diff = 1.25)**. Underwater attenuation/lighting present. |
| Output format | PNG stereo pairs + `sensors.csv` (per-tick) + `pose.tum` (GT) + `meta.json`. → `E:\UW-SIM-OUTPUT\holoocean\spike_run\`. |
| **Verdict** | **PASS — selected simulator.** Every required modality exports synchronized, headless, on native Windows, to E:. Capability fit is exact (BlueROV2 agent ≈ real platform). |

Export script (committed alongside): `E:\sim-tools\holoocean_export_spike.py` (to be promoted into the
repo as `scripts/holoocean_export.py` once generalized for Step 2 dataset generation).

### MARUS — NOT SPIKED (deferred)
HoloOcean passed every Step-1 criterion decisively, so the MARUS hands-on spike was **deprioritized**
to avoid redundant setup cost. MARUS remains the documented fallback if HoloOcean's sim-to-real
appearance gap proves too large in Step 3 (its Unity renderer is a different appearance prior, which
could help domain randomization). Revisit only if needed.

**Success criterion for Step 1: ✅ MET.** HoloOcean produces synchronized left+right camera + IMU +
pressure + DVL + ground-truth pose, generated headless via a committed script, written to E:.

## VI. References (to be verified before any paper submission)

- Vapnik & Vashist (2009), "A new learning paradigm: Learning using privileged information," *Neural Networks* 22(5-6):544–557.
- Potokar et al. (2022), "HoloOcean: An Underwater Robotics Simulator," *ICRA 2022*. + HoloOcean 2.0 (2025).
- MARUSimulator / marus-sensors — LABUST, University of Zagreb (GitHub).
- Cieślak (2019), "Stonefish: An Advanced Open-Source Simulation Tool…," *OCEANS 2019*; Grimaldi et al. (2025), "Stonefish: Supporting ML Research in Marine Robotics," *ICRA 2025*.
- UNav-Sim (2023), Open-AirLab, Khalifa University, *ICAR 2023* (arXiv:2310.11927).
- Project DAVE (2022), Field Robotics Lab (arXiv:2209.02862); v2.0 ROS2 (2025).
- Underwater-simulator review (2025), arXiv:2504.06245.

> Citation hygiene note: several arXiv IDs surfaced during research were future-dated and must be
> re-checked against the live arXiv listing before being cited in any submission.
