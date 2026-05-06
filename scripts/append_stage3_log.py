"""One-shot: append exp_030-034 to results/experiment_log.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "experiment_log.json"
DATE = "2026-05-02"


def load_metrics(p: Path) -> dict:
    return json.loads(p.read_text())


def stage3_entry(eid, model, sequences, modifications, results_dir, summary, findings, repro):
    return {
        "id": eid,
        "date": DATE,
        "model": model,
        "dataset": "NTNU MCLab",
        "sequences": sequences,
        "stage": "Stage 3: Metric Scale Recovery",
        "modifications": modifications,
        "preprocessing": "varies (see modifications)",
        "scale_source": "barometer pressure (offline calibration)" if "pressure" in modifications.lower() else "cross-model agreement",
        "results_dir": results_dir,
        "summary": summary,
        "key_findings": findings,
        "reproduce_command": repro,
    }


# ── exp_030 — TartanVO + pressure Z-replacement ─────────────────────────────
m1 = load_metrics(ROOT / "results/scale_pressure/tartanvo/mclab_1/metrics.json")
m2 = load_metrics(ROOT / "results/scale_pressure/tartanvo/mclab_2/metrics.json")
exp_030 = stage3_entry(
    "exp_030", "TartanVO + Pressure Z-replacement",
    ["mclab_1", "mclab_2"],
    "Replace predicted Z column with calibrated barometer Z (Method A). Z anchored "
    "to metric depth via offline linear regression (slope ~ -40 Pa/m).",
    "results/scale_pressure/tartanvo/",
    {
        "method": "pressure_z_replacement",
        "source_pred": "tartanvo_mclab_undistorted (exp_003b)",
        "mclab_1": {"sim3_ate_baseline": m1["baseline"]["sim3_ate_rmse"],
                    "se3_ate_baseline":  m1["baseline"]["se3_ate_rmse"],
                    "sim3_ate_fused":    m1["fused"]["sim3_ate_rmse"],
                    "se3_ate_fused":     m1["fused"]["se3_ate_rmse"],
                    "scale_gap_baseline": m1["baseline"]["scale_gap_m"],
                    "scale_gap_fused":    m1["fused"]["scale_gap_m"],
                    "delta_se3":          m1["delta_se3_rmse"]},
        "mclab_2": {"sim3_ate_baseline": m2["baseline"]["sim3_ate_rmse"],
                    "se3_ate_baseline":  m2["baseline"]["se3_ate_rmse"],
                    "sim3_ate_fused":    m2["fused"]["sim3_ate_rmse"],
                    "se3_ate_fused":     m2["fused"]["se3_ate_rmse"],
                    "scale_gap_baseline": m2["baseline"]["scale_gap_m"],
                    "scale_gap_fused":    m2["fused"]["scale_gap_m"],
                    "delta_se3":          m2["delta_se3_rmse"]},
    },
    [
        "mclab_1: SE3 ATE 3.39m -> 2.07m (clean win, scale gap 0.26m -> 0.002m, near-perfect metric)",
        "mclab_2: marginal improvement (5.52m -> 5.46m); pred frame is less gravity-aligned here",
        "Z-replacement only safe when the predicted Z column was contaminated with rotational drift (it was for TartanVO mclab_1)",
        "Establishes 'operating envelope' for the method",
    ],
    "python scripts/fuse_pressure_scale.py --pred-dir results/tartanvo_mclab_undistorted --out-dir results/scale_pressure/tartanvo --label exp_030_tartanvo")

# ── exp_031 — DROID + pressure Z-replacement (negative result) ──────────────
m1 = load_metrics(ROOT / "results/scale_pressure/droid_semiuir/mclab_1/metrics.json")
m2 = load_metrics(ROOT / "results/scale_pressure/droid_semiuir/mclab_2/metrics.json")
exp_031 = stage3_entry(
    "exp_031", "DROID-SLAM (+ Semi-UIR) + Pressure Z-replacement",
    ["mclab_1", "mclab_2"],
    "Same Z-replacement applied to DROID best variant. Negative result (intended): tests whether method generalises across models.",
    "results/scale_pressure/droid_semiuir/",
    {
        "method": "pressure_z_replacement",
        "source_pred": "droid_slam_mclab_semiuir (exp_016)",
        "mclab_1": {"sim3_ate_baseline": m1["baseline"]["sim3_ate_rmse"],
                    "se3_ate_baseline":  m1["baseline"]["se3_ate_rmse"],
                    "sim3_ate_fused":    m1["fused"]["sim3_ate_rmse"],
                    "se3_ate_fused":     m1["fused"]["se3_ate_rmse"],
                    "scale_gap_baseline": m1["baseline"]["scale_gap_m"],
                    "scale_gap_fused":    m1["fused"]["scale_gap_m"],
                    "delta_se3":          m1["delta_se3_rmse"]},
        "mclab_2": {"sim3_ate_baseline": m2["baseline"]["sim3_ate_rmse"],
                    "se3_ate_baseline":  m2["baseline"]["se3_ate_rmse"],
                    "sim3_ate_fused":    m2["fused"]["sim3_ate_rmse"],
                    "se3_ate_fused":     m2["fused"]["se3_ate_rmse"],
                    "scale_gap_baseline": m2["baseline"]["scale_gap_m"],
                    "scale_gap_fused":    m2["fused"]["scale_gap_m"],
                    "delta_se3":          m2["delta_se3_rmse"]},
    },
    [
        "mclab_1: SE3 ATE 1.78m -> 5.12m (-3.34m worse) — DROID's pred Z carried REAL trajectory info (loop closure produced near-metric scale already; gap was only 0.25m)",
        "mclab_2: 4.76m -> 5.45m (-0.69m worse)",
        "Z-replacement OVERWRITES correct data when baseline scale gap is already small. Method has a clear operating envelope: helps in proportion to baseline scale gap.",
    ],
    "python scripts/fuse_pressure_scale.py --pred-dir results/droid_slam_mclab_semiuir --out-dir results/scale_pressure/droid_semiuir --label exp_031_droid")

# ── exp_032 — DPVO + pressure Z-replacement ──────────────────────────────────
m1 = load_metrics(ROOT / "results/scale_pressure/dpvo_clahesharp/mclab_1/metrics.json")
m2 = load_metrics(ROOT / "results/scale_pressure/dpvo_clahesharp/mclab_2/metrics.json")
exp_032 = stage3_entry(
    "exp_032", "DPVO (+ CLAHE+Sharpen) + Pressure Z-replacement",
    ["mclab_1", "mclab_2"],
    "Same Z-replacement applied to DPVO best variant. DPVO has catastrophic baseline scale gap on mclab_1 (4.12m).",
    "results/scale_pressure/dpvo_clahesharp/",
    {
        "method": "pressure_z_replacement",
        "source_pred": "dpvo_mclab_clahe_sharpen (exp_023)",
        "mclab_1": {"sim3_ate_baseline": m1["baseline"]["sim3_ate_rmse"],
                    "se3_ate_baseline":  m1["baseline"]["se3_ate_rmse"],
                    "sim3_ate_fused":    m1["fused"]["sim3_ate_rmse"],
                    "se3_ate_fused":     m1["fused"]["se3_ate_rmse"],
                    "scale_gap_baseline": m1["baseline"]["scale_gap_m"],
                    "scale_gap_fused":    m1["fused"]["scale_gap_m"],
                    "delta_se3":          m1["delta_se3_rmse"]},
        "mclab_2": {"sim3_ate_baseline": m2["baseline"]["sim3_ate_rmse"],
                    "se3_ate_baseline":  m2["baseline"]["se3_ate_rmse"],
                    "sim3_ate_fused":    m2["fused"]["sim3_ate_rmse"],
                    "se3_ate_fused":     m2["fused"]["se3_ate_rmse"],
                    "scale_gap_baseline": m2["baseline"]["scale_gap_m"],
                    "scale_gap_fused":    m2["fused"]["scale_gap_m"],
                    "delta_se3":          m2["delta_se3_rmse"]},
    },
    [
        "mclab_1: SE3 ATE 5.73m -> 3.56m (+2.17m better) — confirms hypothesis: large baseline gap implies Z column was drift, replacement helps",
        "mclab_2: 4.88m -> 5.39m (-0.52m, slight degradation; baseline gap was already 0.06m)",
        "Pattern across exp_030/031/032: helps iff baseline scale gap > ~1m; otherwise neutral or hurts",
    ],
    "python scripts/fuse_pressure_scale.py --pred-dir results/dpvo_mclab_clahe_sharpen --out-dir results/scale_pressure/dpvo_clahesharp --label exp_032_dpvo")

# ── exp_033 — Cross-model scale fusion (3 sub-configs) ──────────────────────
m_raw_1 = load_metrics(ROOT / "results/scale_crossmodel/raw/mclab_1/metrics.json")
m_raw_2 = load_metrics(ROOT / "results/scale_crossmodel/raw/mclab_2/metrics.json")
m_best_1 = load_metrics(ROOT / "results/scale_crossmodel/best/mclab_1/metrics.json")
m_best_2 = load_metrics(ROOT / "results/scale_crossmodel/best/mclab_2/metrics.json")
m_p_1 = load_metrics(ROOT / "results/scale_crossmodel/best_pressure/mclab_1/metrics.json")
m_p_2 = load_metrics(ROOT / "results/scale_crossmodel/best_pressure/mclab_2/metrics.json")

exp_033 = stage3_entry(
    "exp_033", "Cross-model scale fusion (DROID + DPVO)",
    ["mclab_1", "mclab_2"],
    "Sim(3)-align DPVO trajectory to DROID trajectory (no GT used), then average. "
    "Three configs: (a) raw baselines, (b) best Stage-2 variants, (c) +pressure-Z anchor.",
    "results/scale_crossmodel/{raw,best,best_pressure}/",
    {
        "method": "cross_model_fusion",
        "shape_rmse_m_raw": {"mclab_1": m_raw_1["cross_align"]["shape_rmse_m"],
                             "mclab_2": m_raw_2["cross_align"]["shape_rmse_m"]},
        "scale_ratio_dpvo_to_droid": {"raw_mclab_1": m_raw_1["cross_align"]["scale_ratio_dpvo_to_droid"],
                                       "raw_mclab_2": m_raw_2["cross_align"]["scale_ratio_dpvo_to_droid"],
                                       "best_mclab_1": m_best_1["cross_align"]["scale_ratio_dpvo_to_droid"],
                                       "best_mclab_2": m_best_2["cross_align"]["scale_ratio_dpvo_to_droid"]},
        "raw_mclab_1": {"droid_se3": m_raw_1["components"]["droid_only"]["se3_ate_rmse"],
                        "dpvo_se3":  m_raw_1["components"]["dpvo_only"]["se3_ate_rmse"],
                        "fused_se3": m_raw_1["components"]["fused"]["se3_ate_rmse"]},
        "raw_mclab_2": {"droid_se3": m_raw_2["components"]["droid_only"]["se3_ate_rmse"],
                        "dpvo_se3":  m_raw_2["components"]["dpvo_only"]["se3_ate_rmse"],
                        "fused_se3": m_raw_2["components"]["fused"]["se3_ate_rmse"]},
        "best_mclab_1": {"droid_se3": m_best_1["components"]["droid_only"]["se3_ate_rmse"],
                         "dpvo_se3":  m_best_1["components"]["dpvo_only"]["se3_ate_rmse"],
                         "fused_se3": m_best_1["components"]["fused"]["se3_ate_rmse"]},
        "best_mclab_2": {"droid_se3": m_best_2["components"]["droid_only"]["se3_ate_rmse"],
                         "dpvo_se3":  m_best_2["components"]["dpvo_only"]["se3_ate_rmse"],
                         "fused_se3": m_best_2["components"]["fused"]["se3_ate_rmse"]},
        "best_pressure_mclab_1": {"fused_se3": m_p_1["components"]["fused"]["se3_ate_rmse"]},
        "best_pressure_mclab_2": {"fused_se3": m_p_2["components"]["fused"]["se3_ate_rmse"]},
    },
    [
        "DPVO and DROID agree on trajectory SHAPE (Sim(3) shape RMSE 0.32-0.70m on 130m paths) but differ in scale by ~3.5x",
        "raw mclab_1: Fused 1.75m beats DROID alone 1.83m (rescues DPVO's catastrophic 9.16m)",
        "Fusion is a SAFETY NET: never much better than the better model, but rescues the weaker one. Useful for Stage 4 agentic selection.",
        "Adding pressure-Z anchor on top of fused trajectory HURTS (same gravity-alignment failure as exp_031 — fused frame is not gravity-aligned)",
        "Shape-RMSE between models is itself a reliable confidence signal — actionable for runtime model selection",
    ],
    "python scripts/fuse_cross_model.py --droid-dir results/droid_slam_mclab --dpvo-dir results/dpvo_mclab --out-dir results/scale_crossmodel/raw --label exp_033a_crossmodel_raw")

# ── exp_034 — Fixed IMU EKF (rotation-skip) ─────────────────────────────────
exp_034 = {
    "id": "exp_034",
    "date": DATE,
    "model": "TartanVO + Alphasense IMU loose EKF (fixed)",
    "dataset": "NTNU MCLab",
    "sequences": ["mclab_1", "mclab_2"],
    "stage": "Stage 3: Metric Scale Recovery",
    "modifications": "exp_004c retry: skip orientation update (--no-rotation-update); EKF treats VO rotation as truth, IMU only contributes accel-> velocity. Static bias init was attempted but disabled because pre-t0 IMU window was non-stationary (ba_x ~ -2.76 m/s^2).",
    "preprocessing": "TartanVO exp_003b output (UW Kalibr calib)",
    "scale_source": "VO (no IMU scale anchor in loose-coupling)",
    "results_dir": "results/fusion_ekf_v2/",
    "summary": {
        "method": "loose_ekf_v2_translation_only",
        "mclab_1": {"sim3_ate_baseline": 3.125, "sim3_ate_ekf": 3.041,
                    "se3_ate_ekf": 3.324, "scale_ekf": 0.814,
                    "scale_gap_ekf": 0.283, "delta_sim3": 0.084},
        "mclab_2": {"sim3_ate_baseline": 4.833, "sim3_ate_ekf": 4.827,
                    "se3_ate_ekf": 5.465, "scale_ekf": 0.559,
                    "scale_gap_ekf": 0.637, "delta_sim3": 0.006},
    },
    "key_findings": [
        "exp_004c failure was caused by R_rot too tight + rotation conflict with IMU; rotation-skip prevents it",
        "But scale stays at 0.814 (=baseline 0.818) — loose EKF adds NO metric scale recovery",
        "Tight-coupled VIO would be needed to get IMU scale benefit; loose coupling treats IMU as smoothing only",
        "Negative result, but contrasts cleanly with Method A (pressure works when applicable) and Method B (cross-model fusion is a safety net)",
        "Static bias init from pre-t0 window failed (window was not actually stationary): ba_x ~ -2.76 m/s^2 caused covariance to diverge",
    ],
    "reproduce_command": "python scripts/run_loose_ekf.py --no-rotation-update --R_pos 0.05 --out-dir results/fusion_ekf_v2",
}


def main():
    log = json.loads(LOG.read_text())
    existing = {e["id"] for e in log}
    new = []
    for e in [exp_030, exp_031, exp_032, exp_033, exp_034]:
        if e["id"] in existing:
            print(f"  skip {e['id']} (already in log)")
            continue
        new.append(e)
        print(f"  add  {e['id']}: {e['model']}")
    log.extend(new)
    LOG.write_text(json.dumps(log, indent=2))
    print(f"\nLog now has {len(log)} entries; appended {len(new)}")


if __name__ == "__main__":
    main()
