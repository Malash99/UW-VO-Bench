"""Sanity tests for IMU init + pre-integration.

Run from project root:
    python -m pytest tests/test_imu_preintegration.py -v
or:
    python tests/test_imu_preintegration.py
"""

import sys
from pathlib import Path

# Allow `from src...` when invoked directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.fusion.io import ImuStream, load_imu_csv
from src.fusion.imu_init import init_from_imu, GRAVITY_MAGNITUDE
from src.fusion.imu_preintegration import preintegrate


def _synthetic_static_imu(duration_s: float = 2.0, rate_hz: float = 200.0,
                          accel_noise: float = 0.005, gyro_noise: float = 1e-4,
                          seed: int = 0) -> ImuStream:
    rng = np.random.default_rng(seed)
    n = int(duration_s * rate_hz)
    t = np.arange(n) / rate_hz
    # Stationary, upright: accel reads -g in body Z (gravity is -Z world, so specific
    # force opposing it is +Z body when upright). Convention: accel measures specific
    # force; for stationary upright IMU with Z-up world that's [0, 0, +g].
    a = np.tile([0.0, 0.0, GRAVITY_MAGNITUDE], (n, 1)) + rng.normal(0, accel_noise, (n, 3))
    g = rng.normal(0, gyro_noise, (n, 3))
    return ImuStream(timestamps=t, accel=a, gyro=g)


def test_static_imu_init():
    """Stationary upright IMU → R_world_imu0 ≈ I, biases ≈ 0."""
    imu = _synthetic_static_imu()
    res = init_from_imu(imu, window_s=1.0)
    assert res.stationary_window is not None, "should detect stationary segment"
    assert np.allclose(res.R_world_imu0, np.eye(3), atol=1e-2), \
        f"R_world_imu0 should be ~identity, got\n{res.R_world_imu0}"
    assert np.allclose(res.gyro_bias, 0, atol=1e-3)
    assert np.allclose(res.g_world, [0, 0, -GRAVITY_MAGNITUDE])
    print(f"[PASS] static init: window={res.stationary_window}, "
          f"gyro_bias={res.gyro_bias}, R_diag={np.diag(res.R_world_imu0)}")


def test_preintegration_static():
    """Pre-integrating stationary IMU with bias = mean(accel - g) → near-zero deltas.

    The trick: in pre-integration, gravity is REMOVED externally (in predict_state),
    so a stationary IMU should produce dR≈I, dv≈0, dp≈0 only if we tell the
    pre-integration that the accelerometer bias = +g. Here we instead pass
    accel_bias = mean(accel) so the corrected accel ≈ 0.
    """
    imu = _synthetic_static_imu(duration_s=1.0)
    accel_bias = imu.accel.mean(axis=0)   # absorbs gravity for this test
    gyro_bias = imu.gyro.mean(axis=0)
    pre = preintegrate(imu, accel_bias, gyro_bias)
    assert pre.n_samples == len(imu.timestamps)
    assert abs(pre.dt - (imu.timestamps[-1] - imu.timestamps[0])) < 1e-3
    R_err = np.linalg.norm(pre.dR - np.eye(3))
    assert R_err < 5e-3, f"dR should be ~I, ||dR-I||={R_err:.4f}"
    assert np.linalg.norm(pre.dv) < 0.05, f"dv should be ~0, got {pre.dv}"
    assert np.linalg.norm(pre.dp) < 0.05, f"dp should be ~0, got {pre.dp}"
    print(f"[PASS] static preintegration: dt={pre.dt:.3f}s, |dR-I|={R_err:.4f}, "
          f"|dv|={np.linalg.norm(pre.dv):.4f}, |dp|={np.linalg.norm(pre.dp):.4f}")


def test_real_alphasense_init():
    """Smoke test: init from actual mclab_1 Alphasense IMU."""
    csv = Path(__file__).resolve().parents[1] / "tests" / "_alphasense_smoke.csv"
    real = Path("E:/NTNTU DATASET/mclab_1/imu_alphasense.csv")
    if not real.is_file():
        print(f"[SKIP] real IMU not present at {real}")
        return
    imu = load_imu_csv(real)
    # Use only the first 5 seconds for speed
    cutoff = imu.timestamps[0] + 5.0
    mask = imu.timestamps < cutoff
    imu_short = ImuStream(imu.timestamps[mask], imu.accel[mask], imu.gyro[mask])
    res = init_from_imu(imu_short, window_s=1.0)
    print(f"[INFO] real Alphasense init: stationary_window={res.stationary_window}")
    print(f"       gyro_bias={res.gyro_bias}")
    print(f"       R_world_imu0:\n{res.R_world_imu0}")
    # We don't strictly assert here — just want to see that it runs and the
    # result is plausible (gyro bias < 0.1 rad/s, R close to a rotation).
    assert np.linalg.norm(res.gyro_bias) < 0.1, "gyro bias suspiciously large"
    det = np.linalg.det(res.R_world_imu0)
    assert abs(det - 1.0) < 1e-6, f"R must be a rotation, det={det}"


if __name__ == "__main__":
    test_static_imu_init()
    test_preintegration_static()
    test_real_alphasense_init()
    print("All tests passed.")
