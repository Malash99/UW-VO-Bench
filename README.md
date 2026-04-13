# UW-VO-Bench: Underwater Visual Odometry Benchmark

Systematic evaluation of modern Visual Odometry systems on underwater data.

## Models Benchmarked

| Model | Type | Paper |
|-------|------|-------|
| TartanVO | Learning-based VO | ICRA 2021 |
| DPVO | Deep Patch VO | NeurIPS 2023 |
| DROID-SLAM | Learning-based SLAM | NeurIPS 2021 |
| LEAP-VO | Learning-based VO | CVPR 2024 |
| ORB-SLAM3 | Classical SLAM | IEEE T-RO 2021 |
| OpenVINS | Classical VIO | ICRA 2020 |

## Datasets

- **TartanAir Ocean** — synthetic underwater-like environment (640x480, 12 trajectories)
- **NTNU Underwater** — real underwater (pool + fjord), camera + IMU + GT
- **Aqualoc** — real underwater (harbor + deep sea), mono + IMU + pressure

## Quick Start

```bash
pip install -r requirements.txt
python scripts/run_tartanvo.py --trajectory P000
```

## Evaluation Metrics

- ATE RMSE (m) — Absolute Trajectory Error
- RPE (m/frame, deg/frame) — Relative Pose Error  
- Tracking Rate (%)
- Runtime (fps)
