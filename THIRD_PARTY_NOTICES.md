# Third-party data and software

## NTNU Multi-Camera Underwater Visual-Inertial Dataset

All image, inertial, pressure and reference-trajectory data used by this benchmark come from the
**Multi-Camera Underwater Visual-Inertial Dataset** recorded and released by the
**Autonomous Robots Lab, Norwegian University of Science and Technology (NTNU)**
(Mohit Singh, Mihir Dharmadhikari, Kostas Alexis), under the **BSD 3-Clause License**.

- Hugging Face: https://huggingface.co/datasets/ntnu-arl/underwater-datasets (subset-mclab, subset-fjord, calibrations)
- GitHub: https://github.com/ntnu-arl/underwater-datasets (subsets 1-3, incl. motion-capture ground truth)

The dataset itself is **not redistributed** in this repository. Files in this repository that are derived
from it (matched reference poses stored next to predicted trajectories, motion statistics, the single
example frame shown in the paper's image-stream figure) remain subject to the dataset's BSD 3-Clause
License and to the copyright of its authors.

If you use this benchmark, cite the dataset as its authors request:

> M. Singh, M. Dharmadhikari, K. Alexis, "An Online Self-calibrating Refractive Camera Model with
> Application to Underwater Odometry," IEEE ICRA 2024, pp. 10005-10011. doi:10.1109/ICRA57147.2024.10610643

and, for the reference trajectories (ReAqROVIO):

> M. Singh, K. Alexis, "Online Refractive Camera Model Calibration in Visual Inertial Odometry,"
> IEEE/RSJ IROS 2024, pp. 12609-12616. doi:10.1109/IROS58592.2024.10802302

## HAUD: High-Accuracy Underwater Dataset (Shanghai Jiao Tong University)

The motion-capture validation of the paper (Sect. "Validation against motion capture") additionally uses four
sequences (02, 04, 07, 09) of **HAUD**, recorded and released by the Brain-Inspired Application Technology
Center, Shanghai Jiao Tong University (Yang Song, Jiuchao Qian, Ruihang Miao, Wuyang Xue, Rendong Ying,
Peilin Liu): ZED2 left camera, ZED2 IMU, camera/IMU/marker calibration files and the motion-capture
trajectories. Dataset page: https://bat.sjtu.edu.cn/zh/haud-dataset/ . The page states **no licence**; the
copyright of the data remains with its authors, the data are **not redistributed** here, and only derived
files (matched reference poses next to predicted trajectories, scored metrics) are kept in this repository.

If you use those results, cite the dataset as:

> Y. Song, J. Qian, R. Miao, W. Xue, R. Ying, P. Liu, "HAUD: A High-Accuracy Underwater Dataset for
> Visual-Inertial Odometry," 2021 IEEE Sensors, pp. 1-4. doi:10.1109/SENSORS47087.2021.9639465

## Estimators and enhancement networks

ORB-SLAM3 (GPLv3), VINS-Fusion (GPLv3), DROID-SLAM (BSD-3), DPVO (MIT), TartanVO (BSD-3), FUnIE-GAN,
U-Shape Transformer and Semi-UIR are used unmodified under their own licences and are not redistributed
here except as build instructions (Dockerfiles). See each project's repository for its licence text.
