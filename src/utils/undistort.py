"""
Fisheye undistortion utility for NTNU underwater cameras.

The NTNU AlphaSense cameras use the equidistant (Kannala-Brandt) distortion
model — the same as OpenCV's fisheye module. Images must be undistorted before
feeding to VO systems that assume a standard pinhole camera model.

Workflow:
    K_raw = camera matrix with raw (distorted) intrinsics
    D     = [k1, k2, k3, k4] equidistant distortion coefficients
    K_new, map1, map2 = build_undistort_maps(K_raw, D, image_size)
    # K_new is the new pinhole intrinsic matrix for undistorted images
    undist = undistort_image(img, map1, map2)
"""

import cv2
import numpy as np


def build_undistort_maps(K_raw: np.ndarray, D: np.ndarray, image_size: tuple):
    """
    Precompute undistortion remap maps for the equidistant (fisheye) model.

    Args:
        K_raw:      (3,3) float64 camera matrix with raw fisheye intrinsics
        D:          (4,) float64 distortion coefficients [k1, k2, k3, k4]
        image_size: (width, height) of input images

    Returns:
        K_new:  (3,3) float64 new pinhole camera matrix for undistorted images
        map1:   x-remap map (CV_16SC2) for cv2.remap
        map2:   y-remap map for cv2.remap
    """
    K_raw = np.asarray(K_raw, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).reshape(4, 1)

    # balance=0: keep all valid pixels (maximise FOV, may add black borders)
    K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K_raw, D, image_size, np.eye(3), balance=0.0
    )
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K_raw, D, np.eye(3), K_new, image_size, cv2.CV_16SC2
    )
    return K_new, map1, map2


def build_undistort_maps_radtan(K_raw: np.ndarray, D: np.ndarray, image_size: tuple, alpha: float = 0.0):
    """
    Undistortion maps for the pinhole + radial-tangential (Brown-Conrady, Kalibr "radtan") model.
    Used for the HAUD dataset (ZED2 behind a flat port, calibrated under water).

    Args:
        K_raw:      (3,3) camera matrix of the distorted image
        D:          (4,) [k1, k2, p1, p2]
        image_size: (width, height)
        alpha:      0 = only valid pixels (no black border), 1 = keep all source pixels
    Returns K_new, map1, map2 (same contract as build_undistort_maps).
    """
    K_raw = np.asarray(K_raw, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).reshape(-1)
    K_new, _ = cv2.getOptimalNewCameraMatrix(K_raw, D, image_size, alpha, image_size)
    map1, map2 = cv2.initUndistortRectifyMap(K_raw, D, np.eye(3), K_new, image_size, cv2.CV_16SC2)
    return K_new, map1, map2


def undistort_image(img: np.ndarray, map1: np.ndarray, map2: np.ndarray) -> np.ndarray:
    """Apply precomputed undistortion maps to a single image."""
    return cv2.remap(img, map1, map2,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)
