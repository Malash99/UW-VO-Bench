"""
Underwater image enhancement utilities.

Three methods for Stage 2 benchmark:
  1. CLAHE          — Contrast Limited Adaptive Histogram Equalization (classical)
  2. HE+Denoise     — Global histogram equalization + Gaussian denoising
  3. CLAHE+Sharpen  — CLAHE followed by unsharp masking to recover edge detail

All functions operate on single grayscale or BGR uint8 images (numpy arrays).
"""

import cv2
import numpy as np


def enhance_clahe(img: np.ndarray, clip_limit: float = 2.0,
                  tile_size: int = 8) -> np.ndarray:
    """
    CLAHE: Contrast Limited Adaptive Histogram Equalization.
    Standard underwater VO preprocessing baseline.

    clip_limit: contrast limit per tile (higher = more contrast, more noise)
    tile_size:  grid size for local histogram computation
    """
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                 tileGridSize=(tile_size, tile_size))
        l_eq = clahe.apply(l)
        enhanced = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                 tileGridSize=(tile_size, tile_size))
        return clahe.apply(img)


def enhance_he_denoise(img: np.ndarray,
                       blur_ksize: int = 3) -> np.ndarray:
    """
    Global histogram equalization + Gaussian denoising.
    Simple global contrast stretching — useful as a weaker baseline
    to show that local (CLAHE) matters more than global (HE).
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        eq   = cv2.equalizeHist(gray)
        dn   = cv2.GaussianBlur(eq, (blur_ksize, blur_ksize), 0)
        return cv2.cvtColor(dn, cv2.COLOR_GRAY2BGR)
    else:
        eq = cv2.equalizeHist(img)
        return cv2.GaussianBlur(eq, (blur_ksize, blur_ksize), 0)


def enhance_clahe_sharpen(img: np.ndarray, clip_limit: float = 2.0,
                           tile_size: int = 8,
                           sharpen_amount: float = 1.5) -> np.ndarray:
    """
    CLAHE followed by unsharp masking.
    CLAHE raises local contrast; unsharp mask restores edge sharpness
    that CLAHE can blur slightly.

    sharpen_amount: strength of edge enhancement (1.0 = no change,
                    >1.0 = sharper, typical range 1.2–2.0)
    """
    clahe_img = enhance_clahe(img, clip_limit, tile_size)

    if clahe_img.ndim == 3:
        blurred = cv2.GaussianBlur(clahe_img, (0, 0), sigmaX=3)
        sharpened = cv2.addWeighted(clahe_img, sharpen_amount,
                                    blurred, -(sharpen_amount - 1.0), 0)
    else:
        blurred = cv2.GaussianBlur(clahe_img, (0, 0), sigmaX=3)
        sharpened = cv2.addWeighted(clahe_img, sharpen_amount,
                                    blurred, -(sharpen_amount - 1.0), 0)

    return np.clip(sharpened, 0, 255).astype(np.uint8)


# Registry for easy lookup by name
ENHANCERS = {
    "clahe":           enhance_clahe,
    "he_denoise":      enhance_he_denoise,
    "clahe_sharpen":   enhance_clahe_sharpen,
}


def apply_enhancement(img: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """Apply named enhancement method to an image."""
    if method not in ENHANCERS:
        raise ValueError(f"Unknown enhancement: {method}. Choose from {list(ENHANCERS)}")
    return ENHANCERS[method](img, **kwargs)
