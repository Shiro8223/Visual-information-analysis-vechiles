"""Stage 2: enhancement. Class operators, strengths measured from the frame.

impulses   switching 3x3 median (isolated extremum + 3 sigma outlier)
noise      Gaussian blur, width picked by the discrepancy rule
exposure   gamma so mean Y -> mid-grey
contrast   HE blended by alpha = 1 - entropy / 8
detail     unsharp mask, gain = 1 - noise_var / detail_var
Y channel only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

from .common import estimate_noise_sigma, robust_sigma

SMOOTHING_SIGMAS = (0.0, 0.5, 0.8, 1.2, 1.7, 2.4, 3.2)   # discrepancy-rule search grid


@dataclass
class EnhanceParams:
    impulse_fraction: float = 0.0
    noise_sigma: float = 0.0
    smoothing_sigma: float = 0.0
    gamma: float = 1.0
    he_alpha: float = 0.0
    sharpen_gain: float = 0.0
    he_lut: np.ndarray | None = None

    def summary(self) -> dict:
        d = asdict(self)
        d.pop('he_lut')
        return {k: round(float(v), 4) for k, v in d.items()}


# ---------------------------------------------------------------------------------------------------------------
_K3 = np.ones((3, 3), np.uint8)


def _impulses(ch: np.ndarray, med: np.ndarray) -> np.ndarray:
    """Impulse = 3x3 max/min AND 3 sigma median-residual outlier. Edges are rarely strict extrema."""
    res = ch.astype(np.int16) - med.astype(np.int16)
    s = max(robust_sigma(res[::3, ::3]), 1.0)
    extremum = (ch == cv2.dilate(ch, _K3)) | (ch == cv2.erode(ch, _K3))
    return extremum & (np.abs(res) > 3 * s)


def switching_median(img: np.ndarray):
    """Switching median: replace impulse pixels only."""
    med = cv2.medianBlur(img, 3)
    out = img.copy()
    chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    meds = [med] if img.ndim == 2 else [med[..., c] for c in range(img.shape[2])]
    fractions = []
    for c, (ch, md) in enumerate(zip(chans, meds)):
        bad = _impulses(ch, md)
        if img.ndim == 2:
            out[bad] = md[bad]
        else:
            o = out[..., c]
            o[bad] = md[bad]
            out[..., c] = o
        fractions.append(bad.mean())
    return out, float(np.mean(fractions))


def discrepancy_smoothing(img: np.ndarray, sigma_noise: float):
    """Pick the blur width whose removed residual is closest to the noise sigma (0 for clean frames)."""
    f = img.astype(np.float32)
    best = (abs(0.0 - sigma_noise), 0.0, img)
    for s in SMOOTHING_SIGMAS[1:]:
        sm = cv2.GaussianBlur(f, (0, 0), s)
        gap = abs(float(np.std(f - sm)) - sigma_noise)
        if gap < best[0]:
            best = (gap, s, sm)
        else:
            break   # residual grows with width
    out = best[2]
    return (np.clip(out, 0, 255).astype(np.uint8) if out is not img else img), best[1]


def auto_gamma(y: np.ndarray) -> float:
    """Gamma with mean(Y) ** gamma = 0.5."""
    m = float(np.clip(y.mean() / 255.0, 1e-3, 1 - 1e-3))
    return float(np.clip(np.log(0.5) / np.log(m), 1 / 3, 3.0))   # guard for degenerate frames


def entropy_bits(y: np.ndarray) -> float:
    hist = np.bincount(y.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def equalisation_lut(y: np.ndarray) -> np.ndarray:
    """HE transfer function, round(255 * CDF)."""
    hist = np.bincount(y.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist) / hist.sum()
    return np.clip(np.round(255 * cdf), 0, 255).astype(np.uint8)


def fit_enhancement(bgr: np.ndarray) -> tuple[np.ndarray, EnhanceParams]:
    """Measure and denoise. Returns (denoised frame, params)."""
    p = EnhanceParams()
    clean, p.impulse_fraction = switching_median(bgr)
    p.noise_sigma = estimate_noise_sigma(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY))
    clean, p.smoothing_sigma = discrepancy_smoothing(clean, p.noise_sigma)
    y = cv2.cvtColor(clean, cv2.COLOR_BGR2YCrCb)[..., 0]
    p.gamma = auto_gamma(y)
    yg = _gamma_lut(p.gamma)[y]
    p.he_lut = equalisation_lut(yg)
    p.he_alpha = float(np.clip(1.0 - entropy_bits(yg) / 8.0, 0.0, 1.0))
    detail = yg.astype(np.float32) - cv2.GaussianBlur(yg.astype(np.float32), (0, 0), 1.0)
    residual_noise = estimate_noise_sigma(yg)
    var_detail = float(detail.var())
    p.sharpen_gain = float(max(0.0, 1.0 - residual_noise ** 2 / var_detail)) if var_detail > 0 else 0.0
    return clean, p


def _gamma_lut(gamma: float) -> np.ndarray:
    return np.clip(255.0 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)


def apply_photometric(bgr: np.ndarray, p: EnhanceParams) -> np.ndarray:
    """Gamma, blended HE, unsharp mask on Y."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = _gamma_lut(p.gamma)[ycc[..., 0]]
    y = (p.he_alpha * p.he_lut[y].astype(np.float32) + (1 - p.he_alpha) * y.astype(np.float32))
    y = y + p.sharpen_gain * (y - cv2.GaussianBlur(y, (0, 0), 1.0))
    ycc[..., 0] = np.clip(y, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def enhance(bgr: np.ndarray, params: EnhanceParams | None = None) -> tuple[np.ndarray, EnhanceParams]:
    """Full enhancement. Pass params from the key frame to enhance its background the same way."""
    if params is None:
        clean, params = fit_enhancement(bgr)
    else:
        # background: reuse the frame's strengths (re-measuring caused false change)
        clean, _ = switching_median(bgr)
        if params.smoothing_sigma > 0:
            clean = np.clip(cv2.GaussianBlur(clean.astype(np.float32), (0, 0), params.smoothing_sigma), 0, 255
                            ).astype(np.uint8)
    return apply_photometric(clean, params), params


# --- Baselines ---
def baseline_laplacian(bgr: np.ndarray) -> np.ndarray:
    """Sample A: normalised |Laplacian| (an edge map)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_64F, ksize=3))
    lap = (lap - lap.min()) / (lap.max() - lap.min() + 1e-9) * 255
    return cv2.cvtColor(lap.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def baseline_laplacian_sharpen(bgr: np.ndarray) -> np.ndarray:
    """L5 Laplacian sharpening, fixed mask."""
    f = bgr.astype(np.float32)
    return np.clip(f - cv2.Laplacian(f, cv2.CV_32F, ksize=1), 0, 255).astype(np.uint8)


def baseline_global_he(bgr: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Global HE on Y. Use reference=frame to give the background the frame's mapping."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ref = ycc if reference is None else cv2.cvtColor(reference, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = equalisation_lut(ref[..., 0])[ycc[..., 0]]
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def baseline_fixed_chain(bgr: np.ndarray) -> np.ndarray:
    """Fixed chain: median 5, gamma 0.8, unsharp k = 1.5."""
    f = cv2.medianBlur(bgr, 5)
    f = _gamma_lut(0.8)[f]
    ff = f.astype(np.float32)
    return np.clip(ff + 1.5 * (ff - cv2.GaussianBlur(ff, (0, 0), 1.0)), 0, 255).astype(np.uint8)
