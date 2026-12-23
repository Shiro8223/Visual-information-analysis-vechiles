"""Shared helpers for all stages. Docstrings name the lecture each one comes from."""
from __future__ import annotations

import cv2
import numpy as np

MAD_TO_SIGMA = 1.4826  # MAD -> Gaussian sigma


# --- L6: iterative global threshold ---
def iterative_threshold(values, tol: float | None = None, max_iter: int = 200, bins: int = 1024) -> float:
    """L6 basic global threshold: T = mean, then T = (m1 + m2) / 2 until it converges.

    tol defaults to range / 1000. Large inputs go through a histogram (same result up to bin width).
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return lo
    tol = (hi - lo) * 1e-3 if tol is None else tol
    if v.size > 50_000:
        hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
        centres = 0.5 * (edges[:-1] + edges[1:])
        weights = hist.astype(np.float64)
    else:
        centres, weights = v, np.ones_like(v)
    t = float(np.average(centres, weights=weights))
    for _ in range(max_iter):
        above = centres > t
        w1, w2 = weights[above].sum(), weights[~above].sum()
        if w1 == 0 or w2 == 0:
            break
        m1 = float((centres[above] * weights[above]).sum() / w1)
        m2 = float((centres[~above] * weights[~above]).sum() / w2)
        t_new = 0.5 * (m1 + m2)
        if abs(t_new - t) < tol:
            t = t_new
            break
        t = t_new
    return t


# --- L4 median on residuals: robust scale, noise ---
def robust_sigma(x) -> float:
    """Sigma from the median absolute deviation (robust to edges and outliers)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    return MAD_TO_SIGMA * float(np.median(np.abs(x - np.median(x))))


# Laplacian-type mask (L5, Immerkaer): planar structure cancels, noise remains. Norm = 6.
_NOISE_MASK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Noise sigma of a grey image: mask response, then MAD."""
    g = gray.astype(np.float32)
    response = cv2.filter2D(g, cv2.CV_32F, _NOISE_MASK, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return robust_sigma(response) / 6.0


# --- L2 connectivity, L6 region growing ---
def largest_component(mask: np.ndarray, connectivity: int = 8):
    """Largest 8-connected component. Returns (mask, stats row or None)."""
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=connectivity)
    if n <= 1:
        return np.zeros_like(m), None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == k).astype(np.uint8), stats[k]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes: grow the background from the border, fill whatever it can't reach."""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = m
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 1)   # border-connected background -> 1
    holes = (flood[1:-1, 1:-1] == 0)
    return (m | holes).astype(np.uint8)


def odd(n: float, minimum: int = 3) -> int:
    """Nearest odd integer >= minimum (kernel sizes)."""
    k = max(minimum, int(round(n)))
    return k if k % 2 == 1 else k + 1


def scale_kernel(shape, divisor: float = 180.0, minimum: int = 3) -> int:
    """Kernel size proportional to image size (resolution independent)."""
    return odd(min(shape[:2]) / divisor, minimum)


def bbox_of(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


# --- L9 colour ---
def to_ycc(bgr: np.ndarray) -> np.ndarray:
    """BGR -> YCrCb, float32."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)


def resize_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    interp = cv2.INTER_AREA if width < w else cv2.INTER_CUBIC
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=interp)


# --- Metrics ---
def mask_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred > 0, gt > 0
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(iou=iou, precision=prec, recall=rec, f1=f1)


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    diff = (a - b) ** 2
    if mask is not None:
        m = mask > 0
        diff = diff[m] if diff.ndim == 2 else diff[m].ravel()
    mse = float(np.mean(diff)) if diff.size else 0.0
    return float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def overlay(bgr: np.ndarray, mask: np.ndarray, colour=(0, 255, 0), alpha: float = 0.45) -> np.ndarray:
    out = bgr.copy()
    m = mask > 0
    out[m] = (out[m] * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, colour, max(1, min(bgr.shape[:2]) // 300))
    return out
