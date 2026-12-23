"""Stage 3: vehicle segmentation by hysteresis region growing on colour-change evidence.

1. D = YCrCb distance to the enhanced background, one noise unit.
2. Strong T = max(iterative threshold, 2 x significance floor), weak = T / 2.
3. Core = strong component with the most evidence.
4. Grow into connected weak components, fill holes.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .common import fill_holes, iterative_threshold, largest_component, robust_sigma, scale_kernel, to_ycc
from .keyframes import colour_distance


@dataclass
class Segmentation:
    mask: np.ndarray
    evidence: np.ndarray
    strong_threshold: float
    core: np.ndarray


def frame_scales(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """One noise unit for Y, Cr, Cb: MAD of the Y difference. Per-channel chroma scales collapse to ~0."""
    d = (to_ycc(frame)[..., 0] - to_ycc(background)[..., 0]).ravel()[::3]
    return np.full(3, max(robust_sigma(d), 0.5), np.float32)


def tolerant_distance(frame: np.ndarray, background: np.ndarray, scales: np.ndarray, radius: int) -> np.ndarray:
    """Distance to the best background match within +-radius. Absorbs small registration error."""
    f, b = to_ycc(frame), to_ycc(background)
    best = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sb = np.roll(np.roll(b, dy, axis=0), dx, axis=1)
            d = np.sqrt((((f - sb) / scales[None, None, :]) ** 2).sum(axis=2))
            best = d if best is None else np.minimum(best, d)
    return best


def registration_radius(width: int, analysis_width: int = 320) -> int:
    """~0.5 px camera precision, scaled to output width, rounded up."""
    return int(np.ceil(0.5 * width / analysis_width))


def most_evident_component(mask: np.ndarray, evidence: np.ndarray):
    """Component with the largest evidence sum (keeps tiny vehicles over bigger weak clutter)."""
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m), None
    mass = np.bincount(labels.ravel(), weights=evidence.ravel().astype(np.float64), minlength=n)
    k = 1 + int(np.argmax(mass[1:]))
    return (labels == k).astype(np.uint8), stats[k]


def segment_vehicle(frame: np.ndarray, background: np.ndarray, scales: np.ndarray | None = None,
                    radius: int | None = None, significance_floor: bool = True, hysteresis: bool = True) -> Segmentation:
    """significance_floor / hysteresis = False are ablation switches only (Table 3a)."""
    scales = frame_scales(frame, background) if scales is None else scales
    radius = registration_radius(frame.shape[1]) if radius is None else radius
    d = tolerant_distance(frame, background, scales, radius)
    # floor F = median + 3 sigma. t = max(iterative, 2F) so weak (t/2) stays significant.
    # Needed for tiny vehicles. Can truncate big close-ups (report Fig. 5b).
    floor = float(np.median(d)) + 3 * robust_sigma(d[::2, ::2])
    t = max(iterative_threshold(d), 2 * floor) if significance_floor else iterative_threshold(d)
    k = scale_kernel(d.shape, 180)
    strong = cv2.medianBlur(((d > t) * 255).astype(np.uint8), k)
    core, stats = most_evident_component(strong, d)
    if stats is None:
        z = np.zeros(d.shape, np.uint8)
        return Segmentation(z, d, t, z)
    if not hysteresis:
        return Segmentation(fill_holes(core), d, t, core)
    weak = cv2.medianBlur(((d > t / 2) * 255).astype(np.uint8), k) > 0
    # hysteresis: keep weak components touching the core
    n, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.unique(labels[(core > 0) & weak])
    grown = (np.isin(labels, keep[keep > 0]) | (core > 0)).astype(np.uint8)
    mask = fill_holes(grown)
    return Segmentation(mask, d, t, core)


# --- Baselines ---
def _two_means_1d(x: np.ndarray, init=(0.0, 1.0), iters: int = 50):
    """1-D 2-means, centres start at 0 and 1 (as in Samples A/B)."""
    c = np.array(init, np.float64)
    lab = np.zeros(x.shape, bool)
    for _ in range(iters):
        lab = np.abs(x - c[1]) < np.abs(x - c[0])
        new = np.array([x[~lab].mean() if (~lab).any() else c[0], x[lab].mean() if lab.any() else c[1]])
        if np.allclose(new, c):
            break
        c = new
    return lab, c


def baseline_sample_ab(frame: np.ndarray) -> np.ndarray:
    """Samples A/B: normalised |Laplacian|, 2-means, brighter cluster = car."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_64F))
    norm = (lap - lap.min()) / (lap.max() - lap.min() + 1e-12)
    lab, _ = _two_means_1d(norm.ravel())
    return lab.reshape(g.shape).astype(np.uint8)


def baseline_global_threshold(frame: np.ndarray) -> np.ndarray:
    """Class method, no background: grey iterative T, minority class, largest component."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    t = iterative_threshold(g)
    above = g > t
    fg = above if above.mean() < 0.5 else ~above
    comp, _ = largest_component(fg.astype(np.uint8))
    return fill_holes(comp)


def baseline_class_subtraction(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Class method: |grey diff| > iterative T, largest component, holes filled."""
    d = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(background, cv2.COLOR_BGR2GRAY))
    comp, _ = largest_component((d > iterative_threshold(d)).astype(np.uint8))
    return fill_holes(comp)


def baseline_fixed_subtraction(frame: np.ndarray, background: np.ndarray, thr: int = 30) -> np.ndarray:
    """Fixed |grey diff| > 30, largest component."""
    d = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(background, cv2.COLOR_BGR2GRAY))
    comp, _ = largest_component((d > thr).astype(np.uint8))
    return comp
