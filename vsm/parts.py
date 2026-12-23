"""Stage 4: parts. All tests relative to the vehicle itself.

colour     dark = below the vehicle's own iterative Y threshold; lights = 3 sigma Cr / Y outliers
shape      min-then-max opening; wheel rounder than the silhouette and narrower than half of it
structure  wheels below the centroid, glass above, lights in the end quarters
edges      glass must be smooth (Canny density <= iterative threshold)
Rest = body + detail parts. Specks below the log-area threshold are dropped. L8 descriptors per part.
Split-and-merge was tried first: hundreds of regions on lettered vans.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import bbox_of, fill_holes, iterative_threshold, odd, robust_sigma

PART_COLOURS = {'body': (60, 180, 75), 'wheel': (230, 25, 75), 'glass': (0, 130, 200), 'light': (255, 225, 25),
                'detail': (145, 30, 180)}


@dataclass
class Part:
    name: str
    kind: str
    mask: np.ndarray            # crop-sized
    descriptors: dict = field(default_factory=dict)
    description: str = ''


@dataclass
class PartSplit:
    parts: list
    crop_bgr: np.ndarray
    crop_mask: np.ndarray
    offset: tuple               # crop (x, y) in frame
    edges: np.ndarray
    candidates: dict = field(default_factory=dict)   # for figures


# --- L8 descriptors ---
_FREEMAN = {(1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3, (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7}


def chain_code(contour: np.ndarray) -> list:
    pts = contour.reshape(-1, 2)
    code = []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        d = (int(np.sign(b[0] - a[0])), int(np.sign(b[1] - a[1])))
        if d in _FREEMAN:
            code.append(_FREEMAN[d])
    return code


def describe(mask: np.ndarray) -> dict:
    m = (mask > 0).astype(np.uint8)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {}
    outer = max(contours, key=cv2.contourArea)
    area = float(m.sum())
    perim = float(cv2.arcLength(outer, True)) or 1.0
    n_outer = sum(1 for h in hier[0] if h[3] < 0)
    n_holes = len(contours) - n_outer
    mo = cv2.moments(m, binaryImage=True)
    cx, cy = (mo['m10'] / mo['m00'], mo['m01'] / mo['m00']) if mo['m00'] else (0.0, 0.0)
    mu20, mu02, mu11 = mo['mu20'], mo['mu02'], mo['mu11']
    common = np.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)
    lam1, lam2 = (mu20 + mu02 + common) / 2, (mu20 + mu02 - common) / 2
    ecc = float(np.sqrt(max(0.0, 1 - lam2 / lam1))) if lam1 > 0 else 0.0
    poly = cv2.approxPolyDP(outer, 0.02 * perim, True)
    x, y, w, h = cv2.boundingRect(outer)
    hu = cv2.HuMoments(mo).ravel()
    return dict(area=area, perimeter=perim, compactness=perim ** 2 / area if area else 0.0,
                circularity=min(1.0, 4 * np.pi * area / perim ** 2), eccentricity=ecc, euler=n_outer - n_holes,
                components=n_outer, centroid=(cx, cy), bbox=(x, y, w, h), aspect=w / h if h else 0.0,
                chain_length=len(chain_code(outer)), polygon_vertices=int(len(poly)), hu1=float(hu[0]),
                hu2=float(hu[1]))


def verbal(kind: str, d: dict) -> str:
    shape = ('near-circular' if d['circularity'] > 0.75 else 'rounded' if d['circularity'] > 0.5
             else 'elongated' if d['eccentricity'] > 0.9 else 'irregular')
    holes = d['components'] - d['euler']
    extra = f', {holes} hole(s)' if holes > 0 else ''
    return (f"{kind}: {shape} (circularity {d['circularity']:.2f}, eccentricity {d['eccentricity']:.2f}), "
            f"{d['polygon_vertices']}-vertex polygon, aspect {d['aspect']:.2f}{extra}")


# ---------------------------------------------------------------------------------------------------------------
def _components(mask: np.ndarray, connectivity: int = 8) -> list:
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    return [lab == i for i in range(1, n)]


def _opening(mask: np.ndarray, k: int) -> np.ndarray:
    """Min then max filter = opening."""
    ker = np.ones((k, k), np.uint8)
    return cv2.dilate(cv2.erode(mask.astype(np.uint8), ker), ker) > 0


def _speck_threshold(areas) -> float:
    a = np.asarray(areas, np.float64)
    return float(np.exp(iterative_threshold(np.log(a)))) if a.size > 2 else 0.0


def split_parts(frame: np.ndarray, mask: np.ndarray) -> PartSplit:
    box = bbox_of(mask)
    if box is None:
        raise ValueError('empty vehicle mask')
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w].copy()
    inside = mask[y:y + h, x:x + w] > 0
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    lum, cr = ycc[..., 0], ycc[..., 1].astype(np.float32)
    size = np.sqrt(inside.sum())
    vd = describe(inside)
    vcx, vcy = vd['centroid']

    # edges: Canny, thresholds from the gradient
    grad = cv2.magnitude(cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3))
    hi = iterative_threshold(grad[inside])
    edges = (cv2.Canny(lum, hi / 2, hi, L2gradient=True) > 0) & inside

    # colour: dark relative to this vehicle
    t_dark = iterative_threshold(lum[inside])
    dark = inside & (lum <= t_dark)
    if dark.sum() > 0.5 * inside.sum():            # dark vehicle: re-threshold the dark class
        t_dark = iterative_threshold(lum[dark])
        dark = inside & (lum <= t_dark)
    dark = cv2.medianBlur(dark.astype(np.uint8) * 255, odd(size / 60)) > 0
    dark = _opening(dark, odd(size / 25)) & inside

    comps = [c for c in _components(dark)]
    t_speck = _speck_threshold([c.sum() for c in comps])
    comps = [c for c in comps if c.sum() >= t_speck]

    # wheels: below centroid, rims filled
    wheels = []
    lower = [c for c in comps if describe(c)['centroid'][1] > vcy]
    for c in lower:
        filled = fill_holes(c.astype(np.uint8)) > 0
        dc = describe(filled)
        # rounder than the vehicle, narrower than half of it
        if dc['circularity'] > vd['circularity'] and dc['bbox'][2] < vd['bbox'][2] / 2:
            wheels.append(filled & inside)
    if len(wheels) > 2:                            # keep the clearly round ones
        circ = np.array([describe(c)['circularity'] for c in wheels])
        t_c = iterative_threshold(circ)
        wheels = [c for c, ci in zip(wheels, circ) if ci >= t_c]

    # glass: above centroid, smooth
    upper = [c for c in comps if describe(c)['centroid'][1] <= vcy]
    dens = np.array([edges[c].mean() for c in upper]) if upper else np.array([])
    t_e = iterative_threshold(dens) if len(upper) > 2 else (dens.max() if dens.size else 0)
    glass = [fill_holes(c.astype(np.uint8)) > 0 for c, e in zip(upper, dens) if e <= t_e]
    glass = [g & inside for g in glass]

    taken = np.zeros_like(inside)
    for m in wheels + glass:
        taken |= m

    # lights: Cr / Y outliers at the ends
    zr = (cr - np.median(cr[inside])) / max(robust_sigma(cr[inside]), 1.0)
    zy = (lum.astype(np.float32) - np.median(lum[inside])) / max(robust_sigma(lum[inside]), 1.0)
    cand = inside & ~taken & ((zr > 3) | (zy > 3))
    cand = cv2.medianBlur(cand.astype(np.uint8) * 255, odd(size / 60)) > 0
    lc = _components(cand)
    t_l = _speck_threshold([c.sum() for c in lc])
    lights = []
    for c in lc:
        dc = describe(c)
        bx, by, bw, bh = dc['bbox']
        # end quarter, under half the height
        in_end = bx + bw <= w / 4 or bx >= 3 * w / 4
        if c.sum() >= max(t_l, 1) and in_end and bh <= h / 2:
            lights.append(c)
    for m in lights:
        taken |= m

    # body = largest remaining piece, others = detail
    rest = inside & ~taken
    pieces = sorted(_components(rest), key=lambda c: -c.sum())
    details = []
    if len(pieces) > 1:
        areas = [p.sum() for p in pieces]
        t_big = iterative_threshold(areas) if len(pieces) > 2 else areas[0]
        details = [p for p in pieces[1:] if p.sum() > t_big]
    body = rest.copy()
    for d in details:
        body &= ~d

    parts = []

    def add(kind, m, k):
        d = describe(m)
        if d:
            name = kind if kind == 'body' else f'{kind}_{k}'
            parts.append(Part(name, kind, m.astype(np.uint8), d, verbal(kind, d)))
    add('body', body, 0)
    for kind, group in (('glass', glass), ('wheel', wheels), ('light', lights), ('detail', details)):
        for k, m in enumerate(sorted(group, key=lambda m: describe(m)['centroid'][0]), 1):
            add(kind, m, k)
    return PartSplit(parts, crop, inside.astype(np.uint8), (x, y), edges.astype(np.uint8),
                     dict(dark=dark, light_candidates=cand))


def part_label_image(split: PartSplit) -> np.ndarray:
    vis = np.zeros_like(split.crop_bgr)
    for p in split.parts:
        r, g, b = PART_COLOURS[p.kind]
        vis[p.mask > 0] = (b, g, r)
    return vis


# --- Baseline: Sample A part rules ---
def baseline_sample_a_parts(frame: np.ndarray, car_mask: np.ndarray) -> dict:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    common = cv2.bitwise_and((car_mask > 0).astype(np.uint8) * 255, cv2.Canny(g, 50, 150))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil = cv2.dilate(cv2.morphologyEx(common, cv2.MORPH_CLOSE, k), k, iterations=2)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = {'body': [], 'wheels': [], 'lights': [], 'windows': []}
    img_area = g.size
    for c in contours:
        a = cv2.contourArea(c)
        if a < 100:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ar = w / h if h else 0
        ext = a / (w * h) if w * h else 0
        m = np.zeros(g.shape, np.uint8)
        cv2.drawContours(m, [c], -1, 1, -1)
        if a > img_area * 0.1:
            parts['body'].append(m)
        elif 0.8 < ar < 1.2 and a > 200:
            parts['wheels'].append(m)
        elif a < img_area * 0.05 and ext > 0.5:
            parts['lights'].append(m)
        elif ar > 1.5 and a > 300:
            parts['windows'].append(m)
    return parts
