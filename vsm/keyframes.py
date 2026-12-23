"""Stage 1: key frames.

1. Camera path from block phase correlation (median of block shifts).
2. Background = temporal median of frames shifted onto frame t. Window = 4L, L = measured dwell time,
   so a vehicle fills <= 25 % of it (half the median's breakdown point).
3. Evidence = YCrCb distance to the background in one noise unit.
4. One threshold per video: max(iterative, 2 x significance floor).
5. Per frame: most evident component -> area, completeness, sharpness.
6. Group frames into passages (centroid continuity), keep the best-scoring frame of each.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import (iterative_threshold, largest_component, robust_sigma, resize_width, scale_kernel, to_ycc,
                     touches_border)

MEDIAN_SAMPLES = 15   # frames sampled per background window (speed only)


@dataclass
class VideoInfo:
    path: str
    frames: int
    fps: float
    width: int
    height: int


def video_info(path) -> VideoInfo:
    if isinstance(path, (list, tuple)):          # in-memory frames (synthetic videos)
        h, w = path[0].shape[:2]
        return VideoInfo('<memory>', len(path), 25.0, w, h)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f'cannot open video: {path}')
    info = VideoInfo(str(path), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0,
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def iter_frames(path: str, width: int | None = None, step: int = 1):
    """Stream frames. path may also be a list of frames."""
    if isinstance(path, (list, tuple)):
        for idx, frame in enumerate(path):
            if idx % step == 0:
                yield idx, (resize_width(frame, width) if width else frame)
        return
    cap = cv2.VideoCapture(str(path))
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield idx, (resize_width(frame, width) if width else frame)
        idx += 1
    cap.release()


def read_frames(path: str, indices, width: int | None = None) -> dict:
    wanted = set(int(i) for i in indices)
    last = max(wanted) if wanted else -1
    out = {}
    for i, f in iter_frames(path, width):
        if i in wanted:
            out[i] = f
        if i >= last:
            break
    return out


# --- Camera path, dwell time, background ---
@dataclass
class VideoAnalysis:
    path: str
    frames: np.ndarray          # N x h x w x 3, analysis size
    positions: np.ndarray       # N x 2 camera path (analysis px)
    fps: float
    half_window: int = 0
    motion_energy: np.ndarray | None = None


def _global_shift(prev: np.ndarray, cur: np.ndarray, grid: int = 3) -> np.ndarray:
    """Camera shift = median of block phase-correlation shifts. A vehicle covering < half the blocks can't move it.
    Don't select blocks by response: a high-contrast vehicle wins that."""
    h, w = prev.shape
    bh, bw = h // grid, w // grid
    win = cv2.createHanningWindow((bw, bh), cv2.CV_32F)
    shifts, resp = [], []
    for i in range(grid):
        for j in range(grid):
            a = prev[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            b = cur[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            if a.std() < 1e-3 or b.std() < 1e-3:      # flat block: no motion info
                continue
            (dx, dy), r = cv2.phaseCorrelate(a, b, win)
            if np.isfinite(dx) and np.isfinite(dy):
                shifts.append((dx, dy)); resp.append(r)
    if not shifts:
        return np.zeros(2)
    return np.median(np.array(shifts), axis=0)


def analyse_video(path: str, analysis_width: int = 320) -> VideoAnalysis:
    frames, pos = [], []
    prev, p = None, np.zeros(2)
    for _, f in iter_frames(path, analysis_width):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            p = p + _global_shift(prev, g)
        frames.append(f)
        pos.append(p.copy())
        prev = g
    an = VideoAnalysis(path, np.stack(frames), np.array(pos), video_info(path).fps)
    an.motion_energy = _motion_energy(an)
    an.half_window = 4 * max(1, _dwell_halfwidth(an))   # 4L window
    return an


def _dwell_halfwidth(an: VideoAnalysis, points: int = 600, seed: int = 0) -> int:
    """Dwell time from the autocorrelation of stabilised points, variance-weighted.
    Uses the BGR vector: a red car on grey road changes colour, not grey level."""
    n, h, w = an.frames.shape[:3]
    rng = np.random.default_rng(seed)
    gx = rng.uniform(0.1 * w, 0.9 * w, points) - an.positions[0, 0]
    gy = rng.uniform(0.1 * h, 0.9 * h, points) - an.positions[0, 1]
    acs, weights = [], []
    half = n // 2
    for x0, y0 in zip(gx, gy):
        xs = np.round(x0 + an.positions[:, 0]).astype(int); ys = np.round(y0 + an.positions[:, 1]).astype(int)
        inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        idx = np.flatnonzero(inside)                      # longest visible run
        if idx.size < 8:
            continue
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        run = max(runs, key=len)
        if len(run) < 8:
            continue
        sig = an.frames[run, ys[run], xs[run], :].astype(np.float64)
        sig -= sig.mean(axis=0)
        var = float((sig ** 2).sum())
        if var <= 0:
            continue
        ac = sum(np.correlate(sig[:, c], sig[:, c], mode='full')[len(sig) - 1:] for c in range(3))
        ac = ac / ac[0]
        m = min(len(ac), half)
        acs.append(np.pad(ac[:m], (0, half - m))); weights.append(var)
    if not acs:
        return 1
    mean_ac = np.average(np.stack(acs), axis=0, weights=np.array(weights))
    below = np.flatnonzero(mean_ac < 0.5)
    return int(below[0]) if below.size else n // 4


def _shift(img: np.ndarray, dx: float, dy: float, border=cv2.BORDER_REFLECT) -> np.ndarray:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=border)


def _motion_energy(an: VideoAnalysis) -> np.ndarray:
    """Mean abs frame difference after removing camera motion."""
    e = [0.0]
    for t in range(1, len(an.frames)):
        d = an.positions[t] - an.positions[t - 1]
        prev = _shift(an.frames[t - 1], d[0], d[1])
        e.append(float(np.mean(cv2.absdiff(an.frames[t], prev))))
    e = np.array(e)
    e[0] = e[1] if len(e) > 1 else 0.0
    return e


def _autocorr_halfwidth(signal: np.ndarray) -> int:
    s = np.asarray(signal, np.float64) - np.mean(signal)
    if not np.any(s):
        return 1
    ac = np.correlate(s, s, mode='full')[len(s) - 1:]
    ac = ac / ac[0]
    below = np.nonzero(ac < 0.5)[0]
    return int(below[0]) if below.size else len(s) // 2


def window_indices(n: int, t: int, half: int) -> list:
    lo, hi = max(0, t - half), min(n - 1, t + half)
    if hi - lo + 1 < 2 * half + 1:          # slide the window at the ends
        lo, hi = max(0, min(lo, hi - 2 * half)), min(n - 1, max(hi, lo + 2 * half))
    return sorted(set(np.linspace(lo, hi, min(MEDIAN_SAMPLES, hi - lo + 1)).round().astype(int).tolist()))


def registered_median(frames_by_index: dict, positions: np.ndarray, t: int, scale: float = 1.0) -> np.ndarray:
    """Median of frames shifted onto frame t. scale converts analysis px to output px."""
    stack = [_shift(f, *((positions[t] - positions[s]) * scale), cv2.BORDER_REPLICATE)
             for s, f in frames_by_index.items()]
    return np.median(np.stack(stack), axis=0).astype(np.uint8)


def background_for(an: VideoAnalysis, t: int) -> np.ndarray:
    """Background of frame t: nearest cached anchor median, shifted along the camera path."""
    spacing = max(1, an.half_window // 4)
    a = int(min(len(an.frames) - 1, round(t / spacing) * spacing))
    cache = an.__dict__.setdefault('_anchors', {})
    if a not in cache:
        idx = window_indices(len(an.frames), a, an.half_window)
        cache[a] = registered_median({s: an.frames[s] for s in idx}, an.positions, a)
    dx, dy = an.positions[t] - an.positions[a]
    return cache[a] if (dx == 0 and dy == 0) else _shift(cache[a], dx, dy, cv2.BORDER_REPLICATE)


def background_full(an: VideoAnalysis, t: int, width: int = 960) -> np.ndarray:
    """Same median at output resolution."""
    idx = window_indices(len(an.frames), t, an.half_window)
    frames = read_frames(an.path, idx, width)
    return registered_median(frames, an.positions, t, scale=width / an.frames.shape[2])


# ---------------------------------------------------------------------------------------------------------------
def channel_scales(diffs) -> np.ndarray:
    """One noise unit for Y/Cr/Cb: MAD of the Y difference (see segment.frame_scales)."""
    d = np.concatenate([x[..., 0].ravel()[::7] for x in diffs])
    return np.full(3, max(robust_sigma(d), 0.5), np.float32)


def colour_distance(frame_bgr: np.ndarray, bg_bgr: np.ndarray, scales: np.ndarray) -> np.ndarray:
    d = (to_ycc(frame_bgr) - to_ycc(bg_bgr)) / scales[None, None, :]
    return np.sqrt((d ** 2).sum(axis=2))


@dataclass
class KeyframeResult:
    indices: list
    frames: list
    backgrounds: list
    boxes: list
    analysis: VideoAnalysis | None = None
    signals: dict = field(default_factory=dict)
    scales: np.ndarray | None = None
    threshold: float = 0.0


def _most_evident(mask: np.ndarray, evidence: np.ndarray):
    """Component with the largest evidence sum."""
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m), None
    mass = np.bincount(labels.ravel(), weights=evidence.ravel().astype(np.float64), minlength=n)
    k = 1 + int(np.argmax(mass[1:]))
    return (labels == k).astype(np.uint8), stats[k]


def _passages(complete: np.ndarray, boxes: list, dwell: int, keep_short: bool = False) -> list:
    """Group frames into passages. A jump wider than the object = new passage. Bridge gaps <= dwell,
    drop runs shorter than dwell / 2 (flicker)."""
    events, cur = [], []
    for t, ok in enumerate(complete):
        if not ok or boxes[t] is None:
            continue
        x, y, w, h = boxes[t]
        c = np.array([x + w / 2, y + h / 2])
        if cur:
            pt = cur[-1]
            px, py, pw, ph = boxes[pt]
            gap = t - pt
            jump = float(np.hypot(*(c - np.array([px + pw / 2, py + ph / 2]))))
            if gap <= dwell and jump <= max(w, pw) * gap:
                cur.append(t)
                continue
            events.append(cur)
        cur = [t]
    if cur:
        events.append(cur)
    return events if keep_short else [e for e in events if len(e) >= max(2, dwell // 2)]


def extract_keyframes(path: str, width: int = 960, analysis_width: int = 320,
                      analysis: VideoAnalysis | None = None) -> KeyframeResult:
    an = analysis or analyse_video(path, analysis_width)
    n = len(an.frames)
    sample = range(0, n, max(1, n // 40))
    scales = channel_scales([to_ycc(an.frames[t]) - to_ycc(background_for(an, t)) for t in sample])
    # evidence per frame, float16 to save memory
    dist = [colour_distance(an.frames[t], background_for(an, t), scales).astype(np.float16) for t in range(n)]
    pooled = np.concatenate([d.ravel()[::9] for d in dist]).astype(np.float32)
    # same rule as stage 3: max(iterative, 2 x floor)
    floor = float(np.median(pooled)) + 3 * robust_sigma(pooled)
    thr = max(iterative_threshold(pooled), 2 * floor)
    del pooled
    k = scale_kernel(dist[0].shape, 180)
    area, complete, sharp, boxes = np.zeros(n), np.zeros(n, bool), np.zeros(n), [None] * n
    for t in range(n):
        dt = dist[t].astype(np.float32)
        fg = cv2.medianBlur(((dt > thr) * 255).astype(np.uint8), k)
        comp, stats = _most_evident(fg, dt)
        if stats is None:
            continue
        x, y, w, h = (int(v) for v in stats[:4])
        area[t] = stats[cv2.CC_STAT_AREA] / comp.size
        complete[t] = not touches_border(comp)
        roi = cv2.cvtColor(an.frames[t][y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        sharp[t] = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0
        boxes[t] = (x, y, w, h)
    del dist
    rel_sharp = sharp / sharp.max() if sharp.max() > 0 else sharp
    score = area * rel_sharp * complete
    dwell = max(1, an.half_window // 2)                                     # dwell L
    runs = _passages(complete, boxes, dwell=dwell, keep_short=True)
    events = [e for e in runs if len(e) >= max(2, dwell // 2)]
    peaks = sorted(max(e, key=lambda t: score[t]) for e in events)

    s = width / analysis_width
    full = read_frames(path, peaks, width)
    return KeyframeResult(indices=peaks, frames=[full[p] for p in peaks],
                          backgrounds=[background_full(an, p, width) for p in peaks],
                          boxes=[tuple(int(round(v * s)) for v in boxes[p]) for p in peaks], analysis=an,
                          signals=dict(area=area, sharpness=sharp, complete=complete, score=score,
                                       motion=an.motion_energy, camera=an.positions,
                                       run_lengths=[len(e) for e in runs], min_passage=max(2, dwell // 2)),
                          scales=scales, threshold=thr)


# --- Baseline (Samples A/B): top-N frame differences ---
def baseline_frame_difference(path: str, n: int = 5, width: int = 960, analysis_width: int = 320):
    prev, diffs = None, []
    for _, f in iter_frames(path, analysis_width):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        diffs.append(0.0 if prev is None else float(np.mean(cv2.absdiff(g, prev))))
        prev = g
    order = sorted(np.argsort(diffs)[-n:].tolist())
    full = read_frames(path, order, width)
    return order, [full[k] for k in order], np.array(diffs)
