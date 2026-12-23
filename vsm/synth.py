"""VIA-Synth: real backgrounds + pasted real vehicle sprites, so the ground-truth mask is exact.

Conditions: clean, Gaussian noise, salt-and-pepper, blur, low contrast, low light, tiny.
No new shadows or lighting, so absolute scores are optimistic. Use it to compare methods.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

CONDITIONS = ('clean', 'gaussian_noise', 'salt_pepper', 'blur', 'low_contrast', 'low_light', 'tiny')


@dataclass
class Sprite:
    image: np.ndarray   # h x w x 3
    mask: np.ndarray    # h x w uint8


@dataclass
class SynthVideo:
    frames: list
    masks: list
    complete: list                       # vehicle fully inside the frame
    vehicle_id: list                     # which sprite is visible (-1 = none)
    clean_frames: list = field(default_factory=list)


def sprite_from(frame: np.ndarray, mask: np.ndarray) -> Sprite:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return Sprite(frame[y0:y1, x0:x1].copy(), (mask[y0:y1, x0:x1] > 0).astype(np.uint8))


def degrade(img: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    f = img.astype(np.float32)
    if condition == 'gaussian_noise':
        f = f + rng.normal(0, 20, f.shape)
    elif condition == 'salt_pepper':
        r = rng.random(f.shape[:2])
        f[r < 0.02] = 0
        f[r > 0.98] = 255
    elif condition == 'blur':
        f = cv2.GaussianBlur(f, (0, 0), 2.5)
    elif condition == 'low_contrast':
        f = 0.35 * f + 0.65 * f.mean()
    elif condition == 'low_light':
        f = 255 * (f / 255) ** 2.5 + rng.normal(0, 3, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def make_video(background: np.ndarray, sprites: list, condition: str = 'clean', seed: int = 0,
               frames_per_pass: int = 48, gap: int = 16, base_scale: float = 1.0) -> SynthVideo:
    """Sprites cross left to right in the lower half, one at a time, with empty gaps between."""
    rng = np.random.default_rng(seed)
    H, W = background.shape[:2]
    scale = base_scale * (0.35 if condition == 'tiny' else 1.0)
    vid = SynthVideo([], [], [], [], [])
    for _ in range(gap):
        _append(vid, background, np.zeros((H, W), np.uint8), False, -1, condition, rng)
    for k, sp in enumerate(sprites):
        img = cv2.resize(sp.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        msk = cv2.resize(sp.mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = msk.shape
        y = int(H * 0.62 - h / 2 + rng.uniform(-0.05, 0.05) * H)
        y = int(np.clip(y, 0, H - h))
        xs = np.linspace(-w * 0.6, W - w * 0.4, frames_per_pass).astype(int)
        for x in xs:
            frame = background.copy()
            m_full = np.zeros((H, W), np.uint8)
            sx0, sx1 = max(0, -x), min(w, W - x)
            if sx1 > sx0:
                region = (slice(y, y + h), slice(x + sx0, x + sx1))
                m = msk[:, sx0:sx1]
                soft = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.7)[..., None]  # 1 px soft edge
                frame[region] = (soft * img[:, sx0:sx1] + (1 - soft) * frame[region]).astype(np.uint8)
                m_full[region] = m
            complete = x >= 0 and x + w <= W
            _append(vid, frame, m_full, complete, k, condition, rng)
        for _ in range(gap):
            _append(vid, background, np.zeros((H, W), np.uint8), False, -1, condition, rng)
    return vid


def _append(vid, frame, mask, complete, vid_id, condition, rng):
    sensor = np.clip(frame.astype(np.float32) + rng.normal(0, 2, frame.shape), 0, 255).astype(np.uint8)
    vid.clean_frames.append(sensor)
    vid.frames.append(degrade(sensor, condition, rng))
    vid.masks.append(mask)
    vid.complete.append(complete)
    vid.vehicle_id.append(vid_id)


def write_video(vid: SynthVideo, path: str, fps: float = 25.0):
    h, w = vid.frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in vid.frames:
        wr.write(f)
    wr.release()
