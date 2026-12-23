"""End-to-end run: key frames, enhancement, segmentation, parts, fusion. Writes a figure per stage."""
from __future__ import annotations

import json
import pathlib

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from .common import overlay                                         # noqa: E402
from .enhance import enhance                                         # noqa: E402
from .fuse import SequenceSelector, evaluate_fusion, fuse, pieces_from_split   # noqa: E402
from .keyframes import extract_keyframes                             # noqa: E402
from .parts import PART_COLOURS, part_label_image, split_parts       # noqa: E402
from .segment import segment_vehicle                                 # noqa: E402


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def process_keyframe(frame, background, rng, interactive=False, sequence=None):
    """Stages 2-5 for one key frame. Returns all intermediate results."""
    enh, params = enhance(frame)
    enh_bg, _ = enhance(background, params)          # frame's mapping on the background
    seg = segment_vehicle(enh, enh_bg)
    split = split_parts(enh, seg.mask)
    pieces = pieces_from_split(split, rng)
    if sequence is None:
        if interactive:
            sequence = SequenceSelector(pieces).run()
            if sequence is None:
                raise KeyboardInterrupt('fusion cancelled by the user')
        else:
            sequence = list(rng.permutation(len(pieces)))   # random click order
    fused = fuse(pieces, sequence)
    ev = evaluate_fusion(fused, pieces, split.crop_bgr, split.crop_mask)
    return dict(enhanced=enh, params=params, enh_bg=enh_bg, seg=seg, split=split, pieces=pieces,
                sequence=sequence, fused=fused, eval=ev)


def figure_keyframe(res, frame, out: pathlib.Path, title: str):
    split, fused = res['split'], res['fused']
    fig, ax = plt.subplots(2, 4, figsize=(20, 8.5))
    ax = ax.ravel()
    panels = [(rgb(frame), '1. key frame'), (rgb(res['enhanced']), '2. enhanced'),
              (res['seg'].evidence, '3a. colour-change evidence'),
              (rgb(overlay(res['enhanced'], res['seg'].mask)), '3b. segmented vehicle'),
              (split.edges, '4a. edges inside the vehicle'),
              (rgb(part_label_image(split)), f'4b. {len(split.parts)} parts'),
              (rgb(res['eval']['aligned'][0]) if 'aligned' in res['eval'] else rgb(fused.image),
               f"5. fused (IoU {res['eval']['iou']:.3f})"),
              (rgb(split.crop_bgr * split.crop_mask[..., None]), 'segmented vehicle (target)')]
    for a, (img, t) in zip(ax, panels):
        a.imshow(img, cmap='magma' if img.ndim == 2 else None)
        a.set_title(t, fontsize=11)
        a.axis('off')
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in PART_COLOURS.values()]
    ax[5].legend(handles, PART_COLOURS.keys(), loc='lower right', fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def figure_parts(res, out: pathlib.Path):
    pieces = res['pieces']
    n = len(pieces)
    cols = min(6, n)
    rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    by_name = {p.name: p for p in res['split'].parts}
    for a in ax.ravel():
        a.axis('off')
    for i, p in enumerate(pieces):
        a = ax.ravel()[i]
        a.imshow(rgb(p.image))
        d = by_name[p.name].descriptors
        a.set_title(f"#{i} {p.name}\ncirc {d['circularity']:.2f} ecc {d['eccentricity']:.2f} E={d['euler']}",
                    fontsize=9)
    fig.suptitle('shuffled parts given to the fusion (positions hidden)')
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def figure_fusion_steps(res, out: pathlib.Path):
    steps = res['fused'].steps[:17]
    if not steps:
        return
    n = len(steps)
    cols = min(6, n)
    rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 2.4 * rows), squeeze=False)
    for a in ax.ravel():
        a.axis('off')
    for i, s in enumerate(steps):
        ax.ravel()[i].imshow(rgb(s))
        ax.ravel()[i].set_title(f"after {res['fused'].sequence[i + 1]}", fontsize=9)
    fig.suptitle(f"fusion, one placement per step; started from {res['fused'].sequence[0]} (the first click)")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def run_video(path: str, out_dir: str, interactive: bool = False, seed: int = 0, width: int = 960) -> list:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    kf = extract_keyframes(path, width)
    name = pathlib.Path(path).stem
    # key-frame signal figure
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), gridspec_kw=dict(height_ratios=[1, 1]))
    sig = kf.signals
    ax[0].plot(sig['score'], lw=1, label='score = area x sharpness x complete')
    ax[0].plot(kf.indices, sig['score'][kf.indices], 'rv', label='key frames')
    ax[0].legend(fontsize=8); ax[0].set_xlabel('frame')
    ax[1].plot(sig['camera'][:, 0], lw=1, label='camera x'); ax[1].plot(sig['camera'][:, 1], lw=1, label='camera y')
    ax[1].legend(fontsize=8); ax[1].set_ylabel('px (analysis scale)')
    fig.suptitle(f'{name}: half-window {kf.analysis.half_window} frames, threshold {kf.threshold:.2f}')
    fig.tight_layout(); fig.savefig(out / f'{name}_keyframe_signal.png', dpi=100); plt.close(fig)
    summary = []
    for i, (idx, frame, bg) in enumerate(zip(kf.indices, kf.frames, kf.backgrounds)):
        cv2.imwrite(str(out / f'{name}_kf{idx:04d}.jpg'), frame)
        try:
            res = process_keyframe(frame, bg, rng, interactive)
        except ValueError as e:          # e.g. empty mask
            summary.append(dict(video=name, frame=idx, error=str(e)))
            continue
        tag = f'{name}_kf{idx:04d}'
        figure_keyframe(res, frame, out / f'{tag}_stages.png', f'{name} - frame {idx}')
        figure_parts(res, out / f'{tag}_parts.png')
        figure_fusion_steps(res, out / f'{tag}_fusion_steps.png')
        cv2.imwrite(str(out / f'{tag}_fused.png'), res['fused'].image)
        summary.append(dict(video=name, frame=idx, parts=[p.description for p in res['split'].parts],
                            enhancement=res['params'].summary(), threshold=round(res['seg'].strong_threshold, 3),
                            n_parts=len(res['split'].parts),
                            sequence=res['fused'].sequence, iou=round(res['eval']['iou'], 4),
                            psnr=round(res['eval']['psnr'], 2), placed_exact=round(res['eval']['placed_exact'], 3),
                            candidate_passages=sum(n >= 2 for n in kf.signals['run_lengths']),
                            min_passage=kf.signals['min_passage'], _split=res['split']))
    public = [{k: v for k, v in s.items() if not k.startswith('_')} for s in summary]
    (out / f'{name}_summary.json').write_text(json.dumps(public, indent=2), encoding='utf-8')
    return summary   # '_split' kept for run_all.py
