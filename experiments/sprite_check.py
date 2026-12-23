"""Circularity check (Table 3c): cut the sprites with the class method instead, rerun the segmentation comparison.

Run after run_all.py, ~4 min. Writes results/tables/synth_segmentation_alt_sprites.csv.
"""
from __future__ import annotations

import pathlib
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))

import run_all as R                                                              # noqa: E402
from vsm import enhance as E                                                     # noqa: E402
from vsm import segment as S                                                     # noqa: E402
from vsm.common import mask_scores, resize_width                                 # noqa: E402
from vsm.keyframes import analyse_video, background_full, extract_keyframes, read_frames   # noqa: E402
from vsm.synth import CONDITIONS, make_video, sprite_from                        # noqa: E402


def class_sprite(an, video, frame):
    f = read_frames(an.path, [frame], 960)[frame]
    return sprite_from(f, S.baseline_class_subtraction(f, background_full(an, frame)))


def main():
    videos = sorted({v for src in R.SPRITE_SOURCES.values() for v, _ in src} | {v for v, _ in R.SCENE_BACKGROUND.values()})
    analyses = {v: analyse_video(str(ROOT / 'data' / 'videos' / f'{v}.mp4')) for v in videos}
    rows, shown = [], []
    for scene, sources in R.SPRITE_SOURCES.items():
        sprites = []
        for (v, fr), sc in zip(sources, R.SPRITE_SCALE[scene]):
            sp = class_sprite(analyses[v], v, fr)
            img = cv2.resize(sp.image, None, fx=sc * R.SYN_W / 960, fy=sc * R.SYN_W / 960, interpolation=cv2.INTER_AREA)
            fit = min(1.0, 0.6 * R.SYN_W * 9 / 16 / img.shape[0], 0.6 * R.SYN_W / img.shape[1])
            if fit < 1.0:   # rough sprites can be too big for the scene
                print(f'  sprite {v} {fr} reduced by {fit:.2f} to fit the scene', flush=True)
                img = cv2.resize(img, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
            msk = cv2.resize(sp.mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            sprites.append(type(sp)(img, msk))
            shown.append((f'{scene}: {v} {fr}', img * msk[..., None]))
        bv, bf = R.SCENE_BACKGROUND[scene]
        background = resize_width(background_full(analyses[bv], bf), R.SYN_W)
        for cond in CONDITIONS:
            vid = make_video(background, sprites, cond, seed=7)
            an = extract_keyframes(vid.frames, width=R.SYN_W, analysis_width=320).analysis
            for k in range(len(sprites)):
                idx = [i for i, (vi, c) in enumerate(zip(vid.vehicle_id, vid.complete)) if vi == k and c]
                if not idx:
                    continue
                t = idx[len(idx) // 2]
                frame, gt = vid.frames[t], vid.masks[t]
                bg = background_full(an, t, R.SYN_W)
                enh, p = E.enhance(frame); eb, _ = E.enhance(bg, p)
                segs = {'proposed (hysteresis on colour-change evidence)': S.segment_vehicle(enh, eb).mask,
                        'Samples A/B: Laplacian + 2-means': S.baseline_sample_ab(enh),
                        'class automatic: |frame - bg| > iterative threshold': S.baseline_class_subtraction(enh, eb),
                        'trial-and-error: |frame - bg| > 30': S.baseline_fixed_subtraction(enh, eb)}
                for name, m in segs.items():
                    rows.append(dict(scene=scene, condition=cond, vehicle=k, method=name, **mask_scores(m, gt)))
            print(scene, cond, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'tables' / 'synth_segmentation_alt_sprites.csv', index=False)
    fig, ax = plt.subplots(1, len(shown), figsize=(3 * len(shown), 2.4))
    for a, (t, img) in zip(ax, shown):
        a.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); a.set_title(t, fontsize=8); a.axis('off')
    fig.suptitle('VIA-Synth sprites cut by the class method (|frame - bg| > iterative threshold)')
    fig.tight_layout(); fig.savefig(ROOT / 'results' / 'figures' / 'alt_sprites.png', dpi=100); plt.close(fig)


if __name__ == '__main__':
    main()
