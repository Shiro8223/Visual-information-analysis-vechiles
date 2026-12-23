"""Run the full pipeline on one video. Figures for every stage go to --out.

    python main.py --video data/videos/street_vans.mp4 --out results/demo
    python main.py --video data/videos/cobbled_street.mp4 --interactive

Interactive keys: left-click add part, u undo, r reset, a auto-complete, Enter fuse, Esc/q cancel.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import cv2

from vsm.pipeline import run_video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True, help='path to a video file')
    ap.add_argument('--out', default='results/demo', help='output folder for the figures')
    ap.add_argument('--interactive', action='store_true', help='choose the fusion order with the mouse')
    ap.add_argument('--seed', type=int, default=0, help='seed for shuffling the parts')
    ap.add_argument('--width', type=int, default=960, help='working width in pixels')
    args = ap.parse_args()
    summary = run_video(args.video, args.out, interactive=args.interactive, seed=args.seed, width=args.width)
    for s in summary:
        print(json.dumps({k: v for k, v in s.items() if k != 'parts' and not k.startswith('_')}))
        for d in s.get('parts', []):
            print('    ', d)
    if args.interactive:
        for f in sorted(pathlib.Path(args.out).glob('*_fused.png')):
            cv2.imshow(f'fused vehicle: {f.stem}', cv2.imread(str(f)))
            cv2.waitKey(0)
        cv2.destroyAllWindows()
    print(f'figures written to {pathlib.Path(args.out).resolve()}')


if __name__ == '__main__':
    main()
