# VehicleSplitMerge

Vehicle splitting and merging: key frames, enhancement, segmentation, parts, order-free fusion.

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
```

## Run

```bash
# full pipeline on one video, figures per stage in --out
python main.py --video data/videos/street_vans.mp4 --out results/demo

# choose the fusion order yourself
python main.py --video data/videos/cobbled_street.mp4 --out results/demo --interactive

# reproduce the report
python experiments/run_all.py         # all experiments, ~10 min
python experiments/sprite_check.py    # Table 3c, ~4 min
python experiments/report_tables.py   # tables from the CSVs
python experiments/report_figures.py  # report figures, ~5 min

# unit tests, ~5 s
python tests/run_tests.py
```

Interactive keys: left-click = add part, `u` undo, `r` reset, `a` auto-complete, `Enter` fuse, `Esc` cancel.

## Layout

| Path                       | Content                                                        |
| -------------------------- | -------------------------------------------------------------- |
| `vsm/common.py`            | iterative threshold, noise estimates, connectivity, metrics    |
| `vsm/keyframes.py`         | Stage 1: key frames + Samples A/B baseline                     |
| `vsm/enhance.py`           | Stage 2: enhancement + baselines                               |
| `vsm/segment.py`           | Stage 3: segmentation + baselines                              |
| `vsm/parts.py`             | Stage 4: parts and descriptors + Sample A rules                |
| `vsm/fuse.py`              | Stage 5: fusion, click selector, baselines                     |
| `vsm/synth.py`             | VIA-Synth benchmark generator                                  |
| `vsm/pipeline.py`          | end-to-end runner and figures                                  |
| `experiments/`             | scripts behind every table and figure                          |
| `tests/`                   | unit tests for the claims in the report (Table C)              |
| `experiments/annotations/` | visual labels for the real videos (read by `report_tables.py`) |
| `data/videos/`             | the four input videos; licences below                          |

# Video sources and licences

Transcoded to 960 px wide MP4 (and, for `street_vans`, every 2nd frame) by `tools/prepare_data.py`.
CC BY-SA material (motorway_m62) remains under CC BY-SA 3.0.

| Clip                 | Wikimedia Commons file                                                                                                                             | Author            | Licence      |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- | ------------ |
| `street_vans.mp4`    | [Road_traffic_on_Stritarjeva_street.webm](https://commons.wikimedia.org/wiki/File:Road_traffic_on_Stritarjeva_street.webm)                         | Sounds of Changes | CC BY 3.0    |
| `cobbled_street.mp4` | [Traffic*on_a_cobbled_street*-\_soundscape.webm](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm)            | Sounds of Changes | CC BY 3.0    |
| `motorway_m62.mp4`   | [M62_motorway_from_the_Greystone_Road_footbridge.ogv](https://commons.wikimedia.org/wiki/File:M62_motorway_from_the_Greystone_Road_footbridge.ogv) | Rept0n1x          | CC BY-SA 3.0 |
| `night_motorway.mp4` | [Avtocesta.webm](https://commons.wikimedia.org/wiki/File:Avtocesta.webm)                                                                           | idioterna         | CC BY 3.0    |
# Visual-information-analysis-vechiles
