# FEAT_SemiDense_TopicFM

**PAI-SG Phase 11 `TopicFM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained and tested on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| TopicFM | `representation.local_feature_matching` | supervised (synthetic homographies) | from_scratch, S budget | pass | 0.992 | 5 / 5 |

## Method

32 latent topics augment the coarse features. Reference: assuming no motion; minimum = reference + 0.20.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Giang, Song & Jo, TopicFM: Robust and interpretable topic-assisted feature matching, AAAI 2023

## Results

Data: KITTI Object images (grey, 128x416, frames 0-2999, every 5th frame is test) and random homographies of them with exact ground truth; 300 test pairs.

Value: share of all co-visible 8x8 cells matched within 3 px.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `fm_topicfm` | 0.992 | 0.044 | 0.244 | 1.744 -> 0.564 | pass |
| 778 | `fm_topicfm_s778` | 0.992 | 0.044 | 0.244 | 1.770 -> 0.555 | pass |
| 779 | `fm_topicfm_s779` | 0.992 | 0.044 | 0.244 | 1.741 -> 0.563 | pass |
| 780 | `fm_topicfm_s780` | 0.992 | 0.044 | 0.244 | 1.798 -> 0.569 | pass |
| 781 | `fm_topicfm_s781` | 0.992 | 0.044 | 0.244 | 1.733 -> 0.568 | pass |

All 5 finished seeds: mean 0.992, range 0.992 - 0.992 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 1019633 |
| bs | 8 |
| simple_reference | 0.0438 |
| train_min | 6.7 |
| peak_vram_gb | 1.25 |

</details>

Planar synthetic motion only: this says nothing about real viewpoint change, day/night or indoor benchmarks.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `fm_topicfm_model.pth` (4.1 MB), SHA-256 `8a878331b305543acbce65679621028e8db918ffeaa36f775547996f842d434a`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_match.py --model topicfm --name fm_topicfm
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
