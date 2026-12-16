# Full test results

Back to the [README](../README.md#what-the-numbers-say).

"WTA" rows are the same pipeline as the SGM rows with the aggregation switched
off: sub-pixel fit, 3 x 3 median, left-right check and background filling still
run, so the WTA-to-SGM gap measures aggregation alone. "OpenCV SGBM" is the
tuned setting.

The ms / MP column is the median wall-clock time per megapixel from one run
(`runtime_ms_per_mpix_median` in `results/test_summary.json`) on a shared Apple
M3 Pro under a 3-thread cap: OpenCV's MODE_HH runs on one thread, the numba SGM
on three, and the MC-CNN features and TinyStereoNet on the GPU. It was not
repeated under controlled load and changes with the machine and its load, so
it is a rough indication and not a speed ranking.

Middlebury MiddEval3-Q (15 pairs):

| method | bad-2.0 noc | bad-2.0 all | D1 noc | D1 all | bad-1.0 noc | EPE noc | EPE all | ms / MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (untuned) | 13.55 | 19.32 | 11.30 | 16.44 | 18.00 | 2.21 | 3.30 | 638 |
| OpenCV SGBM | 13.49 | 19.15 | 11.30 | 16.27 | 18.08 | 2.15 | 3.08 | 565 |
| Census WTA | 25.61 | 31.25 | 22.56 | 27.93 | 31.58 | 4.06 | 5.35 | 312 |
| Census SGM (4 paths) | 11.57 | 19.36 | 9.52 | 17.06 | 16.26 | 1.75 | 3.83 | 1545 |
| Census SGM (8 paths) | 11.19 | 18.99 | 9.10 | 16.68 | 15.89 | 1.75 | 3.86 | 2744 |
| MC-CNN WTA | 14.36 | 20.45 | 12.26 | 17.94 | 19.08 | 2.27 | 3.65 | 1221 |
| MC-CNN + SGM | 9.49 | 17.24 | 7.52 | 15.08 | 14.12 | 1.55 | 3.70 | 3982 |
| TinyStereoNet (end-to-end) | 44.91 | 48.91 | 31.81 | 36.36 | 65.95 | 3.96 | 4.70 | 302 |

ETH3D two-view (12 pairs):

| method | bad-2.0 noc | bad-2.0 all | D1 noc | D1 all | bad-1.0 noc | EPE noc | EPE all | ms / MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (untuned) | 9.62 | 9.83 | 8.27 | 8.44 | 15.02 | 2.78 | 2.83 | 223 |
| OpenCV SGBM | 8.09 | 8.44 | 5.87 | 6.08 | 15.35 | 1.94 | 1.99 | 218 |
| Census WTA | 38.83 | 39.31 | 34.40 | 34.89 | 48.06 | 4.71 | 4.91 | 155 |
| Census SGM (4 paths) | 11.48 | 13.11 | 8.25 | 9.95 | 20.00 | 1.31 | 1.74 | 462 |
| Census SGM (8 paths) | 8.87 | 10.59 | 6.12 | 7.90 | 16.98 | 1.09 | 1.54 | 920 |
| MC-CNN WTA | 26.72 | 27.32 | 24.06 | 24.65 | 32.63 | 3.74 | 3.95 | 875 |
| MC-CNN + SGM | 9.46 | 11.20 | 6.90 | 8.70 | 15.83 | 1.09 | 1.54 | 1685 |
| TinyStereoNet (end-to-end) | 13.16 | 14.19 | 7.21 | 8.28 | 33.05 | 1.25 | 1.44 | 236 |

`all_test` in `results/test_summary.json` pools both datasets. The same
metrics on the training scenes (OpenCV, census SGM, MC-CNN + SGM and
TinyStereoNet) are in `results/train_summary.json`.

![bad-2.0 against ground-truth disparity](images/error_vs_disparity.png)

*bad-2.0 (non-occluded) per ground-truth disparity bin, pooled over the test
pairs; the lower panels show how many pixels fall in each bin. Bins with fewer
than 0.2 % of the pixels are left out, which leaves gaps in the lines.*

![training curves](images/training_curves.png)

*Training loss of both networks and their validation bad-2.0 during
training. MC-CNN is scored with raw winner-takes-all on its cost (no
aggregation, median or left-right check), which is the checkpoint-selection
score; TinyStereoNet with the same inference as at test time. The TinyStereoNet
loss is the sum of the coarse and the refined smooth-L1 term.*

## Discussion

Differences below are paired per image. Intervals are 95 % bootstrap intervals
of the mean difference over pairs, "lower on k of n" counts the pairs where a
method has the lower error; both come from `results/test_paired.csv` (`python
-m stereobench.stats`).

- **Aggregation does most of the work.** Census without aggregation
  (winner-takes-all, with the same median, left-right check and filling as
  SGM) is wrong on 25.6 % (Middlebury) and 38.8 % (ETH3D) of non-occluded
  pixels; the same cost after 8-path SGM on 11.2 % and 8.9 %, lower on all 27
  pairs. Going from 4 to 8 paths (both with the penalties searched for 8
  paths) helps on ETH3D (11.5 to 8.9 %, lower on 9 of 12 pairs, interval -4.0
  to -1.2 points) and not measurably on Middlebury (11.6 to 11.2 %, interval
  -1.0 to +0.2).
- **The learned cost helps on Middlebury.** Without aggregation its error is
  14.4 % against 25.6 % for census (lower on all 15 pairs; part of this gap is
  support size, since the network sees 11 x 11 patches and census a 7 x 9
  window). After the same SGM it is 9.5 % against 11.2 %: lower on 13 of the
  15 pairs, interval -3.0 to -0.6 points (-2.8 to -0.5 when MotorcycleE,
  PianoL and PlaytableP are resampled together with their base scene). It is
  also lower than tuned OpenCV (13.5 %) on 14 of 15 pairs. Pixel-pooled D1 on
  non-occluded pixels (KITTI devkit style) gives the same order: 7.55 / 9.26 /
  11.35 % for MC-CNN, census SGM, OpenCV. Census SGM is also ahead of OpenCV,
  on 12 of 15 pairs (OpenCV minus census SGM: +0.1 to +4.6 points; the
  scene-level interval just reaches zero).
- **The exposure and lighting variants show no extra robustness of the learned
  cost.** It is lowest on them too (MotorcycleE 3.4 %, census SGM 3.9 %,
  OpenCV 6.2 %; PianoL 17.5 %, 21.9 %, 34.3 %), but from Piano to PianoL its
  error doubles (8.2 to 17.5 %) just like census SGM's (10.6 to 21.9 %). On
  MotorcycleE neither the census nor the learned cost is worse than on
  Motorcycle; only OpenCV's cost degrades (5.0 to 6.2 %). That fits the costs:
  census is invariant to monotonic intensity changes, OpenCV's
  Birchfield-Tomasi cost is not (Hirschmueller and Scharstein 2009), and the
  learned cost normalises each image and was trained with gain jitter and the
  E/L variants.
- **On ETH3D the learned cost does not help, and the SGM methods cannot be
  ranked.** MC-CNN + SGM has 9.5 % bad-2.0 against 8.9 % for census SGM and is
  worse on 8 of the 12 pairs. Tuned OpenCV SGBM has the lowest mean (8.1 %),
  but it beats census SGM on only 5 of 12 pairs (interval -4.8 to +2.8
  points), and its lead comes from one pair: on `electro_3l` (left image
  almost black) OpenCV is at 2.8 % while census SGM and MC-CNN reach 20.6 %
  and 17.7 %. Without that pair the means are census SGM 7.8 %, OpenCV 8.6 %,
  MC-CNN 8.7 %. OpenCV is also clearly worst on `electro_3s` (27.9 % against
  17.2 % and 18.9 %). Its lower D1 all (6.1 vs 7.9 % for census SGM, lower on
  7 of 12 pairs) is within the noise too (interval -5.1 to +1.8), and its
  higher mean EPE on all pixels (1.99 vs 1.54 px) comes from `electro_3s`
  alone (without it 1.01 vs 1.47 px). The network saw only two ETH3D locations
  in training.
- **Large disparities.** Between 80 and 140 px (quarter resolution; only
  Vintage and Jadeplant reach them) OpenCV's bad-2.0 is 19-47 % per 10 px bin,
  own SGM 10-32 % and MC-CNN 14-24 %. These bins hold 4 % of the non-occluded
  pixels, so they move the averages only a little.
- **Occlusions and the left border.** On all pixels (occluded included) the
  gap between the SGM variants and OpenCV shrinks: bad-2.0 all is 19.2 %
  (OpenCV), 19.0 % (census SGM) and 17.2 % (MC-CNN) on Middlebury. OpenCV has
  the lowest mean Middlebury EPE on all pixels (3.08 px against 3.70-3.86),
  lower than census SGM on 13 of 15 pairs, but the interval of the mean gap
  includes zero (-1.7 to +0.2 px). The error maps show why: own SGM leaves a
  strip of wrong values at the left image border, where the true match lies
  outside the right image, while OpenCV with left padding fills it more
  plausibly.
- **Parameter search.** A common default (block 5, P1 = 8 bs², P2 = 32 bs²,
  uniqueness 10, speckle window 100, 8-path HH mode) was the best of 64 random
  settings; coordinate descent then found block 3, P2 = 48 bs², uniqueness 15,
  speckle window 200 (6.75 % vs 7.34 % on train+val). On the test split this
  helps ETH3D (9.6 to 8.1 %, lower on 9 of 12 pairs, interval -3.3 to -0.2
  points) and does not change Middlebury (13.55 to 13.49 %, interval -0.7 to
  +0.6).
- **The end-to-end network is the weakest, and it is underfit.** It trained
  for 2,682 steps of a cosine schedule planned over 3,000 (the learning rate
  was at 3 % of its peak at the end), and its validation bad-2.0 was lowest at
  the last step (27.7 %, the kept checkpoint). On the test split it has 44.9 %
  bad-2.0 on Middlebury (9.5-13.5 % for the SGM-based methods) and is wrong on
  73-100 % of the pixels in every 10 px bin above 80 px. It does not fit its
  own training scenes either: 33.6 % bad-2.0 on the 10 Middlebury training
  pairs (EPE 2.9 px), against 8.1 % for census SGM and 6.4 % for MC-CNN + SGM,
  and 9.5 % on the 12 ETH3D training pairs (3.8 % and 2.4 %;
  `results/train_summary.json`; the census SGM parameters were searched on
  these scenes and the MC-CNN network was trained on them, so their numbers
  are optimistic). So this run is limited by fitting (training length,
  architecture), and it cannot say whether 22 training pairs are too few. On
  ETH3D, with small disparities, it is closer: its D1 all (8.3 %) and EPE all
  (1.44 px) are within the noise of the SGM methods (intervals include zero),
  but its maps are imprecise, with 33.1 % of non-occluded pixels off by more
  than 1 px against 15.4-17.0 % for OpenCV, census SGM and MC-CNN + SGM (each
  lower on 11 or 12 of the 12 pairs). The learned *matching cost* pays off on
  Middlebury (not on ETH3D); the learned full pipeline does not, and synthetic
  pre-training (Scene Flow, Mayer et al. 2016), the usual remedy, was not part
  of this study.

## Rectification and search ranges

- **Rectification mismatch.** All training, validation and search scenes are
  the `-perfect` 2014 versions (no vertical offset). 12 of the 15 Middlebury
  test pairs have imperfect rectification; their quarter-resolution calib
  files list an average residual vertical disparity of 0.04-0.32 px and a
  maximum of up to 1.3 px (Pipes); the per-pair values, written by `make
  data`, are in `results/middeval3_rectification.json`. On the one scene that
  is in the test set both ways, bad-2.0 noc for Playtable against PlaytableP
  is 16.27 vs 6.98 % for census SGM, 10.15 vs 6.47 % for MC-CNN + SGM, 8.78 vs
  7.51 % for OpenCV and 49.58 vs 36.68 % for TinyStereoNet; only census SGM's
  error more than doubles. Training and searching on the `-imperfect`
  versions, or a vertical-shift augmentation, was not tried.
- **Searches hit range edges.** The census SGM optimum has P1 = 24, the top of
  the searched range, and the learned-cost SGM optimum sits at the edge for P2
  and tau and stopped after the maximum of three coordinate-descent rounds
  while still improving (4.63 to 4.61 % in the last round). The OpenCV optimum
  also sits on the edge of the refinement ranges for four parameters: block
  size 3 (minimum), uniqueness ratio 15 (maximum), speckle window 200
  (maximum) and pre-filter cap 63 (maximum). A wider search might move all of
  these optima. The 4-path census SGM reuses the 8-path parameters instead of
  its own search.
