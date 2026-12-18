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
| OpenCV SGBM (untuned) | 13.55 | 19.32 | 11.30 | 16.44 | 18.00 | 2.21 | 3.30 | 256 |
| OpenCV SGBM | 14.46 | 20.00 | 11.99 | 16.92 | 19.30 | 2.24 | 3.22 | 249 |
| Census WTA | 25.60 | 31.27 | 22.54 | 27.95 | 31.57 | 4.05 | 5.35 | 152 |
| Census SGM (4 paths) | 12.45 | 19.10 | 10.14 | 16.43 | 17.46 | 1.84 | 3.45 | 390 |
| Census SGM (8 paths) | 11.76 | 18.34 | 9.52 | 15.71 | 16.71 | 1.79 | 3.36 | 661 |
| MC-CNN WTA | 14.33 | 20.46 | 12.23 | 18.00 | 19.03 | 2.26 | 3.61 | 867 |
| MC-CNN + SGM | 8.77 | 15.11 | 6.81 | 12.65 | 13.38 | 1.40 | 2.88 | 1439 |
| TinyStereoNet (end-to-end) | 44.91 | 48.91 | 31.81 | 36.36 | 65.95 | 3.96 | 4.70 | 195 |

ETH3D two-view (12 pairs):

| method | bad-2.0 noc | bad-2.0 all | D1 noc | D1 all | bad-1.0 noc | EPE noc | EPE all | ms / MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (untuned) | 9.62 | 9.83 | 8.27 | 8.44 | 15.02 | 2.78 | 2.83 | 210 |
| OpenCV SGBM | 7.17 | 7.54 | 4.65 | 4.89 | 15.30 | 1.30 | 1.36 | 203 |
| Census WTA | 38.83 | 39.31 | 34.40 | 34.89 | 48.06 | 4.70 | 4.90 | 138 |
| Census SGM (4 paths) | 6.19 | 7.41 | 4.49 | 5.69 | 13.04 | 0.98 | 1.30 | 340 |
| Census SGM (8 paths) | 4.82 | 6.02 | 3.43 | 4.61 | 11.09 | 0.82 | 1.15 | 575 |
| MC-CNN WTA | 26.70 | 27.31 | 24.04 | 24.67 | 32.57 | 3.74 | 3.93 | 818 |
| MC-CNN + SGM | 6.32 | 7.46 | 4.25 | 5.40 | 11.86 | 0.77 | 1.12 | 1323 |
| TinyStereoNet (end-to-end) | 13.16 | 14.19 | 7.21 | 8.28 | 33.05 | 1.25 | 1.44 | 197 |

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
  pixels; the same cost after 8-path SGM on 11.8 % and 4.8 %, lower on all 27
  pairs. With penalties searched for each path count (4 paths: P1 = 64,
  P2 = 320, tau = 10, q = 3; 8 paths: P1 = 56, P2 = 256, tau = 15, q = 4),
  going from 4 to 8 paths helps on both datasets, narrowly on ETH3D: ETH3D
  6.2 to 4.8 % (lower on 6 of 12 pairs, interval -2.8 to -0.1 points),
  Middlebury 12.5 to 11.8 % (lower on 14 of 15, interval -1.1 to -0.2). The
  4-path SGM takes about half the run time (ms / MP column). On the train+val
  pairs the 8-path optimum is lower too (4.59 against 4.81 %,
  `results/search_sgm.csv` and `results/search_sgm4.csv`).
- **The learned cost helps on Middlebury.** Without aggregation its error is
  14.3 % against 25.6 % for census (lower on all 15 pairs; part of this gap is
  support size, since the network sees 11 x 11 patches and census a 7 x 9
  window). After the same SGM it is 8.8 % against 11.8 %: lower on 13 of the
  15 pairs, interval -4.7 to -1.5 points (-4.7 to -1.3 when MotorcycleE,
  PianoL and PlaytableP are resampled together with their base scene). It is
  also lower than tuned OpenCV (14.5 %) on 14 of 15 pairs. Pixel-pooled D1 on
  non-occluded pixels (KITTI devkit style) gives the same order: 6.89 / 9.77
  / 11.92 % for MC-CNN, census SGM, OpenCV. Census SGM is lower than OpenCV on
  12 of 15 pairs, but that gap is not resolved (OpenCV minus census SGM: -0.5
  to +5.9 points; -0.7 to +5.9 by scene).
- **The exposure and lighting variants show no extra robustness of the learned
  cost.** It is lowest on them too (MotorcycleE 2.8 %, census SGM 3.7 %,
  OpenCV 9.1 %; PianoL 16.0 %, 21.7 %, 36.1 %), but from Piano to PianoL its
  error more than doubles (7.5 to 16.0 %), while census SGM's rises by a
  similar amount (13.1 to 21.7 %) and OpenCV's far more (13.6 to 36.1 %). On
  MotorcycleE neither the census nor the learned cost is worse than on
  Motorcycle; only OpenCV's cost degrades (6.1 to 9.1 %). That fits the costs:
  census is invariant to monotonic intensity changes, OpenCV's
  Birchfield-Tomasi cost is not (Hirschmueller and Scharstein 2009), and the
  learned cost normalises each image and was trained with gain jitter and the
  E/L variants.
- **On ETH3D census SGM has the lowest error, and the learned cost does not
  help.** MC-CNN + SGM has 6.3 % bad-2.0 against 4.8 % for census SGM and is
  worse on 10 of the 12 pairs (interval +0.4 to +2.8 points); against tuned
  OpenCV it is lower on 7 of 12 pairs, within the noise (-2.7 to +1.3). Tuned OpenCV
  (7.2 %) is behind census SGM on 9 of 12 pairs, and the interval excludes
  zero (OpenCV minus census SGM: +0.5 to +4.2 points), although on
  `electro_3l` (left image almost black) OpenCV is at 3.2 % while census SGM
  and MC-CNN reach 7.4 % and 11.9 %. Without that pair the means are census
  SGM 4.6 %, OpenCV 7.5 %, MC-CNN 5.8 %. On `electro_3s` OpenCV has 16.3 %
  against 8.1 % and 15.1 %. On all pixels census SGM also has the lower D1
  (4.6 vs 4.9 % for OpenCV, though OpenCV is lower on 7 of 12 pairs; OpenCV
  minus census SGM -1.1 to +2.0) and mean EPE (1.15 vs 1.36 px, interval
  -0.59 to +1.41), both within the noise; MC-CNN + SGM has the lowest mean
  EPE on all pixels (1.12 px), within the noise of census SGM (-0.11 to +0.02
  px). Twelve pairs from three locations
  are a small sample, and pairs from one location are correlated. The network
  saw only two ETH3D locations in training.
- **Large disparities.** Between 80 and 140 px (quarter resolution; only
  Vintage and Jadeplant reach them) OpenCV's bad-2.0 is 21-52 % per 10 px bin,
  own SGM 9-35 % and MC-CNN 13-24 %. These bins hold 4 % of the non-occluded
  pixels, so they move the averages only a little.
- **Occlusions and the left border.** OpenCV and the SGM-based methods get both
  images padded on the left by the disparity range, so a pixel whose true
  match lies outside the right image is not limited to disparities up to its
  own column. Before the census and MC-CNN SGM got this padding (the results
  up to commit 821e05d), many such pixels passed the left-right check with a
  too small disparity, which put census SGM behind OpenCV on most "all"
  metrics; the padding lowered their non-occluded errors too. Now bad-2.0 on
  all pixels (occluded included) is 20.0 % (OpenCV), 18.3 % (census SGM) and
  15.1 % (MC-CNN) on Middlebury. MC-CNN + SGM has the lowest mean Middlebury
  EPE on all pixels (2.88 px against 3.22 for OpenCV and 3.36 for census SGM),
  below census SGM (interval -0.87 to -0.10 px) but not resolved against
  OpenCV (-1.29 to +0.36 px, lower on 7 of 15 pairs); OpenCV and census SGM
  are within the noise of each other (-1.11 to +1.11 px). Some rows still go
  wrong at the border (MotorcycleE in the figure): a pixel at the very edge
  can pass the left-right check with a near-zero disparity, and the background
  filling then extends that value over the rejected run next to it.
- **Parameter search.** A common default (block 5, P1 = 8 bs², P2 = 32 bs²,
  uniqueness 10, speckle window 100, 8-path HH mode) was the best of 64 random
  settings (7.34 % on train+val); coordinate descent then found block 3,
  P1 = 6 bs² (P2 stays at 32 bs²), uniqueness 25, speckle window 600, speckle
  range 1 and a left-right threshold of 32 px (6.30 %). On the test split this helps ETH3D
  (9.6 to 7.2 %, lower on 8 of 12 pairs, interval -6.6 to +0.8 points) and
  makes Middlebury slightly worse (13.55 to 14.46 %, interval -0.2 to +2.2);
  neither change is resolved.
- **The end-to-end network is the weakest, and it is underfit.** It trained
  for 2,682 steps of a cosine schedule planned over 3,000 (the learning rate
  was at 3 % of its peak at the end), and its validation bad-2.0 was lowest at
  the last step (27.7 %, the kept checkpoint). On the test split it has 44.9 %
  bad-2.0 on Middlebury (8.8-14.5 % for the SGM-based methods) and is wrong on
  73-100 % of the pixels in every 10 px bin above 80 px. It does not fit its
  own training scenes either: 33.6 % bad-2.0 on the 10 Middlebury training
  pairs (EPE 2.9 px), against 7.1 % for census SGM and 5.4 % for MC-CNN + SGM,
  and 9.5 % on the 12 ETH3D training pairs (2.5 % and 1.6 %;
  `results/train_summary.json`; the census SGM parameters were searched on
  these scenes and the MC-CNN network was trained on them, so their numbers
  are optimistic). So this run is limited by fitting (training length,
  architecture), and it cannot say whether 22 training pairs are too few. On
  ETH3D, with small disparities, it is closer: its EPE all (1.44 px) is within
  the noise of OpenCV, though above census SGM's 1.15 px and MC-CNN + SGM's
  1.12 px (intervals +0.15 to +0.44 and +0.19 to +0.47 px), and its D1 all
  (8.3 %) is above OpenCV's 4.9 %, census SGM's 4.6 % and MC-CNN + SGM's 5.4 %
  (intervals +0.2 to +6.9, +0.7 to +7.0 and +0.1 to +6.0 points). Its maps are
  imprecise, with 33.0 % of non-occluded pixels off by more than 1 px against
  11.1-15.3 % for OpenCV, census SGM and MC-CNN + SGM
  (each lower on all 12 pairs). The learned *matching cost* pays off on
  Middlebury (not on ETH3D); the learned full pipeline does not, and synthetic
  pre-training (Scene Flow, Mayer et al. 2016), the usual remedy, was not part
  of this study.

## Rectification and search ranges

**Rectification mismatch.** All training, validation and search scenes are the
`-perfect` 2014 versions (no vertical offset). 12 of the 15 Middlebury test
pairs have imperfect rectification; their quarter-resolution calib files list
an average residual vertical disparity of 0.04-0.32 px and a maximum of up to
1.3 px (Pipes); the per-pair values, written by `make data`, are in
`results/middeval3_rectification.json`. On the one scene that is in the test
set both ways, bad-2.0 noc for Playtable against PlaytableP is 20.47 vs 8.41 %
for census SGM, 10.18 vs 6.02 % for MC-CNN + SGM, 7.95 vs 7.08 % for OpenCV
and 49.58 vs 36.68 % for TinyStereoNet; only census SGM's error more than
doubles. Training and searching on the `-imperfect` versions, or a
vertical-shift augmentation, was not tried.

**Vertical-shift test.** `make vshift` shifts the right image of the three
perfectly rectified test pairs (ArtL, PlaytableP, Teddy) vertically and scores
the methods again with unchanged parameters. Mean bad-2.0 noc over the three
pairs, change against no shift in brackets (`results/vshift_summary.csv`; per
pair in `results/vshift_sensitivity.csv`):

| method | no shift | vertical blur only | dy = +0.5 px | dy = +1 px | dy = -1 px |
|---|---:|---:|---:|---:|---:|
| OpenCV SGBM | 9.98 | 10.27 (+0.28) | 12.97 (+2.98) | 27.07 (+17.09) | 24.68 (+14.70) |
| Census SGM (8 paths) | 6.87 | 8.06 (+1.19) | 16.97 (+10.10) | 28.41 (+21.54) | 27.85 (+20.98) |
| MC-CNN + SGM | 5.70 | 6.27 (+0.57) | 10.97 (+5.27) | 21.60 (+15.90) | 20.89 (+15.19) |
| TinyStereoNet (end-to-end) | 43.20 | 46.05 (+2.85) | 47.62 (+4.41) | 53.13 (+9.92) | 50.24 (+7.03) |

A half-row shift costs census SGM 10.1 points, MC-CNN + SGM 5.3 and OpenCV
3.0. The vertical blur alone, which blurs more than the half-row interpolation
does, costs census SGM only 1.2, so most of its loss comes from the offset
itself. A whole row costs each SGM-based method 15-22 points and
TinyStereoNet, which starts far behind, 7-10. This matches Playtable: census
SGM is the method most hurt by residual vertical disparity.

**Search ranges.** The coordinate-descent ranges extend past the optima of the
narrower search in earlier versions (its results are in commit fdd10ce), and
the 4-path census SGM now has its own search. Every committed optimum lies
inside its range (`tests/test_search.py`); the OpenCV pre-filter cap stops at
127 because OpenCV stores the clipped intensities in 8 bits. Every search
stopped because a round brought no gain, before the limit of six rounds. The
wider ranges lowered the train+val objective of OpenCV and census SGM; on the
test split both had a lower ETH3D and a higher Middlebury error than with the
narrower search (compared before the left padding). At the census SGM
optimum the train+val error is 2.26 % on the 15 ETH3D pairs and 7.27 % on
the 13 Middlebury 2014 pairs (`results/search_sgm.csv`). One setting serves
both datasets; per-dataset parameters were not tried.

**Searches and the left padding.** After the census and MC-CNN SGM got their
left padding, their three searches were run again from scratch on the padded
pipeline; the committed `results/search_*.csv` and `results/params/` are
these reruns (the OpenCV search is not affected). Both census SGM searches
returned the same optimum as before the padding, with fewer (8 paths) or
more (4 paths) settings scored on the way. The MC-CNN + SGM optimum moved
to P1 = 0.96, P2 = 10.24, tau = 10, q = 6 (its unpadded optimum and search
are in commit b62ebd7).
