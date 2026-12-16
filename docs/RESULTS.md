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
| OpenCV SGBM (untuned) | 13.55 | 19.32 | 11.30 | 16.44 | 18.00 | 2.21 | 3.30 | 276 |
| OpenCV SGBM | 14.46 | 20.00 | 11.99 | 16.92 | 19.30 | 2.24 | 3.22 | 272 |
| Census WTA | 25.61 | 31.25 | 22.56 | 27.93 | 31.58 | 4.06 | 5.35 | 167 |
| Census SGM (4 paths) | 13.10 | 20.83 | 10.81 | 18.36 | 18.07 | 2.04 | 4.21 | 501 |
| Census SGM (8 paths) | 12.67 | 20.39 | 10.46 | 18.00 | 17.56 | 2.10 | 4.26 | 940 |
| MC-CNN WTA | 14.36 | 20.45 | 12.26 | 17.94 | 19.08 | 2.27 | 3.65 | 957 |
| MC-CNN + SGM | 9.49 | 17.24 | 7.52 | 15.08 | 14.12 | 1.55 | 3.70 | 1735 |
| TinyStereoNet (end-to-end) | 44.91 | 48.91 | 31.81 | 36.36 | 65.95 | 3.96 | 4.70 | 229 |

ETH3D two-view (12 pairs):

| method | bad-2.0 noc | bad-2.0 all | D1 noc | D1 all | bad-1.0 noc | EPE noc | EPE all | ms / MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (untuned) | 9.62 | 9.83 | 8.27 | 8.44 | 15.02 | 2.78 | 2.83 | 238 |
| OpenCV SGBM | 7.17 | 7.54 | 4.65 | 4.89 | 15.30 | 1.30 | 1.36 | 233 |
| Census WTA | 38.83 | 39.31 | 34.40 | 34.89 | 48.06 | 4.71 | 4.91 | 179 |
| Census SGM (4 paths) | 6.48 | 8.29 | 4.79 | 6.61 | 13.25 | 1.03 | 1.48 | 596 |
| Census SGM (8 paths) | 5.46 | 7.34 | 4.10 | 5.99 | 11.61 | 0.95 | 1.42 | 1230 |
| MC-CNN WTA | 26.72 | 27.32 | 24.06 | 24.65 | 32.63 | 3.74 | 3.95 | 947 |
| MC-CNN + SGM | 9.46 | 11.20 | 6.90 | 8.70 | 15.83 | 1.09 | 1.54 | 2083 |
| TinyStereoNet (end-to-end) | 13.16 | 14.19 | 7.21 | 8.28 | 33.05 | 1.25 | 1.44 | 235 |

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
  pixels; the same cost after 8-path SGM on 12.7 % and 5.5 %, lower on all 27
  pairs. With penalties searched for each path count (4 paths: P1 = 64,
  P2 = 320, tau = 10, q = 3; 8 paths: P1 = 56, P2 = 256, tau = 15, q = 4),
  going from 4 to 8 paths is not measurably better on either dataset: ETH3D
  6.5 to 5.5 % (lower on 6 of 12 pairs, interval -2.4 to +0.2 points),
  Middlebury 13.1 to 12.7 % (lower on 12 of 15, interval -0.9 to +0.1). On
  the train+val pairs the 4-path optimum is even slightly lower (5.22 against
  5.28 %, `results/search_sgm4.csv` and `results/search_sgm.csv`), at about
  half the run time (ms / MP column).
- **The learned cost helps on Middlebury.** Without aggregation its error is
  14.4 % against 25.6 % for census (lower on all 15 pairs; part of this gap is
  support size, since the network sees 11 x 11 patches and census a 7 x 9
  window). After the same SGM it is 9.5 % against 12.7 %: lower on 14 of the
  15 pairs, interval -5.1 to -1.6 points (-5.0 to -1.4 when MotorcycleE,
  PianoL and PlaytableP are resampled together with their base scene). It is
  also lower than tuned OpenCV (14.5 %) on 14 of 15 pairs. Pixel-pooled D1 on
  non-occluded pixels (KITTI devkit style) gives the same order: 7.55 / 10.66
  / 11.92 % for MC-CNN, census SGM, OpenCV. Census SGM is lower than OpenCV on
  10 of 15 pairs, but that gap is not resolved (OpenCV minus census SGM: -1.4
  to +4.9 points; -1.5 to +4.8 by scene).
- **The exposure and lighting variants show no extra robustness of the learned
  cost.** It is lowest on them too (MotorcycleE 3.4 %, census SGM 4.4 %,
  OpenCV 9.1 %; PianoL 17.5 %, 22.6 %, 36.1 %), but from Piano to PianoL its
  error more than doubles (8.2 to 17.5 %), while census SGM's rises by a
  similar amount (13.9 to 22.6 %) and OpenCV's far more (13.6 to 36.1 %). On
  MotorcycleE neither the census nor the learned cost is worse than on
  Motorcycle; only OpenCV's cost degrades (6.1 to 9.1 %). That fits the costs:
  census is invariant to monotonic intensity changes, OpenCV's
  Birchfield-Tomasi cost is not (Hirschmueller and Scharstein 2009), and the
  learned cost normalises each image and was trained with gain jitter and the
  E/L variants.
- **On ETH3D census SGM has the lowest error, and the learned cost does not
  help.** MC-CNN + SGM has 9.5 % bad-2.0 against 5.5 % for census SGM and is
  worse on 11 of the 12 pairs (interval +1.9 to +6.2 points). Tuned OpenCV
  (7.2 %) is behind census SGM on 9 of 12 pairs, but the interval includes
  zero (OpenCV minus census SGM: -0.1 to +3.4 points), mostly because of one
  pair: on `electro_3l` (left image almost black) OpenCV is at 3.2 % while
  census SGM and MC-CNN reach 7.9 % and 17.7 %. Without that pair the means
  are census SGM 5.2 %, OpenCV 7.5 %, MC-CNN 8.7 %. On `electro_3s` OpenCV has
  16.3 % against 9.4 % and 18.9 %. OpenCV's lower D1 all (4.9 vs 6.0 % for
  census SGM, lower on 9 of 12 pairs) is within the noise (interval -2.7 to
  +0.8), and so is its mean EPE on all pixels (1.36 vs 1.42 px, interval
  -1.02 to +1.30). The network saw only two ETH3D locations in training.
- **Large disparities.** Between 80 and 140 px (quarter resolution; only
  Vintage and Jadeplant reach them) OpenCV's bad-2.0 is 21-52 % per 10 px bin,
  own SGM 10-36 % and MC-CNN 14-24 %. These bins hold 4 % of the non-occluded
  pixels, so they move the averages only a little.
- **Occlusions and the left border.** On all pixels (occluded included) census
  SGM falls behind OpenCV: bad-2.0 all is 20.0 % (OpenCV), 20.4 % (census SGM)
  and 17.2 % (MC-CNN) on Middlebury. OpenCV has the lowest mean Middlebury EPE
  on all pixels (3.22 px against 3.70-4.26), lower than census SGM on 14 of 15
  pairs, but the interval of the mean gap includes zero (-2.2 to +0.4 px). The
  error maps show why: own SGM leaves a strip of wrong values at the left
  image border, where the true match lies outside the right image, while
  OpenCV with left padding fills it more plausibly.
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
  bad-2.0 on Middlebury (9.5-14.5 % for the SGM-based methods) and is wrong on
  73-100 % of the pixels in every 10 px bin above 80 px. It does not fit its
  own training scenes either: 33.6 % bad-2.0 on the 10 Middlebury training
  pairs (EPE 2.9 px), against 8.1 % for census SGM and 6.4 % for MC-CNN + SGM,
  and 9.5 % on the 12 ETH3D training pairs (2.9 % and 2.4 %;
  `results/train_summary.json`; the census SGM parameters were searched on
  these scenes and the MC-CNN network was trained on them, so their numbers
  are optimistic). So this run is limited by fitting (training length,
  architecture), and it cannot say whether 22 training pairs are too few. On
  ETH3D, with small disparities, it is closer: its EPE all (1.44 px) is within
  the noise of the SGM methods, and its D1 all (8.3 %) within that of census
  SGM and MC-CNN + SGM, though above OpenCV's 4.9 % (interval +0.2 to +6.9
  points). Its maps are imprecise, with 33.1 % of non-occluded pixels off by
  more than 1 px against 11.6-15.8 % for OpenCV, census SGM and MC-CNN + SGM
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
set both ways, bad-2.0 noc for Playtable against PlaytableP is 21.32 vs 9.18 %
for census SGM, 10.15 vs 6.47 % for MC-CNN + SGM, 7.95 vs 7.08 % for OpenCV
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
| Census SGM (8 paths) | 7.87 | 9.13 (+1.27) | 18.16 (+10.30) | 29.44 (+21.57) | 28.98 (+21.12) |
| MC-CNN + SGM | 6.51 | 7.17 (+0.66) | 11.81 (+5.30) | 22.95 (+16.44) | 21.88 (+15.37) |
| TinyStereoNet (end-to-end) | 43.20 | 46.05 (+2.85) | 47.62 (+4.41) | 53.13 (+9.92) | 50.24 (+7.03) |

A half-row shift costs census SGM 10.3 points, MC-CNN + SGM 5.3 and OpenCV
3.0. The vertical blur alone, which blurs more than the half-row interpolation
does, costs census SGM only 1.3, so most of its loss comes from the offset
itself. A whole row costs each SGM-based method 15-22 points and
TinyStereoNet, which starts far behind, 7-10. This matches Playtable: census
SGM is the method most hurt by residual vertical disparity.

**Search ranges.** The coordinate-descent ranges extend past the optima of the
narrower search in earlier versions (its results are in commit 439e96a), and
the 4-path census SGM now has its own search. Every committed optimum lies
inside its range (`tests/test_search.py`); the OpenCV pre-filter cap stops at
127 because OpenCV stores the clipped intensities in 8 bits. Every search
stopped because a round brought no gain, before the limit of six rounds. The
wider ranges lowered the train+val objective of OpenCV and census SGM; on the
test split both now have a lower ETH3D and a higher Middlebury error than with
the narrower search. At the census SGM optimum the train+val error is 2.65 %
on the 15 ETH3D pairs and 8.33 % on the 13 Middlebury 2014 pairs
(`results/search_sgm.csv`). One setting serves both datasets; per-dataset
parameters were not tried. MC-CNN + SGM kept its optimum (P1 = 0.64,
P2 = 10.24, tau = 5, q = 6).
