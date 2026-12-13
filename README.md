# stereo-depth-benchmark

Dense stereo matching built from scratch and compared on open data: OpenCV
StereoSGBM with a parameter search, my own semi-global matching (census cost,
8-path aggregation, subpixel, left-right check) in numpy/numba, the same SGM
on a matching cost learned by a small MC-CNN-style Siamese network, and a tiny
end-to-end cost-volume network. Both networks are trained from scratch on 22
image pairs in under an hour on a laptop GPU. Everything is scored on 27
held-out pairs (all 15 MiddEval3 training pairs at quarter resolution and
12 ETH3D two-view pairs) that no method or parameter choice has seen.

Result in short: on Middlebury the learned MC-CNN cost with SGM has the fewest
outliers (lower than census SGM on 13 of 15 pairs). On ETH3D the three
SGM-based methods cannot be told apart with 12 test pairs from 3 locations.
The tiny end-to-end network is far behind on Middlebury and does not fit its
own training scenes either.

| method (test split) | Middlebury bad-2.0 noc | Middlebury D1 all | ETH3D bad-2.0 noc | ETH3D D1 all | EPE all, Middlebury / ETH3D (px) | runtime (ms / MP) |
|---|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (tuned) | 13.49 | 16.27 | 8.09 | 6.08 | 3.08 / 1.99 | 385 |
| Census SGM (8 paths) | 11.19 | 16.68 | 8.87 | 7.90 | 3.86 / 1.54 | 1415 |
| MC-CNN + SGM | **9.49** | 15.08 | 9.46 | 8.70 | 3.70 / 1.54 | 2797 |
| TinyStereoNet (end-to-end) | 44.91 | 36.36 | 13.16 | 8.28 | 4.70 / 1.44 | 587 |

Percentages of pixels, image-averaged; Middlebury errors are in
quarter-resolution pixels. **Bold** marks the only column whose lowest mean is
ahead of every other row with a paired 95 % bootstrap interval that excludes
zero (`results/test_paired.csv`); in the other columns the best mean is not
resolved by this test set. Runtime is the median over the 27 test pairs under
a 3-thread cap (MC-CNN features and TinyStereoNet on the Apple M3 Pro GPU).
Raw numbers: `results/test_summary.json`, `results/test_per_image.csv`. KITTI
2015 is supported (`make kitti`) but was not run, because its download needs a
registration.

![disparity maps and error maps, Middlebury](docs/images/examples_middlebury.png)

*Two Middlebury test pairs. Top row: left image, ground truth and each
method's disparity on one colour scale. Bottom row: occlusion mask and error
classes. The error maps colour every pixel with ground truth (occluded ones
included), so the panel titles give bad-2.0 for both regions. The orange strip
at the left border of the SGM maps is mostly occluded ground truth.*

![disparity maps and error maps, ETH3D](docs/images/examples_eth3d.png)

*Two ETH3D test pairs, same layout: `electro_3l` (left image almost black),
where OpenCV is far better than census SGM and MC-CNN + SGM, and
`terrains_2l`.*

![metrics per method](docs/images/metrics_test.png)

*All eight compared methods on the three headline metrics, image-averaged.*

![bad-2.0 against ground-truth disparity](docs/images/error_vs_disparity.png)

*bad-2.0 (non-occluded) per ground-truth disparity bin, pooled over the test
pairs; the lower panels show how many pixels fall in each bin. Bins with fewer
than 0.2 % of the pixels are left out, which leaves gaps in the lines.*

![training curves](docs/images/training_curves.png)

*Training loss of both networks and their validation bad-2.0 during
training. MC-CNN is scored with raw winner-takes-all on its cost (no
aggregation, median or left-right check), which is the checkpoint-selection
score; TinyStereoNet with the same inference as at test time. The TinyStereoNet
loss is the sum of the coarse and the refined smooth-L1 term.*

## What the numbers say

Differences below are paired per image. Intervals are 95 % bootstrap
intervals of the mean difference over pairs, "lower on k of n" counts the
pairs where a method has the lower error; both come from
`results/test_paired.csv` (`python -m stereobench.stats`).

- **Aggregation does most of the work.** Census without aggregation
  (winner-takes-all, with the same median, left-right check and filling as
  SGM) is wrong on 25.6 % (Middlebury) and 38.8 % (ETH3D) of non-occluded
  pixels; the same cost after 8-path SGM on 11.2 % and 8.9 %, lower on all
  27 pairs. Going from 4 to 8 paths (both with the penalties searched for 8
  paths) helps on ETH3D (11.5 to 8.9 %, lower on 9 of 12 pairs, interval
  -4.0 to -1.2 points) and not measurably on Middlebury (11.6 to 11.2 %,
  interval -1.0 to +0.2).
- **The learned cost helps on Middlebury.** Without aggregation its error is
  14.4 % against 25.6 % for census (lower on all 15 pairs; part of this gap is
  support size, since the network sees 11 x 11 patches and census a 7 x 9
  window). After the same SGM it is 9.5 % against 11.2 %: lower on 13 of the
  15 pairs, interval -3.0 to -0.6 points (-2.8 to -0.5 when MotorcycleE, PianoL and PlaytableP are
  resampled together with their base scene). It is also lower than tuned
  OpenCV (13.5 %) on 14 of 15 pairs. Pixel-pooled D1 on non-occluded pixels
  (KITTI devkit style) gives the same order: 7.55 / 9.26 / 11.35 % for MC-CNN,
  census SGM, OpenCV. Census SGM is also ahead of OpenCV, on 12 of 15 pairs
  (OpenCV minus census SGM: +0.1 to +4.6 points; the scene-level interval just
  reaches zero).
- **The exposure and lighting variants show no extra robustness of the
  learned cost.** It is lowest on them too (MotorcycleE 3.4 %, census SGM
  3.9 %, OpenCV 6.2 %; PianoL 17.5 %, 21.9 %, 34.3 %), but from Piano to
  PianoL its error doubles (8.2 to 17.5 %) just like census SGM's (10.6 to
  21.9 %). On MotorcycleE neither the census nor the learned cost is worse than
  on Motorcycle; only OpenCV's cost degrades (5.0 to 6.2 %). That fits the
  costs: census is invariant to monotonic intensity changes, OpenCV's
  Birchfield-Tomasi cost is not (Hirschmueller and Scharstein 2009), and the
  learned cost normalises each image and was trained with gain jitter and the
  E/L variants.
- **On ETH3D the learned cost does not help, and the SGM methods cannot be
  ranked.** MC-CNN + SGM has 9.5 % bad-2.0 against 8.9 % for census SGM and
  is worse on 8 of the 12 pairs. Tuned OpenCV SGBM has the lowest mean
  (8.1 %), but it beats census SGM on only 5 of 12 pairs (interval -4.8 to
  +2.8 points), and its lead comes from one pair: on `electro_3l` (left image
  almost black) OpenCV is at 2.8 % while census SGM and MC-CNN reach 20.6 %
  and 17.7 %. Without that pair the means are census SGM 7.8 %, OpenCV 8.6 %,
  MC-CNN 8.7 %. OpenCV is also clearly worst on `electro_3s` (27.9 % against
  17.2 % and 18.9 %). Its lower D1 all (6.1 vs 7.9 % for census SGM, lower on
  7 of 12 pairs) is within the noise too (interval -5.1 to +1.8), and its
  higher mean EPE on all pixels (1.99 vs 1.54 px) comes from `electro_3s`
  alone (without it 1.01 vs 1.47 px). The network saw only two ETH3D
  locations in training.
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
  was at 3 % of its peak at the end), and its validation bad-2.0 was lowest
  at the last step (27.7 %, the kept checkpoint). On the test split it has
  44.9 % bad-2.0 on Middlebury (9.5-13.6 % for the SGM-based methods) and is
  wrong on 73-100 % of the pixels in every 10 px bin above 80 px. It does not fit
  its own training scenes either: 33.6 % bad-2.0 on the 10 Middlebury
  training pairs (EPE 2.9 px), against 8.1 % for census SGM and 6.4 % for
  MC-CNN + SGM, and 9.5 % on the 12 ETH3D training pairs (3.8 % and 2.4 %;
  `results/train_summary.json`; the census SGM parameters were searched on
  these scenes and the MC-CNN network was trained on them, so their numbers are
  optimistic). So this run is limited by fitting (training length,
  architecture), and it cannot say whether 22 training pairs are too few. On ETH3D, with small disparities, it is closer:
  its D1 all (8.3 %) and EPE all (1.44 px) are within the noise of the SGM
  methods (intervals include zero), but its maps are imprecise, with 33.1 %
  of non-occluded pixels off by more than 1 px against 15.4-17.0 % for OpenCV,
  census SGM and MC-CNN + SGM (each lower on 11 or 12 of the 12 pairs). The
  learned *matching cost* pays off on Middlebury (not on ETH3D); the learned
  full pipeline does not, and synthetic pre-training (Scene Flow, Mayer et
  al. 2016), the usual remedy, was not part of this study.
- **Speed.** OpenCV is about 3.7x faster than own SGM (0.39 vs 1.42 s per
  megapixel). Both ran under the same 3-thread cap, but OpenCV's 8-path
  MODE_HH (the tuned setting) has no multi-threaded code path, so it ran on
  one core while the numba SGM used all three; per core the gap is larger.
  That is expected from hand-written SIMD C++ against plain numba. The learned
  cost adds about 1.4 s/MP on top of SGM.

### Full test results

"WTA" rows are the same pipeline as the SGM rows with the aggregation switched
off: sub-pixel fit, 3 x 3 median, left-right check and background filling still
run, so the WTA-to-SGM gap measures aggregation alone. "OpenCV SGBM" is the
tuned setting.

Middlebury MiddEval3-Q (15 pairs):

| method | bad-2.0 noc | bad-2.0 all | D1 noc | D1 all | bad-1.0 noc | EPE noc | EPE all | ms / MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (untuned) | 13.55 | 19.32 | 11.30 | 16.44 | 18.00 | 2.21 | 3.30 | 415 |
| OpenCV SGBM | 13.49 | 19.15 | 11.30 | 16.27 | 18.08 | 2.15 | 3.08 | 421 |
| Census WTA | 25.61 | 31.25 | 22.56 | 27.93 | 31.58 | 4.06 | 5.35 | 249 |
| Census SGM (4 paths) | 11.57 | 19.36 | 9.52 | 17.06 | 16.26 | 1.75 | 3.83 | 912 |
| Census SGM (8 paths) | 11.19 | 18.99 | 9.10 | 16.68 | 15.89 | 1.75 | 3.86 | 1874 |
| MC-CNN WTA | 14.36 | 20.45 | 12.26 | 17.94 | 19.08 | 2.27 | 3.65 | 1708 |
| MC-CNN + SGM | 9.49 | 17.24 | 7.52 | 15.08 | 14.12 | 1.55 | 3.70 | 3218 |
| TinyStereoNet (end-to-end) | 44.91 | 48.91 | 31.81 | 36.36 | 65.95 | 3.96 | 4.70 | 664 |

ETH3D two-view (12 pairs):

| method | bad-2.0 noc | bad-2.0 all | D1 noc | D1 all | bad-1.0 noc | EPE noc | EPE all | ms / MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM (untuned) | 9.62 | 9.83 | 8.27 | 8.44 | 15.02 | 2.78 | 2.83 | 329 |
| OpenCV SGBM | 8.09 | 8.44 | 5.87 | 6.08 | 15.35 | 1.94 | 1.99 | 328 |
| Census WTA | 38.83 | 39.31 | 34.40 | 34.89 | 48.06 | 4.71 | 4.91 | 192 |
| Census SGM (4 paths) | 11.48 | 13.11 | 8.25 | 9.95 | 20.00 | 1.31 | 1.74 | 656 |
| Census SGM (8 paths) | 8.87 | 10.59 | 6.12 | 7.90 | 16.98 | 1.09 | 1.54 | 1223 |
| MC-CNN WTA | 26.72 | 27.32 | 24.06 | 24.65 | 32.63 | 3.74 | 3.95 | 1448 |
| MC-CNN + SGM | 9.46 | 11.20 | 6.90 | 8.70 | 15.83 | 1.09 | 1.54 | 2575 |
| TinyStereoNet (end-to-end) | 13.16 | 14.19 | 7.21 | 8.28 | 33.05 | 1.25 | 1.44 | 464 |

`all_test` in `results/test_summary.json` pools both datasets. The same
metrics on the training scenes (OpenCV, census SGM, MC-CNN + SGM and
TinyStereoNet) are in `results/train_summary.json`.

## Method

The pipelines follow the usual split into matching cost, aggregation,
disparity selection and refinement (Scharstein and Szeliski 2002). All
methods see the same grayscale image pair. The matching-cost methods search
the scene's disparity range (`ndisp` from the Middlebury calib files, 64 for
ETH3D, 192 for KITTI). OpenCV needs the range in steps of 16 and rounds it up,
so on the 12 Middlebury test pairs whose `ndisp` is not a multiple of 16 it
searches up to 15 more disparities than the own SGM; on ETH3D and KITTI the
ranges are identical. The ETH3D calib files set `ndisp` to the image width
(707-942 px), so the range is derived from the ground truth of the ETH3D train
and val pairs only: their largest disparity is 61.3 px (`forest_1s`, val), and
64 is the next multiple of 16. The ETH3D test pairs reach at most 46.0 px
(`terrains_2s`), so none of their 2.86 million ground-truth pixels lies outside
the range (`results/eth3d_disparity_range.json`, written by `make data`, i.e.
`python -m stereobench.datasets --data <data dir>`). TinyStereoNet always uses
the 192 px range it was trained with (see below), which covers every test
ground-truth disparity (the largest is 161 px, in Vintage). All return a dense
map: pixels that a method rejects (own SGM: its left-right check; OpenCV: its
uniqueness test, speckle filter and left-right check) are filled per row with
the smaller (background) neighbour, the per-row part of the KITTI devkit's
background interpolation (a row with no valid pixel at all is set to 0, where
the devkit would extrapolate vertically). So every method is scored on exactly
the same pixels.

**OpenCV StereoSGBM** (`stereobench/sgbm.py`). OpenCV 5.1 `StereoSGBM`
(Birchfield-Tomasi pixel cost after an x-derivative prefilter, summed over a
block, then SGM over 5 paths in `sgbm` mode, 8 paths in `hh` mode, or the
parallel `3way` variant). Both images are padded on the left
by `numDisparities` columns before matching and the result is cropped again;
without this OpenCV leaves the leftmost `numDisparities` columns empty.
Parameters come from a search on the train and val scenes only
(`stereobench/search.py`, all 112 evaluated settings in
`results/search_sgbm.csv`): 64 random settings from a grid over block size,
P1/P2, uniqueness ratio, speckle window, pre-filter cap, `disp12MaxDiff` and
mode (5-path, 8-path, 3-way), then coordinate descent from the best one (one
parameter at a time over a wider range, at most three rounds, stopping early
when a round brings nothing). The objective is the mean bad-2.0 on
non-occluded pixels over the 28 train+val pairs.

**Own SGM** (`stereobench/sgm.py`, numpy + numba, under 400 lines). Census
transform over a 7 x 9 window (62 bits), Hamming distance as the matching cost,
aggregation along 4 or 8 scanline paths with penalties P1 / P2 where P2 is
divided by `q` across intensity steps of at least `tau` grey levels,
winner-takes-all with a parabola fit for subpixel disparity, the right-view
disparity read from the same aggregated volume along `x - d` (Hirschmueller
2008, no second aggregation), 3 x 3 median filter, left-right check with a
1 px threshold, background filling. P1, P2, q and tau are searched the same way
(coarse grid, then coordinate descent; `results/search_sgm.csv`) for 8 paths;
the 4-path row reuses the 8-path parameters. The "WTA" rows run this pipeline
with `paths = 0`: only the aggregation is skipped.

**Learned matching cost, MC-CNN-fast** (`stereobench/mccnn.py`). A Siamese
network of five 3 x 3 convolutions with 64 channels (148k parameters) maps an
11 x 11 patch to a unit vector; the cost is `1 - cosine`. Trained from scratch
on triplets from the training scenes only: the reference pixel; a positive
patch centred on the integer column nearest to the ground-truth match shifted
by up to +-0.5 px (so within 1 px of the sub-pixel match); and a negative
centred on the integer column nearest to a point 1.5 to 8 px away (1 to
8.5 px after rounding). Hinge loss with margin 0.2, Adam, batch 512, 40,000
iterations (a fixed step count; 25 minutes on the Apple GPU), random
gain/offset per patch, and a 25 % chance of using the exposure- or
lighting-changed right image (`im1E`, `im1L`) of the Middlebury 2014 scenes.
The checkpoint with the lowest validation bad-2.0 of raw WTA on the learned
cost (no aggregation, median or left-right check) is kept; here that is the
last one. At test time the network runs once over each full image and the cost
volume goes into the same SGM as the census cost, with its own P1 / P2 searched
on the validation scenes only (the network has seen the training scenes, so
their cost is optimistic).

**Tiny end-to-end network** (`stereobench/tinynet.py`, StereoNet-style, 271k
parameters). Feature tower to 1/8 resolution, difference cost volume over 24
levels (0-184 px), four 3 x 3 x 3 convolutions with batch norm and a fifth
down to one cost channel (each implemented exactly as three 2D convolutions,
checked against `Conv3d` in the tests, because PyTorch `Conv3d` training was
much slower on Apple MPS in a quick trial), soft-argmin over disparity
(Kendall et al. 2017), bilinear upsampling and a dilated residual refinement
guided by the left image. Loss: the sum of the smooth-L1 losses of the coarse
and the refined output on ground-truth pixels below 192 px; 256 x 512 crops,
batch 4, photometric jitter, the `im1E` / `im1L` variants and vertical flips,
same train / val split. Adam with learning rate 1e-3, warm-up and cosine decay
planned over 3,000 steps, seed 0, stopped after 2,682 steps. That is where the
30-minute budget of the committed run ended; `make all` runs exactly that step
count (`--max-steps 2682`), so the schedule does not depend on how fast the
machine is. Every 250 steps and at the end the network is scored on the validation scenes with
the same inference as at test time, and the checkpoint with the lowest
validation bad-2.0 is kept. At test time the network runs with the same 192 px
range on every scene: its 3D convolutions zero-pad the disparity axis and the
refinement input is the coarse disparity divided by that range, so a per-scene
range would give it inputs it never saw in training.

**Metrics** (`stereobench/metrics.py`). Errors are absolute disparity errors
in pixels at the evaluated resolution (quarter resolution for Middlebury, so
1 px here is 4 px at full size).

| metric | definition |
|---|---|
| EPE | mean absolute disparity error (px) |
| D1 | KITTI 2015 outlier rate: error > 3 px **and** > 5 % of the true disparity |
| bad-2.0 / bad-1.0 | share of pixels with error > 2 px / > 1 px |
| noc / all | non-occluded pixels / every pixel with ground truth |
| runtime | wall clock per pair (image already in memory, after JIT warm-up) divided by megapixels |

Tables average over images (each image weighted equally);
`results/test_summary.json` also has pixel-pooled numbers, which is how the
KITTI devkit reports D1.

**Paired statistics** (`stereobench/stats.py`, `results/test_paired.csv`).
For each dataset, metric and pair of methods: the mean per-pair difference, a
95 % percentile bootstrap interval over pairs (10,000 resamples, fixed seed),
for Middlebury also a bootstrap over the 12 scenes (MotorcycleE, PianoL and
PlaytableP resampled with their base scene), win counts, an exact sign test,
and the pair whose removal changes the difference most, with both means
without it. ETH3D has only 3 test locations, too few for a scene-level
bootstrap, so its intervals treat the 12 pairs as independent and are
optimistic.

`stereobench.metrics.disparity_to_depth` converts disparity to depth,
`Z = f * B / (d + doffs)`; no result here uses it.

## Data and split

| part | Middlebury | ETH3D two-view | pairs |
|---|---|---|---|
| train (fit networks; classical searches) | 10 Middlebury 2014 scenes that are not in MiddEval3, downsampled to quarter resolution | `delivery_area`, `playground` | 22 |
| val (pick checkpoints; all searches) | Bicycle1, Couch, Storage (2014, quarter res.) | `facade`, `forest` | 6 |
| test (never used for any choice) | all 15 MiddEval3 training pairs, quarter resolution (MiddEval3-Q) | `electro`, `terrace`, `terrains` | 27 |
| KITTI 2015 (if supplied) | | | 200 (cross-dataset, test only) |

The split is by scene: the MiddEval3 variants of one scene (Motorcycle and
MotorcycleE, Piano and PianoL, Playtable and PlaytableP) and all views of one
ETH3D location (for example `delivery_area_1l` ... `_3s`) stay in one part.
Ten of the twelve MiddEval3 training scenes are themselves Middlebury 2014
scenes (all but ArtL and Teddy), so only the 13 other 2014 scenes with public
ground truth are downloaded (`-perfect` versions) and used for training and
validation; no scene appears in both, under any variant name (checked in
`tests/test_prepare.py`). This keeps every MiddEval3 training pair available
as a test pair. The training scenes are perfectly rectified, while 12 of the
15 MiddEval3 test pairs (all but ArtL, Teddy and PlaytableP) have imperfect
rectification (see Limitations). The 2014 scenes only exist at full
resolution; `stereobench/prepare.py` downsamples them by 4 (area-averaged
images, block median of the ground truth, occlusion mask from a left-right
check of the two full-resolution ground-truth maps). A data test checks that
this ground truth is not shifted: warping the right image with it fits better
than with the ground truth moved by +-1 px on 9 of 10 scenes.

## Validation

- **Metrics against hand-computed arrays** (`tests/test_metrics.py`): EPE,
  D1 (including a 4 px error at 100 px disparity that is *not* a D1 outlier),
  bad-2.0 / bad-1.0, exact thresholds (`> 2`, not `>= 2`), masks, pooled
  counts, disparity-to-depth.
- **Census and SGM on synthetic data** (`tests/test_sgm.py`): the census bit
  pattern of a 3 x 3 patch and no bits for equal grey values, zero cost for
  identical images, the parabola sub-pixel step locating the vertex of a
  quadratic cost (2.3 and 4.7 px) to 1e-5 px, edge-aware P2 (P2 / q across
  steps >= tau, never below P1) and the full 8-path aggregation with q = 4
  against a direct implementation of the recursion, a shifted random texture
  recovered within 0.5 px on > 99 % of pixels with 4 and 8 paths (> 97 %
  without aggregation), a two-plane scene where SGM recovers both planes and
  the left-right check rejects the occluded strip, the left-right check
  rounding to the nearest column, background filling rules, and an external
  cost volume plugged into the same SGM.
- **OpenCV SGBM** recovers a known shift including the left border that
  OpenCV leaves empty without padding, and outside the first
  `numDisparities` columns its output is identical to an unpadded OpenCV call
  with P1 = 8 bs², P2 = 32 bs² (HH and 5-path modes, on a scene with a
  disparity step).
- **MC-CNN**: unit-norm features, cost equal to 1 - cosine against the right
  feature at x - d (checked at d = 1..7), the true shift of a textured pair
  being the cost minimum on most pixels even with random weights, `patch`
  equal to the receptive field of the convolutions, cost volume shape and
  invalid region, and the patch sampler cutting out exactly the ground-truth
  match.
- **TinyStereoNet**: the 2D-convolution form of the 3 x 3 x 3 convolution
  equals PyTorch `Conv3d` with the same weights; with exact 1/8-resolution
  features (pixel unshuffle), an L1 cost and no refinement, the cost volume,
  soft-argmin and x8 scaling return a known 16 px shift; full-resolution
  output for image sizes that are not multiples of 8.
- **Loaders and split** (`tests/test_datasets.py`, `tests/test_prepare.py`):
  `mask0nocc.png` decoding (255 non-occluded, 128 occluded, 0 no ground
  truth, infinite disparities dropped) for Middlebury and ETH3D scene folders;
  the split of every dataset; none of the 13 Middlebury 2014
  training/validation scenes is one of the 12 MiddEval3 test scenes; the
  quarter-resolution downsampling of a synthetic 2014 scene (calibration
  scaling of `ndisp`, `doffs`, focal length and principal point, block-median
  disparity, the occlusion mask). All of this runs in CI without data.
- **Paired statistics** (`tests/test_stats.py`): exact sign-test values, a
  bootstrap interval that contains a known shift, zero difference for
  identical inputs, and the most influential pair.
- **KITTI 2015**: decoding of known 16-bit PNG values (0 = no ground truth),
  a round trip, rejection of 8-bit files, extraction and loading of a
  synthetic `data_scene_flow.zip`, and a run of the two classical methods
  (OpenCV SGBM, census SGM) through the whole `kitti` evaluation on it.
- **ETH3D range**: the search-range rule (smallest multiple of 16 that
  contains the largest disparity) on edge cases, and, as a data check, that
  the train + val ground truth gives exactly `ETH3D_NDISP` = 64 and that no
  test disparity is above 63 px.
- **Data checks** (`tests/test_data.py`, local only): split sizes and no scene
  in two splits, nested masks, and the downsampled 2014 ground truth fitting
  the images better than the same ground truth shifted by +-1 px (on 9 of the
  10 training scenes; the test requires 8, and Shopvac, whose two images
  differ strongly in exposure, is flat).

CI (`.github/workflows/ci.yml`) runs everything except the data checks on
`ubuntu-latest` with Python 3.11 and CPU-only PyTorch.

## Quick start

```bash
make venv         # python3.11 -m venv .venv, then pip install -r requirements-lock.txt
make all          # download (~1.3 GB) -> prepare -> search -> train -> evaluate -> stats -> figures
make test         # unit tests (the data tests run only if the data is present)
```

`make all` writes data to `~/data/stereo-depth-benchmark` (change with
`make all DATA=/path`; `make test` passes it on as `STEREO_DATA`, which is what a
plain `pytest` run reads). `requirements-lock.txt` pins every package to the
version in the environment that produced the committed results (Python 3.11.13
on macOS arm64; among them numpy 2.4.6, numba 0.68.1, OpenCV 5.1.0 and PyTorch
2.15.0). The lock is exact for macOS arm64 only: on Linux, PyTorch from PyPI
also pulls CUDA packages that are not pinned, so for a CPU-only install run
`.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
before the lock file, as CI does with `requirements.txt` (lower bounds only).

The networks train on CUDA if it is available, else on Apple MPS, else on the
CPU. Training length is a fixed number of steps (MC-CNN 40,000; TinyStereoNet
2,682 of a 3,000-step schedule), so the schedule is the same on any hardware;
numbers from another device are not guaranteed to be bit-identical, and on a
CPU alone training takes many hours. `--time-limit-min` adds an optional
wall-clock cap; if it stops a run early, the script warns and records
`stopped_by_time_limit` in `results/*_train.json`. On a shared Apple M3 Pro
(3 CPU threads plus the GPU) the steps took: download about 10 min, OpenCV
search 8 min, census-SGM search 25 min, MC-CNN training 25 min, its SGM search
12 min, TinyStereoNet training 30 min, evaluation a few minutes. A
`make data` that was interrupted is repaired by running it again (archives are
checked member by member).

**KITTI 2015.** The data sits behind a registration form on cvlibs.net, so
it is not downloaded here. Download `data_scene_flow.zip` yourself, put it in
`~/data/stereo-depth-benchmark/kitti2015/`, then run `make kitti`. It extracts
the 200 training pairs (frame `_10`, `disp_noc_0` as "noc", `disp_occ_0` as
"all"), evaluates every method with the parameters and weights from
`make all` and writes `results/kitti_*.{json,csv}` plus two figures. The
loader is tested on a synthetic archive in KITTI's 16-bit PNG format
(`tests/test_io.py`).

## Repo layout

```
stereobench/
  download.py   prepare.py   datasets.py   io.py      data: fetch, unpack, downsample, load, split
  sgm.py        sgbm.py                                classical: own SGM, OpenCV wrapper
  mccnn.py      tinynet.py                             learned: matching cost, end-to-end network
  search.py     evaluate.py  metrics.py   stats.py     parameter search, scoring, paired comparisons
  figures.py    methods.py   runtime.py                plots, method registry, thread caps and timing
tests/          unit tests (CI) and data tests (local)
results/        raw outputs: searches, training logs, per-image metrics, summaries, paired statistics
docs/images/    figures in this README
Makefile        make venv / make all / make kitti / make test
requirements.txt / requirements-lock.txt   lower bounds / exact versions of the results run
```

## Limitations

- **No KITTI numbers.** The KITTI 2015 path is implemented and tested on a
  synthetic archive only. Nothing in this README is a KITTI result.
- **Quarter resolution for Middlebury.** All Middlebury errors are in
  quarter-resolution pixels (bad-2.0 here is bad-8.0 at full size), so they
  are not comparable with full- or half-resolution leaderboard numbers.
  MiddEval3's own default threshold (2 px at full resolution, i.e. 0.5 px
  here) is not reported, and D1 is a KITTI metric, used on all datasets here
  so that they share one outlier rate.
- **Small test set.** 15 Middlebury pairs from 12 scenes and 12 ETH3D pairs
  from 3 locations (6 of them from `electro`). Paired 95 % intervals of the
  difference in bad-2.0 noc between the SGM-based methods have half-widths of
  about 0.6-2.3 points on Middlebury and 0.9-3.8 points on ETH3D
  (`results/test_paired.csv`); ETH3D pairs from one location are correlated,
  so even those intervals are optimistic. Clearly resolved are the gain from
  aggregation, MC-CNN + SGM ahead of census SGM and OpenCV on Middlebury, and
  TinyStereoNet's gap on Middlebury and in bad-1.0 on ETH3D; the ETH3D ranking
  of the SGM-based methods is not.
- **Rectification mismatch.** All training, validation and search scenes are
  the `-perfect` 2014 versions (no vertical offset). 12 of the 15 Middlebury
  test pairs have imperfect rectification; their quarter-resolution calib
  files list an average residual vertical disparity of 0.04-0.32 px and a
  maximum of up to 1.3 px (Pipes). On the one scene that is in the test set
  both ways, bad-2.0 noc for Playtable against PlaytableP is 16.27 vs 6.98 %
  for census SGM, 10.15 vs 6.47 % for MC-CNN + SGM, 8.78 vs 7.51 % for OpenCV
  and 49.58 vs 36.68 % for TinyStereoNet, so the own census SGM is hurt most.
  Training and searching on the `-imperfect` versions, or a vertical-shift
  augmentation, was not tried.
- **Small training set, no pre-training, short schedule.** Both networks see
  22 pairs and nothing else (no Scene Flow, no KITTI). Published MC-CNN and
  StereoNet results come from much more data and longer training.
  TinyStereoNet's 3,000-step schedule is short: 2,682 steps fit in the
  30-minute budget of the committed run, with the learning rate already at 3 %
  of its peak, and the network underfits its training scenes (see above).
  Longer training, a finer cost volume or hierarchical refinement were not
  tried.
- **Searches hit range edges.** The census SGM optimum has P1 = 24, the top of
  the searched range, and the learned-cost SGM optimum sits at the edge for P2
  and tau and stopped after the maximum of three coordinate-descent rounds
  while still improving (4.63 to 4.61 % in the last round). A wider search
  might move both optima. The 4-path census SGM reuses the 8-path parameters
  instead of its own search.
- **One seed.** Each network was trained once (seed 0); the spread between
  seeds was not measured and comes on top of the test-set noise above.
- **Runtimes are indicative.** They come from a shared machine with other
  jobs running, a 3-thread cap for every library (OpenCV's MODE_HH uses only
  one of them), and the MC-CNN features and cost volume and all of
  TinyStereoNet on the Apple GPU. OpenCV is hand-optimised SIMD C++; the own
  SGM is plain numba, so the speed gap says little about the algorithms. Two
  evaluation runs of the same code about an hour apart differed by up to 1.7x
  (own 8-path SGM on Middlebury: 1.09 and 1.87 s/MP); the tables are from the
  later, busier run.
- **Hole filling shapes the "all" numbers.** All SGM-based methods are filled
  the same way (TinyStereoNet's output is dense without it), but they reject
  different pixels (OpenCV also through its uniqueness test and speckle
  filter), and a different filling rule (or scoring only valid pixels) would
  move the occluded-pixel results.
- **Grayscale only**, and a fixed disparity range per scene for the SGM-based
  methods (Middlebury calib files; 64 px for ETH3D, set from the train and
  val ground truth), not estimated from the images. A test scene with larger
  disparities than any train or val scene would be clipped; on the ETH3D test
  pairs this does not happen (largest 46.0 px).

## Data sources and licenses

- **Middlebury Stereo 2014** and **MiddEval3**, https://vision.middlebury.edu/stereo/data/scenes2014/
  and https://vision.middlebury.edu/stereo/submit3/. The authors grant
  permission to use and publish the images and disparity maps and ask for a
  citation: D. Scharstein, H. Hirschmueller, Y. Kitajima, G. Krathwohl, N. Nesic,
  X. Wang, P. Westling. *High-resolution stereo datasets with subpixel-accurate
  ground truth.* GCPR 2014. Older scenes in MiddEval3 (ArtL, Teddy):
  D. Scharstein, C. Pal, *Learning conditional random fields for stereo*, CVPR 2007;
  D. Scharstein, R. Szeliski, *High-accuracy stereo depth maps using structured light*, CVPR 2003.
- **ETH3D low-res two-view**, https://www.eth3d.net/datasets, CC BY-NC-SA 4.0.
  T. Schoeps, J. L. Schoenberger, S. Galliani, T. Sattler, K. Schindler,
  M. Pollefeys, A. Geiger. *A multi-view stereo benchmark with high-resolution
  images and multi-camera videos.* CVPR 2017.
- **KITTI Stereo 2015** (not included, see Quick start), https://www.cvlibs.net/datasets/kitti/,
  CC BY-NC-SA 3.0. M. Menze, A. Geiger. *Object scene flow for autonomous vehicles.* CVPR 2015.

Methods: D. Scharstein, R. Szeliski, *A taxonomy and evaluation of dense
two-frame stereo correspondence algorithms*, IJCV 2002. H. Hirschmueller,
*Stereo processing by semiglobal matching and mutual information*, TPAMI
2008. S. Birchfield, C. Tomasi, *A pixel dissimilarity measure that is
insensitive to image sampling*, TPAMI 1998. R. Zabih, J. Woodfill,
*Non-parametric local transforms for computing visual correspondence*, ECCV
1994. H. Hirschmueller, D. Scharstein, *Evaluation of stereo matching costs on
images with radiometric differences*, TPAMI 2009. J. Zbontar, Y. LeCun,
*Stereo matching by training a convolutional neural network to compare image
patches*, JMLR 2016. A. Kendall et al., *End-to-end learning of geometry and
context for deep stereo regression*, ICCV 2017. S. Khamis et al., *StereoNet:
guided hierarchical refinement for real-time edge-aware depth prediction*,
ECCV 2018. N. Mayer et al., *A large dataset to train convolutional networks
for disparity, optical flow, and scene flow estimation*, CVPR 2016.

## License

MIT, see `LICENSE`, for the code. No dataset is stored in this repository,
but the example figures in `docs/images` show images and ground truth from
Middlebury and ETH3D; those parts keep the dataset licenses above (ETH3D:
CC BY-NC-SA 4.0).
