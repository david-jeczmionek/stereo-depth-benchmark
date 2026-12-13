# stereo-depth-benchmark

Dense stereo matching built from scratch and compared on open data: OpenCV
StereoSGBM with a parameter search, my own semi-global matching (census cost,
8-path aggregation, subpixel, left-right check) in numpy/numba, the same SGM
on a matching cost learned by a small MC-CNN-style Siamese network, and a tiny
end-to-end cost-volume network. Both networks are trained from scratch on 22
image pairs in under an hour on a laptop GPU. Everything is scored on 27
held-out pairs (all 15 MiddEval3 training pairs at quarter resolution and
12 ETH3D two-view pairs) that no method or parameter choice has seen.

| method (test split) | Middlebury bad-2.0 noc | Middlebury D1 all | ETH3D bad-2.0 noc | ETH3D D1 all | EPE all, Mb / ETH3D (px) | runtime (ms / MP) |
|---|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM, tuned | 13.49 | 16.27 | **8.09** | **6.08** | 3.08 / 1.99 | 385 |
| Own census SGM, 8 paths | 11.19 | 16.68 | 8.87 | 7.90 | 3.86 / 1.54 | 1415 |
| MC-CNN cost + own SGM | **9.49** | **15.08** | 9.46 | 8.70 | 3.70 / 1.54 | 2797 |
| TinyStereoNet (end-to-end) | 44.91 | 36.36 | 13.16 | 8.28 | 4.70 / 1.44 | 587 |

Percentages of pixels, image-averaged; Middlebury errors are in
quarter-resolution pixels. Runtime is the median over the 27 test pairs with
3 CPU threads (MC-CNN features and TinyStereoNet on the Apple M3 Pro GPU). Raw
numbers: `results/test_summary.json`, `results/test_per_image.csv`. KITTI 2015
is supported (`make kitti`) but was not run, because its download needs a
registration.

![disparity maps and error maps, Middlebury](docs/images/examples_middlebury.png)

![disparity maps and error maps, ETH3D](docs/images/examples_eth3d.png)

![metrics per method](docs/images/metrics_test.png)

![bad-2.0 against ground-truth disparity](docs/images/error_vs_disparity.png)

![training curves](docs/images/training_curves.png)

## What the numbers say

- **Aggregation does most of the work.** Census with winner-takes-all is
  wrong on 25.6 % (Middlebury) and 38.8 % (ETH3D) of non-occluded pixels;
  the same cost after 8-path SGM on 11.2 % and 8.9 %. Going from 4 to 8 paths
  matters more on ETH3D (11.5 to 8.9 %) than on Middlebury (11.6 to 11.2 %).
- **The learned cost helps on Middlebury.** Its plain WTA error is 14.4 %
  against 25.6 % for census, and after the same SGM it is 9.5 % against
  11.2 %, lower on 13 of the 15 pairs. It also copes with the exposure and
  lighting variants: MotorcycleE 3.4 % (census SGM 3.9 %, OpenCV 6.2 %),
  PianoL 17.5 % (21.9 %, 34.3 %). Pixel-pooled D1 on non-occluded pixels
  (KITTI devkit style) gives the same order: 7.55 / 9.26 / 11.35 % for
  MC-CNN, census SGM, OpenCV.
- **It does not help on ETH3D.** There the order flips: tuned OpenCV SGBM
  has the fewest outliers (8.1 %), then census SGM (8.9 %) and MC-CNN (9.5 %).
  The network saw only two ETH3D locations in training, and the worst cases
  are very dark or low-texture pairs: on `electro_3l` (left image almost black)
  OpenCV is at 2.8 % while census SGM and MC-CNN reach 20.6 % and 17.7 %.
  OpenCV's lower outlier rate comes with a higher EPE (1.99 vs 1.54 px on all
  pixels), so when it is wrong it is wrong by more.
- **Large disparities.** Between 80 and 140 px (quarter resolution; only
  Vintage and Jadeplant reach them) OpenCV's bad-2.0 is 19-47 % per 10 px bin,
  own SGM 10-32 % and MC-CNN 14-24 %. These bins hold 4 % of the non-occluded
  pixels, so they move the averages only a little.
- **Occlusions and the left border.** On all pixels (occluded included)
  the gap shrinks and OpenCV has the lowest Middlebury EPE (3.08 px against
  3.70-3.86 for the SGM variants). The error maps show why: own SGM leaves a
  strip of wrong values at the left image border, where the true match lies
  outside the right image, while OpenCV with left padding fills it more
  plausibly.
- **Parameter search.** The OpenCV-sample-like setting (block 5, P1 = 8 bs²,
  P2 = 32 bs²) was the best of 64 random settings; coordinate descent then
  found block 3, P2 = 48 bs², uniqueness 15, speckle window 200 (6.75 % vs
  7.34 % on train+val). On the test split this helps ETH3D (9.6 to 8.1 %) and
  hardly changes Middlebury (13.55 to 13.49 %).
- **The end-to-end network is the weakest, mainly on Middlebury.** After
  30 minutes (2,682 steps) on 22 pairs its best validation bad-2.0 is 27.7 %
  (the last step, which is the kept checkpoint). On the test split it has
  44.9 % bad-2.0 on Middlebury (9.5-13.6 % for the SGM variants) and is wrong
  on 73-100 % of the pixels in every 10 px bin above 80 px. On ETH3D, with
  small disparities, it is closer: few gross errors (D1 all 8.3 %, between
  census SGM at 7.9 % and MC-CNN at 8.7 %) and the lowest EPE on all pixels
  (1.44 px), but imprecise maps, with 33.1 % of non-occluded pixels off by
  more than 1 px against 15-20 % for the SGM variants. With 22 training
  pairs the learned *matching cost* pays off and the learned full pipeline
  does not; the usual remedy, synthetic pre-training (Scene Flow), was not
  part of this study.
- **Speed.** OpenCV is about 3.7x faster than own SGM (0.39 vs 1.42 s per
  megapixel, same 3 threads), which is expected from hand-written SIMD
  against plain numba. The learned cost adds about 1.4 s/MP on top of SGM.

### Full test results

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

`all_test` in `results/test_summary.json` pools both datasets.


## Method

All methods see the same grayscale image pair. The matching-cost methods
search the scene's disparity range (`ndisp` from the Middlebury calib files,
64 for ETH3D, 192 for KITTI). The ETH3D calib files set `ndisp` to the image
width (700-940 px), so the range is derived from the ground truth of the ETH3D
train and val pairs only: their largest disparity is 61.3 px (`forest_1s`,
val), and 64 is the next multiple of 16 (OpenCV needs that step, and the own
SGM then searches the same 0-63 px). The ETH3D test pairs reach at most 46.0
px (`terrains_2s`), so none of their 2.86 million ground-truth pixels lies
outside the range (`results/eth3d_disparity_range.json`, written by
`python -m stereobench.datasets`). TinyStereoNet always uses the 192 px range it was
trained with (see below), which covers every test ground-truth disparity (the
largest is 161 px, in Vintage). All return a dense map: pixels that the SGM
pipelines reject in their left-right check are filled per row with the smaller
(background) neighbour, the rule of the KITTI devkit. So every method is
scored on exactly the same pixels.

**OpenCV StereoSGBM** (`stereobench/sgbm.py`). OpenCV 5.1 `StereoSGBM`. Both
images are padded on the left by `numDisparities` columns before matching and
the result is cropped again; without this OpenCV leaves the leftmost
`numDisparities` columns empty. Parameters come from a search on the train
and val scenes only (`stereobench/search.py`, all 112 evaluated settings in
`results/search_sgbm.csv`): 64 random settings from a grid over block size,
P1/P2, uniqueness ratio, speckle window, pre-filter cap, `disp12MaxDiff` and
mode (5-path, 8-path, 3-way), then coordinate descent from the best one (one
parameter at a time over a wider range, until a full round brings nothing).
The objective is the mean bad-2.0 on non-occluded pixels over the 28 train+val
pairs.

**Own SGM** (`stereobench/sgm.py`, numpy + numba, under 400 lines). Census
transform over a 7 x 9 window (62 bits), Hamming distance as the matching cost,
aggregation along 4 or 8 scanline paths with penalties P1 / P2 where P2 is
divided by `q` across intensity steps of at least `tau` grey levels,
winner-takes-all with a parabola fit for subpixel disparity, the right-view
disparity read from the same aggregated volume along `x - d` (Hirschmueller
2008, no second aggregation), 3 x 3 median filter, left-right check with a
1 px threshold, background filling. P1, P2, q and tau are searched the same way
(coarse grid, then coordinate descent; `results/search_sgm.csv`).

**Learned matching cost, MC-CNN-fast** (`stereobench/mccnn.py`). A Siamese
network of five 3 x 3 convolutions with 64 channels (148k parameters) maps an
11 x 11 patch to a unit vector; the cost is `1 - cosine`. Trained from scratch
on triplets from the training scenes only: the reference pixel, the
ground-truth match (+-0.5 px) and a negative 1.5 to 8 px away, hinge loss with
margin 0.2, Adam, batch 512, 40k iterations, random gain/offset per patch, and
a 25 % chance of using the exposure- or lighting-changed right image (`im1E`,
`im1L`) of the Middlebury 2014 scenes. The checkpoint with the lowest
validation bad-2.0 of plain WTA is kept. At test time the network runs once
over each full image and the cost volume goes into the same SGM as the census
cost, with its own P1 / P2 searched on the validation scenes only (the
network has seen the training scenes, so their cost is optimistic).

**Tiny end-to-end network** (`stereobench/tinynet.py`, StereoNet-style, 271k
parameters). Feature tower to 1/8 resolution, difference cost volume over 24
levels (0-184 px), four 3 x 3 x 3 convolutions with batch norm and a fifth
down to one cost channel (each implemented exactly as three 2D convolutions,
checked against `Conv3d` in the tests, because PyTorch `Conv3d` training was
much slower on Apple MPS in a quick trial), soft-argmin, bilinear upsampling
and a dilated residual refinement guided by the left image. Smooth-L1 loss on
ground-truth pixels below 192 px, 256 x 512 crops, batch 4, photometric
jitter, the `im1E` / `im1L` variants and vertical flips, same train / val
split. Adam with learning rate 1e-3, warm-up and cosine decay planned over
3,000 steps, seed 0, stopped after 30 minutes; every 250 steps and at the end
the network is scored on the validation scenes with the same inference as at
test time, and the checkpoint with the lowest validation bad-2.0 is kept. At
test time the network runs with the same 192 px range on every scene: its 3D
convolutions zero-pad the disparity axis and the refinement input is the
coarse disparity divided by that range, so a per-scene range would give it
inputs it never saw in training.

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

**Disparity to depth.** For a rectified pair, depth is `Z = f * B / (d + doffs)`
with focal length `f` in pixels, baseline `B` and `doffs` the x-offset of the
two principal points (Middlebury calib files give it; it is 0 for KITTI and
ETH3D). Depth error grows with the square of depth: `dZ ~ Z^2 / (f * B) * dd`.
On KITTI (`f` about 721 px, `B` 0.54 m, so `f * B` is about 389 px m) a
disparity 1 px too small puts a point at 20 m about 1.1 m too far, and a point
at 40 m about 4.6 m too far.
`stereobench.metrics.disparity_to_depth` implements the conversion.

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
as a test pair. The 2014 scenes only exist at full resolution;
`stereobench/prepare.py` downsamples them by 4 (area-averaged images, block
median of the ground truth, occlusion mask from a left-right check of the two
full-resolution ground-truth maps). A data test checks that this ground truth
is not shifted: warping the right image with it fits better than with the
ground truth moved by +-1 px on 9 of 10 scenes.

## Validation

- **Metrics against hand-computed arrays** (`tests/test_metrics.py`): EPE,
  D1 (including a 4 px error at 100 px disparity that is *not* a D1 outlier),
  bad-2.0 / bad-1.0, exact thresholds (`> 2`, not `>= 2`), masks, pooled
  counts, disparity-to-depth.
- **Census and SGM on synthetic data** (`tests/test_sgm.py`): the census bit
  pattern of a 3 x 3 patch, zero cost for identical images, a shifted random
  texture recovered within 0.5 px on > 99 % of pixels with 4 and 8 paths
  (> 97 % with WTA alone), a two-plane scene where SGM recovers both planes
  and the left-right check rejects the occluded strip, background filling
  rules, and an external cost volume plugged into the same SGM.
- **OpenCV SGBM** recovers a known shift including the left border that
  OpenCV leaves empty without padding.
- **MC-CNN**: unit-norm features, cost volume shape and invalid region, and
  the patch sampler cutting out exactly the ground-truth match.
- **TinyStereoNet**: the 2D-convolution form of the 3 x 3 x 3 convolution
  equals PyTorch `Conv3d` with the same weights; full-resolution output for
  image sizes that are not multiples of 8.
- **Split**: none of the 13 Middlebury 2014 training/validation scenes is one
  of the 12 MiddEval3 test scenes (runs in CI, no data needed).
- **KITTI 2015**: decoding of known 16-bit PNG values (0 = no ground truth),
  a round trip, rejection of 8-bit files, extraction and loading of a synthetic
  `data_scene_flow.zip`, and a run of the whole `kitti` evaluation on it.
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
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
make all          # download (~1.3 GB) -> prepare -> search -> train -> evaluate -> figures
make test         # unit tests (the data tests run only if the data is present)
```

`make all` writes data to `~/data/stereo-depth-benchmark` (change with
`make all DATA=/path`; `make test` passes it on as `STEREO_DATA`, which is what a
plain `pytest` run reads). `requirements-lock.txt` pins every package to the
version in the environment that produced the committed results (Python 3.11.13
on macOS arm64; among them numpy 2.4.6, numba 0.68.1, OpenCV 5.1.0 and PyTorch
2.15.0). `requirements.txt` only has lower bounds; CI installs it with
CPU-only PyTorch. On a shared Apple M3 Pro (3 CPU threads plus the GPU) the
steps took: download about 10 min, OpenCV search 8 min, census-SGM search 25
min, MC-CNN training 25 min, its SGM search 12 min, TinyStereoNet training 30
min (fixed budget), evaluation a few minutes. Without Apple MPS the networks
train on the CPU and are much slower.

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
  search.py     evaluate.py  metrics.py   figures.py   parameter search, scoring, plots
  methods.py    runtime.py                             method registry, thread limits and timing
tests/          unit tests (CI) and data tests (local)
results/        raw outputs: searches, training logs, per-image metrics, summaries
docs/images/    figures in this README
Makefile        make all / make kitti / make test
requirements.txt / requirements-lock.txt   lower bounds / exact versions of the results run
```

## Limitations

- **No KITTI numbers.** The KITTI 2015 path is implemented and tested on a
  synthetic archive only. Nothing in this README is a KITTI result.
- **Quarter resolution for Middlebury.** All Middlebury errors are in
  quarter-resolution pixels (bad-2.0 here is bad-8.0 at full size), so they
  are not comparable with full- or half-resolution leaderboard numbers.
- **Small training set, no pre-training.** Both networks see 22 pairs and
  nothing else (no Scene Flow, no KITTI). Published MC-CNN and StereoNet
  results come from much more data and longer training; TinyStereoNet in
  particular was stopped by a 30-minute budget before its learning-rate
  schedule finished. The budget is wall-clock time, so the number of steps
  it reaches (2,682 here) depends on how busy the machine is.
- **Searches hit range edges.** The census SGM optimum has P1 = 24, the top of
  the searched range, and the learned-cost SGM optimum sits at the edge for P2
  and tau and stopped after the maximum of three coordinate-descent rounds
  while still improving (4.63 to 4.61 % in the last round). A wider search
  might move both optima.
- **One seed.** Each network was trained once (seed 0); the spread between
  seeds was not measured, so differences of a few tenths of a percent are not
  meaningful.
- **Runtimes are indicative.** They come from a shared machine with other
  jobs running, 3 CPU threads for everything, and the MC-CNN features and cost
  volume and all of TinyStereoNet on the Apple GPU. OpenCV is hand-optimised
  SIMD C++; the own SGM is plain numba, so the speed gap says little about
  the algorithms. Two evaluation runs of the same code about an hour apart
  differed by up to 1.7x (own 8-path SGM on Middlebury: 1.09 and 1.87 s/MP);
  the tables are from the later, busier run.
- **Hole filling shapes the "all" numbers.** All SGM-based methods are filled
  the same way (TinyStereoNet's output is dense without it), but a different
  filling rule (or scoring only valid pixels) would move the occluded-pixel
  results.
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

Methods: H. Hirschmueller, *Stereo processing by semiglobal matching and mutual
information*, TPAMI 2008. R. Zabih, J. Woodfill, *Non-parametric local
transforms for computing visual correspondence*, ECCV 1994. J. Zbontar,
Y. LeCun, *Stereo matching by training a convolutional neural network to
compare image patches*, JMLR 2016. S. Khamis et al., *StereoNet: guided
hierarchical refinement for real-time edge-aware depth prediction*, ECCV 2018.

## License

MIT, see `LICENSE`. The datasets keep their own licenses (above); none of
them is stored in this repository.
