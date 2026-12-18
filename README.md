# stereo-depth-benchmark

[![CI](https://github.com/david-jeczmionek/stereo-depth-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/david-jeczmionek/stereo-depth-benchmark/actions/workflows/ci.yml)

Dense stereo matching compared on open data: OpenCV StereoSGBM with a
parameter search, an own semi-global matching (census cost, 8-path
aggregation, subpixel fit, left-right check) in numpy/numba, the same SGM on a
matching cost learned by a small MC-CNN-style Siamese network, and a tiny
end-to-end cost-volume network. Both networks are trained from scratch on 22
image pairs. Everything is scored on 27 held-out pairs (the 15 MiddEval3
training pairs at quarter resolution and 12 ETH3D two-view pairs) that no
method or parameter choice has seen.

In short: on Middlebury the learned MC-CNN cost with SGM has the fewest
outliers (lower than census SGM on 13 of 15 pairs). On ETH3D census SGM has
the lowest error, ahead of both tuned OpenCV and MC-CNN + SGM, though 12 test
pairs from 3 locations are a small sample. The tiny end-to-end network is far
behind on Middlebury and does not fit its own training scenes either.

| method (test split) | Middlebury bad-2.0 noc | Middlebury D1 all | ETH3D bad-2.0 noc | ETH3D D1 all | EPE all, Middlebury / ETH3D (px) |
|---|---:|---:|---:|---:|---:|
| OpenCV SGBM (tuned) | 14.46 | 16.92 | 7.17 | 4.89 | 3.22 / 1.36 |
| Census SGM (8 paths) | 11.76 | 15.71 | **4.82** | 4.61 | 3.36 / 1.15 |
| MC-CNN + SGM | **8.95** | **13.09** | 9.12 | 7.74 | 2.93 / 1.35 |
| TinyStereoNet (end-to-end, undertrained: 2,682 of 3,000 steps) | 44.91 | 36.36 | 13.16 | 8.28 | 4.70 / 1.44 |

Percent of pixels, image-averaged; Middlebury errors are in quarter-resolution
pixels. TinyStereoNet's training stopped at 2,682 of the 3,000 steps of its
schedule (the time limit of the run that produced the committed weights), and
it underfits its own training scenes, so its row is a lower bound for this
architecture, not a finished result. A **bold** value is the lowest in its column and clearly ahead: against every
other method in the table, the paired 95 % bootstrap interval of the
difference excludes zero (`results/test_paired.csv`). The ETH3D D1 all and
the EPE columns have none. Raw numbers: `results/test_summary.json` and
`results/test_per_image.csv`; all eight methods and more metrics:
[docs/RESULTS.md](docs/RESULTS.md). Speed is not compared (see Limitations).
KITTI 2015 is supported (`make kitti`) but was not run, because its download
needs a registration.

![disparity maps and error maps, Middlebury](docs/images/examples_middlebury.png)

*Two Middlebury test pairs. Top: left image, ground truth and each method's
disparity on one colour scale. Bottom: occlusion mask and error classes for
every pixel with ground truth; panel titles give bad-2.0 on non-occluded / all
pixels. The orange streaks at the left border of the SGM maps of MotorcycleE
lie mostly on occluded ground truth whose match is outside the right image.*

![disparity maps and error maps, ETH3D](docs/images/examples_eth3d.png)

*Two ETH3D test pairs, same layout: `electro_3l` (left image almost black),
where OpenCV is far better than census SGM and MC-CNN + SGM, and `electro_3s`,
where census SGM is the best of the three.*

![metrics per method](docs/images/metrics_test.png)

*All eight compared methods on the three headline metrics, image-averaged.
More figures (error against disparity, training curves) are in
[docs/RESULTS.md](docs/RESULTS.md).*

## What the numbers say

Differences are paired per image; intervals are 95 % bootstrap intervals of
the mean difference, from `results/test_paired.csv` (`make stats`). The longer
discussion (exposure variants, large disparities, occlusions, the parameter
search) is in [docs/RESULTS.md](docs/RESULTS.md#discussion).

- **Aggregation does most of the work.** Census winner-takes-all is wrong on
  25.6 % (Middlebury) and 38.8 % (ETH3D) of non-occluded pixels, the same cost
  after 8-path SGM on 11.8 % and 4.8 %, lower on all 27 pairs.
- **The learned cost helps on Middlebury only.** MC-CNN + SGM has 8.9 % against
  11.8 % for census SGM, lower on 13 of 15 pairs (interval -4.7 to -1.1
  points; -4.7 to -1.0 resampling whole scenes), and is lower than tuned
  OpenCV (14.5 %) on 14 of 15. On ETH3D it is worse than census SGM on 11 of
  12 pairs (9.1 % against 4.8 %, interval +2.1 to +6.5).
- **On ETH3D census SGM is ahead of tuned OpenCV.** Census SGM has 4.8 %
  against 7.2 % and is lower on 9 of 12 pairs, and the interval of the gap
  excludes zero (+0.5 to +4.2), although OpenCV is far better on `electro_3l`
  (3.2 % against 7.4 %).
- **Census SGM is the most sensitive to vertical misalignment.** Shifting the
  right image of the three perfectly rectified Middlebury test pairs down by
  half a row raises its bad-2.0 by 10.1 points, against 5.3 for MC-CNN + SGM
  and 3.0 for OpenCV (`make vshift`). 12 of the 15 Middlebury test pairs are
  imperfectly rectified.
- **The end-to-end network is underfit.** It has 44.9 % bad-2.0 on Middlebury
  against 8.9-14.5 % for the SGM-based methods, and 33.6 % on its own 10
  Middlebury training pairs (census SGM 7.1 %, MC-CNN + SGM 5.9 %, both fitted
  on these scenes too; `results/train_summary.json`). It ran 2,682 steps of a
  3,000-step cosine schedule, so this run cannot say whether 22 training pairs
  are too few.
- **One parameter setting serves both datasets.** The OpenCV and census SGM
  searches minimise the mean error over 28 train+val pairs, 15 of them from
  ETH3D. Tuned OpenCV is
  better than its default on ETH3D (9.6 to 7.2 %, lower on 8 of 12 pairs) and
  slightly worse on Middlebury (13.55 to 14.46 %); neither interval excludes
  zero.

## Method

The pipelines follow the usual split into matching cost, aggregation,
disparity selection and refinement (Scharstein and Szeliski 2002):

- **OpenCV StereoSGBM** with a parameter search on the train and val scenes
  (209 settings, `results/search_sgbm.csv`);
- **census SGM**, own numpy/numba code: 7 x 9 census, 4 or 8 paths with
  edge-aware P2, subpixel fit, left-right check; the penalties are searched
  separately for 4 and 8 paths;
- **MC-CNN + SGM**, the same SGM on the cost of a Siamese network (five 3 x 3
  convolutions on 11 x 11 patches, 148k parameters);
- **TinyStereoNet**, a StereoNet-style cost-volume network with soft-argmin
  and residual refinement (271k parameters).

All methods see the same grayscale pair and the scene's disparity range
(Middlebury calib files; 64 px for ETH3D, set from the train and val ground
truth; TinyStereoNet always uses its 192 px training range). OpenCV and the
SGM-based methods get both images padded on the left by that range, so the
pixels whose match lies outside the right image are treated alike. Pixels a
method rejects are filled per row with the background neighbour, so every
method is scored on exactly the same pixels. All parameters and both networks
are fixed on train and val scenes only. Details:
[docs/METHOD.md](docs/METHOD.md).

## Data and split

| part | Middlebury | ETH3D two-view | pairs |
|---|---|---|---|
| train (fit networks; classical searches) | 10 Middlebury 2014 scenes that are not in MiddEval3, downsampled to quarter resolution | `delivery_area`, `playground` | 22 |
| val (pick checkpoints; all searches) | Bicycle1, Couch, Storage (2014, quarter res.) | `facade`, `forest` | 6 |
| test (never used for any choice) | all 15 MiddEval3 training pairs, quarter resolution (MiddEval3-Q) | `electro`, `terrace`, `terrains` | 27 |
| KITTI 2015 (if supplied) | | | 200 (cross-dataset, test only) |

The split is by scene: the MiddEval3 variants of one scene (Motorcycle and
MotorcycleE, Piano and PianoL, Playtable and PlaytableP) and all views of one
ETH3D location stay in one part. Ten of the twelve MiddEval3 training scenes
are Middlebury 2014 scenes, so only the 13 other 2014 scenes with public
ground truth are used for training and validation, downsampled by 4; no scene
appears in two parts (`tests/test_prepare.py`). How the quarter-resolution
ground truth is made and checked: [docs/METHOD.md](docs/METHOD.md).

## Validation

Unit tests check the metrics against hand-computed arrays, the evaluation loop
on stub pairs with known errors, census and SGM against direct
implementations, the learned methods, the loaders and the scene-level split,
the paired statistics, the KITTI path on a synthetic archive, and that the
tables in this README and in `docs/RESULTS.md` match
`results/test_summary.json`. Data checks (local only) cover the split and the
downsampled ground truth. CI runs ruff and every test except the data checks
on `ubuntu-latest` with Python 3.11, the locked versions and CPU-only PyTorch. What each test file
checks: [docs/VALIDATION.md](docs/VALIDATION.md).

## Quick start

Prerequisites: Python 3.11 or newer (the lock file was made with 3.11.13), `make`,
`git`, about 3 GB of free disk (1.4 GB data, 0.9 GB virtual environment). Tested on macOS
arm64 (Apple M3 Pro) and, for the unit tests, on Ubuntu in CI. No GPU needed to
reproduce the tables (the trained networks are committed); training uses CUDA or
Apple MPS if present, else the CPU, where it takes many hours. No credentials,
no Docker. Set `PYTHON=/path/to/python3.11` if `python3.11` is not on your PATH.

```bash
git clone https://github.com/david-jeczmionek/stereo-depth-benchmark.git
cd stereo-depth-benchmark
make venv        # creates .venv, installs requirements-lock.txt (about 1 min)
make test        # unit tests; the 5 data tests are skipped until the data is present
make lint        # ruff check and ruff format --check
make data        # downloads about 1.3 GB (SHA-256 checked), unpacks, splits
make eval train-fit vshift stats figures   # every table and figure, no training
```

`make all` repeats everything from the raw download, including the parameter
searches and both trainings (a few hours on the Apple M3 Pro). Data goes to
`~/data/stereo-depth-benchmark` (change with `DATA=/path`; `make test` passes it on
as `STEREO_DATA`). Reruns overwrite `results/` and `docs/images/`: the accuracy numbers
reproduce exactly on the same machine type, the runtimes change with the machine
and its load. `git checkout results docs/images` restores the committed files.

### Reproducing the results

Approximate wall times, single observations with 3 threads on a shared Apple M3
Pro (`THREADS=3`, the default); they grow with the load on the machine. The
download and training rows are from the run that produced the committed results
(`results/*_train.json` hold the training times).

| result | command | time | needs |
|---|---|---|---|
| headline table, Middlebury and ETH3D columns (`results/test_summary.json`) | `make eval` | a few minutes of CPU time; the wall time depends on how busy the GPU is (it runs MC-CNN and TinyStereoNet) | data (1.3 GB), committed weights |
| paired intervals, "lower on k of n" (`results/test_paired.csv`) | `make stats` | 8 s | `make eval` |
| fit on training scenes (`results/train_summary.json`) | `make train-fit` | 1 min | data |
| vertical-shift test (`results/vshift_*.csv`) | `make vshift` | 14 s | data |
| all figures in `docs/images/` | `make figures` | about 5 min | `make eval` |
| download, unpack, split | `make data` | about 10 min | 1.3 GB download |
| parameter searches (SGBM, census SGM with 8 and 4 paths, MC-CNN + SGM) | `make search`, then the search line of `make train` | 209, 104, 108 and 148 settings (`results/search_*.csv`); not timed under a normal load, the census SGM searches take longest | data |
| retraining MC-CNN and TinyStereoNet | `make train` | 25 and 30 min on the GPU; many hours on CPU | data |
| KITTI 2015 (not run) | `make kitti` | not measured | manual registration download |

The committed weights have these SHA-256 sums (`shasum -a 256 weights/*.pt`):

```text
3c045cc3b5d395873a7d88f6b75f436f907a72804917269e72438bad634c8aa1  weights/mccnn.pt
c4cf3436f0a507f3760c9e3aa441a299535d2f1e9d151928c3e71996cf2f7e59  weights/tinynet.pt
```

Environment, device and KITTI details are in [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Repository layout

```text
stereobench/
  download.py   prepare.py   datasets.py   io.py      data: fetch, unpack, downsample, load, split
  sgm.py        sgbm.py                                classical: own SGM, OpenCV wrapper
  mccnn.py      tinynet.py                             learned: matching cost, end-to-end network
  search.py     evaluate.py  metrics.py   stats.py     parameter search, scoring, paired comparisons
  figures.py    methods.py   runtime.py   vshift.py    plots, method registry, timing, vertical-shift test
tests/          unit tests (CI) and data tests (local)
results/        raw outputs: searches, training logs, per-image metrics, summaries, paired statistics
weights/        the two trained networks (1.7 MB, SHA-256 in Quick start)
docs/           METHOD.md, RESULTS.md, VALIDATION.md, REPRODUCING.md; images/ holds the figures
Makefile        make help / make venv / make all / make kitti / make test / make lint
requirements.txt / requirements-lock.txt   lower bounds / exact versions of the results run
```

## Limitations

- **No KITTI numbers.** The KITTI 2015 path is tested on a synthetic archive
  only.
- **Quarter resolution for Middlebury.** bad-2.0 here is bad-8.0 at full
  size, so the numbers are not comparable with leaderboard results.
  MiddEval3's own default threshold (2 px at full resolution, 0.5 px here) is
  not reported; D1, a KITTI metric, is used on every dataset so that they share
  one outlier rate.
- **Small test set.** 15 Middlebury pairs from 12 scenes and 12 ETH3D pairs
  from 3 locations (6 from `electro`). Paired intervals between the SGM-based
  methods have half-widths of about 0.4-3.2 points on Middlebury and 1.3-2.4 on
  ETH3D, and the ETH3D ones are optimistic because pairs from one location are
  correlated. Clearly resolved are the gain from aggregation, MC-CNN + SGM
  ahead of census SGM and OpenCV on Middlebury, census SGM ahead of OpenCV and
  MC-CNN + SGM on ETH3D, and TinyStereoNet's gap on Middlebury and in bad-1.0
  on ETH3D.
- **Rectification mismatch.** Training and searches use the perfectly
  rectified 2014 scenes; 12 of the 15 Middlebury test pairs are imperfectly
  rectified (`results/middeval3_rectification.json`). On Playtable against
  PlaytableP, census SGM has 20.47 against 8.41 % bad-2.0 noc; all four
  methods and the vertical-shift test are in
  [docs/RESULTS.md](docs/RESULTS.md#rectification-and-search-ranges).
- **Small training set, short schedule, one seed.** Both networks see 22 pairs
  and no pre-training (published MC-CNN and StereoNet results use far more
  data and longer training), TinyStereoNet underfits its training scenes, and
  each network was trained once (seed 0).
- **One parameter setting for both datasets.** Every searched optimum lies
  inside its range, but the objective averages over Middlebury and ETH3D
  scenes. Widening the ranges lowered that objective for OpenCV and census
  SGM; on the test split their ETH3D error fell and their Middlebury error
  rose ([docs/RESULTS.md](docs/RESULTS.md#rectification-and-search-ranges)).
  Per-dataset parameters were not tried.
- **The SGM searches predate the left padding.** The census SGM and MC-CNN +
  SGM penalties were searched before both images were padded on the left
  like OpenCV's; the searches were not repeated, so a rerun can select
  different values.
- **Speed is not compared.** `results/test_summary.json` records the median
  ms per megapixel of one run on a shared Apple M3 Pro under a 3-thread cap,
  with OpenCV's MODE_HH on a single thread and the networks on the GPU. It was
  not repeated under controlled load, so it is no basis for a speed ranking.
- **Hole filling shapes the "all" numbers.** The SGM-based methods reject
  different pixels before the same filling; another rule, or scoring valid
  pixels only, would move the occluded-pixel results.
- **Grayscale only, fixed disparity range per scene.** A test scene with
  larger disparities than any train or val scene would be clipped; on the
  ETH3D test pairs this does not happen (largest 46.0 px).

## Data sources and licences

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

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)). That licence covers the
code; it does not set the terms of the datasets or of files derived from them.

No dataset is stored in this repository, but two kinds of files come from
dataset content:

- **Figures.** The example figures in `docs/images` show images and ground
  truth from Middlebury and ETH3D.
- **Weights.** `weights/mccnn.pt` and `weights/tinynet.pt` were trained on the
  train scenes and selected on the val scenes of the split above: Middlebury
  2014 images and ground truth (for MC-CNN also the `im1E` / `im1L` variants)
  and the ETH3D two-view pairs of `delivery_area`, `playground`, `facade` and
  `forest`. They are derived from that data.

The ETH3D website states that its data is licensed under CC BY-NC-SA 4.0
(Creative Commons Attribution-NonCommercial-ShareAlike). The Middlebury stereo
pages grant permission to use and publish their images and disparity maps and
ask for a citation of the papers listed above. How those terms apply to the
weights and figures is not assessed here; read them before reusing either,
especially for commercial use.
