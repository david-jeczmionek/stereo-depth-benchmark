# Validation in detail

What each test file checks. All of it except `tests/test_data.py` runs in CI
without any dataset (`pytest -q -m "not data"`). Back to the
[README](../README.md#validation).

## Metrics (`tests/test_metrics.py`)

- EPE, D1, bad-2.0, bad-1.0 and bad-0.5 against hand-computed arrays.
- A 4 px error at 100 px disparity is *not* a D1 outlier (it is below 5% of
  the true disparity).
- Exact thresholds: `> 2`, not `>= 2`; `> 0.5`, not `>= 0.5`.
- Masks, pixel-pooled counts and the per-disparity bins. Ground truth beyond
  the last bin edge is left out by the binning function, and the evaluation
  stops if the bins do not cover a pair.

## Evaluation loop (`tests/test_evaluate.py`)

Two stub pairs of different size with known per-column errors go through
`stereobench.evaluate.evaluate`:

- The `noc`, `all` and `inview` regions are different pixel sets and each
  metric equals a hand count.
- Pixel-pooled D1 equals the hand count over both images and differs from
  the image mean and from the bad-2.0 count.
- Runtime is milliseconds per megapixel, from a patched clock.
- The error-against-disparity file counts non-occluded pixels only.
- A method with a device is timed on its second call per pair; a CPU method
  is called once.
- Missing weight files stop the run before any result file is opened.
  `--allow-missing` skips the learned methods with a warning. Unknown method
  keys stop the run.
- A missing search result (`results/params/*.json`) needed by a wanted method
  stops the run, also with `--allow-missing`; only the files the wanted
  methods need are read.
- With weight files present all eight methods are built, and the learned ones
  return what the stored network returns (left and right not swapped).
- The census SGM, 4-path SGM and WTA rows (and MC-CNN + SGM) use the pipeline
  padded by `ndisp`, not the unpadded one.

## Census and SGM on synthetic data (`tests/test_sgm.py`)

- The census bit pattern of a 3 x 3 patch; no bits for equal grey values.
- Zero cost for identical images.
- The parabola sub-pixel step finds the vertex of a quadratic cost (2.3 and
  4.7 px) to 1e-5 px.
- Edge-aware P2: P2 / q across steps of at least tau, never below P1.
- The full 8-path aggregation with q = 4 against a direct implementation of
  the recursion.
- A shifted random texture is recovered within 0.5 px on more than 99% of
  pixels with 4 and 8 paths (more than 97% without aggregation).
- A two-plane scene: SGM recovers both planes and the left-right check
  rejects the occluded strip.
- The left-right check rounds to the nearest column and accepts a difference
  of exactly the threshold.
- The 3 x 3 median removes a single-pixel outlier; with `median = 0` it
  stays.
- Background filling rules, and an external cost volume plugged into the
  same SGM (a volume of the wrong width for the padding is rejected).
- Left padding by `ndisp`: the result equals the pipeline run on explicitly
  padded images, cropped before the background filling. On a 12 px shift it
  raises the share of correct pixels left of column 12 (whose match lies
  outside the right image) from below 30 % to above 50 %, and leaves the
  rest of the image unchanged.

## OpenCV SGBM (`tests/test_learned_and_opencv.py`)

- A known shift is recovered, including the left border that OpenCV leaves
  empty without padding.
- Right of the first `numDisparities` columns the output agrees with an
  unpadded OpenCV call (P1 = 8 bs², P2 = 32 bs², written literally) on more
  than 99.9% of pixels, in 8-path and 5-path mode, on a scene with a
  disparity step.
- A true disparity of 0 counts as valid (OpenCV marks rejected pixels with a
  negative value).
- The random and coordinate-descent search spaces only hold valid settings.

## MC-CNN (`tests/test_learned_and_opencv.py`)

- Unit-norm features.
- Cost equal to 1 - cosine against the right feature at x - d, at six single
  points and on one full row for every d from 1 to 7.
- The true shift of a textured pair is the cost minimum on most pixels even
  with random weights.
- `patch` equals the receptive field of the convolutions.
- Cost volume shape and invalid region; with left padding the features gain
  that many columns, equal to the unpadded ones away from the border.
- The patch sampler cuts out exactly the ground-truth match.

## TinyStereoNet (`tests/test_learned_and_opencv.py`, `tests/test_evaluate.py`)

- The 2D-convolution form of the 3 x 3 x 3 convolution equals PyTorch
  `Conv3d` with the same weights.
- With exact 1/8-resolution features (pixel unshuffle), an L1 cost and no
  refinement, the cost volume, soft-argmin and x8 scaling return a known
  16 px shift.
- Full-resolution output for image sizes that are not multiples of 8.
- The output depends on the weights (two seeds give different maps).
- The training loss ignores pixels without ground truth and pixels at or
  beyond the 192 px range.

## Parameter search (`tests/test_search.py`)

- `Search.best` returns the lowest-scoring setting.
- Coordinate descent reaches the optimum of a toy objective, does not move to
  a worse candidate, skips invalid candidates and stops after a round without
  gain.
- The OpenCV and census-SGM searches load only `trainval`, the learned-cost
  search only `val`; both training scripts load `train` and `val`. None loads
  `test`. The 4-path census SGM search starts from a 4-path grid and writes its
  own `params/sgm4.json`, which the evaluation uses (`tests/test_evaluate.py`).
- The refinement ranges extend past the optima of the earlier, narrower
  search, and no searched parameter of a committed optimum
  (`results/params/*.json`) sits on an end of its range, except at hard limits
  (block size 1, uniqueness, speckle window and speckle range 0, pre-filter cap
  127).
- Each committed search stopped after a round without gain, within the round
  limit: every valid one-parameter change of its optimum is in its CSV and
  none scores lower. Its best row matches the parameter file.

## Loaders and split (`tests/test_datasets.py`, `tests/test_prepare.py`)

- `mask0nocc.png` decoding (255 non-occluded, 128 occluded, 0 no ground
  truth, infinite disparities dropped) for Middlebury and ETH3D folders.
- The split of every dataset.
- None of the 13 Middlebury 2014 training and validation scenes is one of
  the 12 MiddEval3 test scenes, under any variant name.
- The quarter-resolution downsampling of a synthetic 2014 scene: calibration
  scaling of `ndisp`, `doffs`, focal length and principal point,
  block-median disparity (a block with exactly half its pixels valid is
  kept), and the occlusion mask (a left-right difference of exactly 1 px is
  non-occluded).
- The rectification report reads `dyavg` and `dymax` from the calib files.
- The ETH3D search-range rule (smallest multiple of 16 that contains the
  largest disparity) on edge cases.

## Download (`tests/test_download.py`)

- Every archive in the download list has a SHA-256 (file names are unique).
- With a fake server (no network): a download with the expected hash is
  kept and skipped on the next run; a mismatch stops without retrying and
  leaves neither the archive nor the `.part` file; a local copy of the right
  size but different content is downloaded again; `main` passes each archive
  its own hash.

## Paired statistics (`tests/test_stats.py`)

- Exact sign-test values and exact sign-flip permutation values, by pair and
  by cluster. Above 20 units the Monte Carlo p-value matches a closed-form
  binomial value, is reproducible and never 0.
- The `stats` step runs on a synthetic 200-pair KITTI table (the exact
  enumeration alone would fail there).
- A bootstrap interval that contains a known shift, and whose width matches
  1.96 standard errors on 100 values.
- Zero difference for identical inputs.
- The most influential pair, both means without it, and the leave-one-out
  range.
- A scene-level interval is written only from 10 scenes up; below that the
  per-scene mean differences are listed.
- A contrast whose method has no rows raises a warning.
- The split of a contrast into perfectly and imperfectly rectified pairs.

## Vertical-shift test (`tests/test_vshift.py`)

- Row shifts move the content by the stated amount and replicate the border.
- The blur-only control does not shift.
- Only the right image changes; the left image and ground truth are reused.
- The summary written to CSV reads back as numbers and renders as the
  markdown table used in `docs/RESULTS.md`.

## KITTI 2015 (`tests/test_io.py`)

- Decoding of known 16-bit PNG values (0 = no ground truth), a round trip,
  rejection of 8-bit files.
- Extraction and loading of a synthetic `data_scene_flow.zip`; an interrupted
  extraction (missing folder, missing file, truncated file) is repaired by a
  second run.
- A run of the two classical methods (OpenCV SGBM, census SGM) through the
  `make kitti` steps on that archive: evaluation, paired statistics and the
  two KITTI figures.

## Documentation (`tests/test_docs.py`)

- Every cell of the README headline table and of the two tables in
  `docs/RESULTS.md` equals `results/test_summary.json` rounded as printed, and
  the bold cell is the lowest of its column.
- A headline column is bold exactly when its lowest row is ahead of every
  other row with a paired interval that excludes zero.
- The vertical-shift table in `docs/RESULTS.md` is the one
  `stereobench.vshift` renders from `results/vshift_summary.csv`.
- The numbers in the README's "What the numbers say" and limitations and in
  the `docs/RESULTS.md` discussion are recomputed from `results/` (summaries,
  paired statistics, per-image metrics, error-by-disparity bins, searches,
  vertical-shift summary), together with the claims that rest on them: which
  intervals include zero, which method is lowest, "lower on all pairs".

## Data checks (`tests/test_data.py`, local only)

- Split sizes and no scene in two splits; nested masks.
- The train + val ground truth gives exactly `ETH3D_NDISP` = 64, and no test
  disparity is above 63 px.
- The downsampled 2014 ground truth fits the images better than the same
  ground truth shifted by +-1 px on 9 of the 10 training scenes. The test
  requires 8; Shopvac, whose two images differ strongly in exposure, is flat.
