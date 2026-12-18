# Method in detail

Back to the [README](../README.md#method).

**Disparity range and filling.** The matching-cost methods search the scene's
disparity range (`ndisp` from the Middlebury calib files, 64 for ETH3D, 192
for KITTI). OpenCV needs the range in steps of 16 and rounds it up, so on the
12 Middlebury test pairs whose `ndisp` is not a multiple of 16 it searches up
to 15 more disparities than the own SGM; on ETH3D and KITTI the ranges are
identical. The ETH3D calib files set `ndisp` to the image width (707-942 px),
so the range is derived from the ground truth of the ETH3D train and val pairs
only: their largest disparity is 61.3 px (`forest_1s`, val), and 64 is the
next multiple of 16. The ETH3D test pairs reach at most 46.0 px
(`terrains_2s`), so none of their 2.86 million ground-truth pixels lies
outside the range (`results/eth3d_disparity_range.json`, written by `make
data`, i.e. `python -m stereobench.datasets --data <data dir>`). TinyStereoNet
always uses the 192 px range it was trained with (see TinyStereoNet below),
which covers every test ground-truth disparity (the largest is 161 px, in
Vintage). All return a dense map: pixels that a method rejects (own SGM: its
left-right check; OpenCV: its uniqueness test, speckle filter and left-right
check) are filled per row with the smaller (background) neighbour, the per-row
part of the KITTI devkit's background interpolation (a row with no valid pixel
at all is set to 0, where the devkit would extrapolate vertically). So every
method is scored on exactly the same pixels.

**Data split.** The split is by scene: the MiddEval3 variants of one scene
(Motorcycle and MotorcycleE, Piano and PianoL, Playtable and PlaytableP) and
all views of one ETH3D location (for example `delivery_area_1l` ... `_3s`)
stay in one part. Ten of the twelve MiddEval3 training scenes are themselves
Middlebury 2014 scenes (all but ArtL and Teddy), so only the 13 other 2014
scenes with public ground truth are downloaded (`-perfect` versions) and used
for training and validation; no scene appears in both, under any variant name
(checked in `tests/test_prepare.py`). This keeps every MiddEval3 training pair
available as a test pair. The training scenes are perfectly rectified, while
12 of the 15 MiddEval3 test pairs (all but ArtL, Teddy and PlaytableP) have
imperfect rectification (see
[RESULTS.md](RESULTS.md#rectification-and-search-ranges)). The 2014 scenes
only exist at full resolution; `stereobench/prepare.py` downsamples them by 4
(area-averaged images, block median of the ground truth, occlusion mask from a
left-right check of the two full-resolution ground-truth maps). A data test
checks that this ground truth is not shifted: warping the right image with it
fits better than with the ground truth moved by +-1 px on 9 of 10 scenes.

**OpenCV StereoSGBM** (`stereobench/sgbm.py`). OpenCV 5.1 `StereoSGBM`
(Birchfield-Tomasi pixel cost after an x-derivative prefilter, summed over a
block, then SGM over 5 paths in `sgbm` mode, 8 paths in `hh` mode, or the
parallel `3way` variant). Both images are padded on the left
by `numDisparities` columns before matching and the result is cropped again;
without this OpenCV leaves the leftmost `numDisparities` columns empty.
Parameters come from a search on the train and val scenes only
(`stereobench/search.py`, all 209 evaluated settings in
`results/search_sgbm.csv`): 64 random settings from a grid over block size,
P1/P2, uniqueness ratio, speckle window, pre-filter cap, `disp12MaxDiff` and
mode (5-path, 8-path, 3-way), then coordinate descent from the best one (one
parameter at a time over a wider range that also covers the speckle range, at
most six rounds, stopping early when a round brings nothing). The pre-filter
cap stops at 127: OpenCV clips the prefiltered intensities to 0..2 x cap and
stores them in 8 bits. The objective is the mean bad-2.0 on
non-occluded pixels over the 28 train+val pairs.

**Own SGM** (`stereobench/sgm.py`, numpy + numba, under 400 lines). Census
transform over a 7 x 9 window (62 bits), Hamming distance as the matching cost,
aggregation along 4 or 8 scanline paths with penalties P1 / P2 where P2 is
divided by `q` across intensity steps of at least `tau` grey levels,
winner-takes-all with a parabola fit for subpixel disparity, the right-view
disparity read from the same aggregated volume along `x - d` (Hirschmueller
2008, no second aggregation), 3 x 3 median filter, left-right check with a
1 px threshold, background filling. As for OpenCV, both images are padded on
the left by `ndisp` copies of their first column: the cost volume, aggregation,
WTA, median and left-right check run on the padded width, and the maps are
cropped before the filling. Without it, a pixel whose true match lies left of
the right image could only take a disparity up to its column and often passed
the left-right check with it. P1, P2, q and tau are searched the same way
(coarse grid, then coordinate descent), separately for 8 paths
(`results/search_sgm.csv`) and 4 paths (`results/search_sgm4.csv`); these
searches, and the one for MC-CNN + SGM, ran before the left padding was added
and were not repeated (see
[RESULTS.md](RESULTS.md#rectification-and-search-ranges)). The "WTA"
rows run this pipeline with `paths = 0` and the 8-path parameters: only the
aggregation is skipped.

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
volume (of the images padded on the left by `ndisp`, as above) goes into the
same SGM as the census cost, with its own P1 / P2 searched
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
PlaytableP resampled with their base scene), win counts, an exact sign test, a sign-flip permutation test over pairs and
over scenes (exact up to 20 units, a seeded Monte Carlo estimate from 100,000
patterns above that, as for the 200 KITTI pairs), and the pair whose removal
changes the difference most, with both means without it. ETH3D has only 3 test
locations, too few for a scene-level bootstrap, so its intervals treat the 12
pairs as independent and are optimistic.
