# Reproducing the results: details

## Environment

`requirements-lock.txt` pins every package to the version in the environment that
produced the committed results (Python 3.11.13 on macOS arm64; among them numpy
2.4.6, numba 0.68.1, OpenCV 5.1.0 and PyTorch 2.15.0). The lock is exact for
macOS arm64 only: on Linux, PyTorch from PyPI also pulls CUDA packages that are
not pinned, so for a CPU-only install run
`make venv TORCH_INDEX=https://download.pytorch.org/whl/cpu`, or
`.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
before the lock file. CI installs the same versions on Ubuntu: torch from the CPU
index and everything else from `requirements.txt`, both constrained by
`requirements-lock.txt` (`pip install -c requirements-lock.txt ...`).

## Weights

`make eval` stops with an error if a weight file is missing; `--allow-missing`
on `python -m stereobench.evaluate` scores the classical methods only. It also
stops if a searched parameter file in `results/params/` is missing; there is no
fallback to default parameters.

## Training

The networks train on CUDA if it is available, else on Apple MPS, else on the
CPU. Training length is a fixed number of steps (MC-CNN 40,000; TinyStereoNet
2,682 of a 3,000-step schedule), so the schedule is the same on any hardware;
numbers from another device are not guaranteed to be bit-identical.
`--time-limit-min` adds an optional wall-clock cap; if it stops a run early, the
script warns and records `stopped_by_time_limit` in `results/*_train.json`.

The committed `results/mccnn_train.json` and `results/tinynet_train.json` (and
the weights) come from an earlier version of the training scripts, which had a
default wall-clock limit (40 min for MC-CNN, 30 min for TinyStereoNet) and did
not yet write `planned_iters`, `max_steps` or `stopped_by_time_limit`. In that
run MC-CNN finished all 40,000 steps in 24.9 minutes, and TinyStereoNet was
stopped by its 30-minute limit after 2,682 steps of the 3,000-step schedule.
`make train` reproduces that length without a time limit (`--max-steps 2682`),
so a retrained network follows the same schedule.

Step times on a shared Apple M3 Pro (3 CPU threads plus the GPU): download about
10 min, MC-CNN training 25 min, TinyStereoNet training 30 min. The parameter
searches of the committed results ran on a heavily loaded machine and were not
timed; they score 209 (OpenCV), 104 (census SGM, 8 paths), 108 (4 paths) and
148 (MC-CNN + SGM) settings, and the two census-SGM searches take longest. A `make data` that was
interrupted is repaired by running it again (archives are checked member by
member). Every archive is also checked against the SHA-256 of the copy the
committed results were computed from (`SHA256` in `stereobench/download.py`);
a mismatch stops the download with an error.

## KITTI 2015

The data sits behind a registration form on cvlibs.net, so it is not downloaded.
Download `data_scene_flow.zip` yourself, put it in
`~/data/stereo-depth-benchmark/kitti2015/`, then run `make kitti`. It extracts the
200 training pairs (frame `_10`, `disp_noc_0` as "noc", `disp_occ_0` as "all"),
evaluates every method with the parameters and weights from `make all` and writes
`results/kitti_*.{json,csv}` plus two figures. The loader is tested on a synthetic
archive in KITTI's 16-bit PNG format (`tests/test_io.py`).
