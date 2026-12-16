# Reproducing the results: details

## Environment

`requirements-lock.txt` pins every package to the version in the environment that
produced the committed results (Python 3.11.13 on macOS arm64; among them numpy
2.4.6, numba 0.68.1, OpenCV 5.1.0 and PyTorch 2.15.0). The lock is exact for
macOS arm64 only: on Linux, PyTorch from PyPI also pulls CUDA packages that are
not pinned, so for a CPU-only install run
`make venv TORCH_INDEX=https://download.pytorch.org/whl/cpu`, or
`.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`
before the lock file. CI installs `requirements.txt` (lower bounds only).

## Weights

`make eval` stops with an error if a weight file is missing; `--allow-missing`
on `python -m stereobench.evaluate` scores the classical methods only. It also
stops if a searched parameter file in `results/params/` is missing; there is no
fallback to default parameters.

## Training

The networks train on CUDA if it is available, else on Apple MPS, else on the
CPU. Training length is a fixed number of steps (MC-CNN 40,000; TinyStereoNet
2,682 of a 3,000-step schedule), so the schedule is the same on any hardware;
numbers from another device are not guaranteed to be bit-identical. `--time-limit-min`
adds an optional wall-clock cap; if it stops a run early, the script warns and
records `stopped_by_time_limit` in `results/*_train.json`. Step times on a shared
Apple M3 Pro (3 CPU threads plus the GPU): download about 10 min, OpenCV search
8 min, census-SGM search 25 min, MC-CNN training 25 min, its SGM search 12 min,
TinyStereoNet training 30 min. A `make data` that was interrupted is repaired by
running it again (archives are checked member by member).

## KITTI 2015

The data sits behind a registration form on cvlibs.net, so it is not downloaded.
Download `data_scene_flow.zip` yourself, put it in
`~/data/stereo-depth-benchmark/kitti2015/`, then run `make kitti`. It extracts the
200 training pairs (frame `_10`, `disp_noc_0` as "noc", `disp_occ_0` as "all"),
evaluates every method with the parameters and weights from `make all` and writes
`results/kitti_*.{json,csv}` plus two figures. The loader is tested on a synthetic
archive in KITTI's 16-bit PNG format (`tests/test_io.py`).
