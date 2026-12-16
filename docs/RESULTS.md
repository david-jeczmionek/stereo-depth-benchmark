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
