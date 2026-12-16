# One-command reproduction: `make all` (download -> prepare -> search -> train -> evaluate ->
# train-fit (scores on the training scenes) -> vertical-shift test -> stats -> figures).
# The trained weights are committed, so `make data eval train-fit vshift stats figures` reproduces
# every table without training.
# Data lives outside the repo; override with `make all DATA=/path/to/data`.
DATA    ?= $(HOME)/data/stereo-depth-benchmark
PY      ?= .venv/bin/python
PYTHON  ?= python3.11
# Optional PyTorch wheel index for `make venv`, e.g. https://download.pytorch.org/whl/cpu on Linux.
TORCH_INDEX ?=
CACHE   ?= $(DATA)/predictions
THREADS ?= 3
export STEREO_THREADS = $(THREADS)
export OMP_NUM_THREADS = $(THREADS)
export NUMBA_NUM_THREADS = $(THREADS)

.PHONY: help all venv data search train eval train-fit vshift stats figures test lint format kitti clean

help:
	@echo 'Targets:'
	@echo '  all        every step below, from download to figures (overwrites results/ and weights/)'
	@echo '  venv       create .venv from requirements-lock.txt'
	@echo '  data       download and prepare the datasets, write the data reports'
	@echo '  search     parameter search for SGBM and census SGM (8 and 4 paths)'
	@echo '  train      train MC-CNN and TinyStereoNet, search the MC-CNN SGM parameters'
	@echo '  eval       evaluate on the test split'
	@echo '  train-fit  score the methods on their training scenes'
	@echo '  vshift     vertical-shift test on perfectly rectified pairs'
	@echo '  stats      bootstrap intervals and sign tests'
	@echo '  figures    write the figures to docs/images'
	@echo '  kitti      evaluate on KITTI 2015 (needs a manual download)'
	@echo '  test       run the test suite'
	@echo '  lint       ruff check and ruff format --check'
	@echo '  format     apply ruff format and safe lint fixes'
	@echo '  clean      remove build and test caches'

# Every step reruns from scratch (the committed results/ and weights/ are overwritten).
all: data search train eval train-fit vshift stats figures

# Exact versions behind the committed results; requirements.txt has the lower bounds.
venv:
	test -d .venv || $(PYTHON) -m venv .venv
	if [ -n "$(TORCH_INDEX)" ]; then $(PY) -m pip install torch==2.15.0 --index-url $(TORCH_INDEX); fi
	$(PY) -m pip install -r requirements-lock.txt

data:
	$(PY) -m stereobench.download --data $(DATA)
	$(PY) -m stereobench.prepare --data $(DATA)
	$(PY) -m stereobench.datasets --data $(DATA) --results results

search:
	$(PY) -m stereobench.search sgbm --data $(DATA) --results results
	$(PY) -m stereobench.search sgm --data $(DATA) --results results
	$(PY) -m stereobench.search sgm4 --data $(DATA) --results results

# Training length is a step count, so results do not depend on the hardware's speed (CPU-only
# training was not run and is expected to take many hours). TinyStereoNet: cosine schedule
# planned over 3,000 steps, stopped at 2,682, where the 30-minute budget of the committed run
# ended.
train:
	$(PY) -m stereobench.mccnn --data $(DATA) --out weights/mccnn.pt --results results
	$(PY) -m stereobench.search mccnn --data $(DATA) --results results --weights weights/mccnn.pt
	$(PY) -m stereobench.tinynet --data $(DATA) --out weights/tinynet.pt --results results --iters 3000 --max-steps 2682

eval:
	$(PY) -m stereobench.evaluate --data $(DATA) --split test --results results --weights weights --cache $(CACHE)

# How well the methods fit their own training scenes (results/train_*).
train-fit:
	$(PY) -m stereobench.evaluate --data $(DATA) --split train --results results --weights weights --only sgbm census_sgm mccnn_sgm tinynet

# Right image of the three perfectly rectified test pairs shifted vertically (results/vshift_*.csv).
vshift:
	$(PY) -m stereobench.vshift --data $(DATA) --results results --weights weights

stats:
	$(PY) -m stereobench.stats --results results --split test

figures:
	$(PY) -m stereobench.figures --data $(DATA) --cache $(CACHE) --results results --out docs/images

# KITTI 2015 needs a registration on cvlibs.net, so it is not downloaded here.
# Put data_scene_flow.zip into $(DATA)/kitti2015/ and run `make kitti` after `make all`.
kitti:
	@test -f $(DATA)/kitti2015/data_scene_flow.zip || (echo "missing $(DATA)/kitti2015/data_scene_flow.zip (download it from cvlibs.net yourself)"; exit 1)
	$(PY) -m stereobench.prepare --data $(DATA) --kitti
	$(PY) -m stereobench.evaluate --data $(DATA) --split kitti --results results --weights weights --cache $(CACHE)
	$(PY) -m stereobench.stats --results results --split kitti
	$(PY) -m stereobench.figures --data $(DATA) --cache $(CACHE) --results results --out docs/images

test:
	STEREO_DATA=$(DATA) $(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

# Build and test caches only; results/ and weights/ are kept (`make all` overwrites them).
clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
