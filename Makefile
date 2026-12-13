# One-command reproduction: `make all` (download -> prepare -> search -> train -> evaluate -> figures).
# Data lives outside the repo; override with `make all DATA=/path/to/data`.
DATA    ?= $(HOME)/data/stereo-depth-benchmark
PY      ?= .venv/bin/python
CACHE   ?= $(DATA)/predictions
THREADS ?= 3
export STEREO_THREADS = $(THREADS)
export OMP_NUM_THREADS = $(THREADS)
export NUMBA_NUM_THREADS = $(THREADS)

.PHONY: all venv data search train eval figures test kitti clean

# Every step reruns from scratch (the committed results/ are overwritten).
all: data search train eval figures

# Exact versions behind the committed results; requirements.txt has the lower bounds.
venv:
	test -d .venv || python3.11 -m venv .venv
	$(PY) -m pip install -r requirements-lock.txt

data:
	$(PY) -m stereobench.download --data $(DATA)
	$(PY) -m stereobench.prepare --data $(DATA)
	$(PY) -m stereobench.datasets --data $(DATA) --results results

search:
	$(PY) -m stereobench.search sgbm --data $(DATA) --results results
	$(PY) -m stereobench.search sgm --data $(DATA) --results results

train:
	$(PY) -m stereobench.mccnn --data $(DATA) --out weights/mccnn.pt --results results
	$(PY) -m stereobench.search mccnn --data $(DATA) --results results --weights weights/mccnn.pt
	$(PY) -m stereobench.tinynet --data $(DATA) --out weights/tinynet.pt --results results

eval:
	$(PY) -m stereobench.evaluate --data $(DATA) --split test --results results --weights weights --cache $(CACHE)

figures:
	$(PY) -m stereobench.figures --data $(DATA) --cache $(CACHE) --results results --out docs/images

# KITTI 2015 needs a registration on cvlibs.net, so it is not downloaded here.
# Put data_scene_flow.zip into $(DATA)/kitti2015/ and run `make kitti` after `make all`.
kitti:
	@test -f $(DATA)/kitti2015/data_scene_flow.zip || (echo "missing $(DATA)/kitti2015/data_scene_flow.zip (download it from cvlibs.net yourself)"; exit 1)
	$(PY) -m stereobench.prepare --data $(DATA) --kitti
	$(PY) -m stereobench.evaluate --data $(DATA) --split kitti --results results --weights weights --cache $(CACHE)
	$(PY) -m stereobench.figures --data $(DATA) --cache $(CACHE) --results results --out docs/images

test:
	STEREO_DATA=$(DATA) $(PY) -m pytest -q

clean:
	rm -rf weights results/params results/*.csv results/*.json
