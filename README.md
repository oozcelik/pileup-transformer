# pileup-transformer

At the High-Luminosity LHC about 200 proton–proton collisions overlap in every beam
crossing, and usually only one of them is interesting: on open CERN TrackML data its
hits are 2.4% of all hits. Joining hits into tracks is the most expensive step of
reconstruction, so every irrelevant hit dropped *before* tracking is work saved. This
project trains a small graph-attention model (244k parameters, PyTorch) that tags every
hit with the position of the collision it came from, and measures it honestly against
the classic method. Everything is built on open data and a public toy detector; no
experiment-internal code or data.

Short versions: [study summary](docs/trackml_summary.md) ·
[slides (PDF)](docs/presentation.pdf), also as [HTML with speaker notes](docs/presentation.html).

Built with AI-assisted coding (Claude). I designed the experiments, chose the methods, and
checked every result and test myself.

## Key result
With a fixed budget of hits to track, how many of the interesting collision's hits
survive? (TrackML, μ = 200, 15 held-out test events.)

![Interesting hits kept at a budget of 5, 10 and 20% of all hits: tuned classic triplets, the model, the model with triplets first, perfect positions](docs/trackml_headline.png)

- **All particles:** the model and the classic method are level. With 20% of the hits kept,
  the model saves 71% of the interesting ones and well-tuned classic triplets 70%.
- **Slow particles (pT < 0.5 GeV):** the model is better, 62% vs 55% at 20%.
- **Fast particles (pT > 1 GeV):** the classic method is better, 81% vs 75% at 20%.
- **Triplets first:** a quick triplet search picks which links the model looks at, 30× fewer.
  On a CPU the model step gets 35× faster (3.8 s → 0.11 s per event) and the whole chain 13×
  (4.3 s → 0.33 s), and it still keeps 70% of the interesting hits at 20%. No retraining.
  Not timed on a GPU yet.
- **GPU speed of the full model:** 221 ms per event on a 2/7 slice of an A100 (278 ms on a
  Tesla T4). That is 3× faster than this model's own first version, with the same results:
  graph building on the GPU and attention in fp16. It is not faster than the classic method:
  a triplet search over the same hits, compiled with Numba, takes about 30 ms on one CPU core.

## Quick start
Python ≥ 3.10 with NumPy, SciPy, pandas, matplotlib and PyYAML; PyTorch for the model
(on lxplus/SWAN the LCG views provide all of them).
```bash
git clone https://github.com/oozcelik/pileup-transformer && cd pileup-transformer
python3 -m venv --system-site-packages .venv && .venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest -q
```
Reproduce the TrackML result with the trained model in the repo, no training or GPU
needed (data: open TrackML, CC-BY-4.0, fetched from Zenodo):
```bash
python scripts/fetch_trackml.py --archive train_1.zip --n-events 100 --out <data dir>/trackml
python scripts/trackml_eval.py --data <data dir>/trackml --split test \
    --checkpoint models/trackml_d64_e40/best.pt --device cpu \
    --out-json outputs/trackml_eval.json --out-png outputs/trackml_eval.png
```
Train and benchmark on a GPU (fits a 10 GB slice; the SWAN notebook is
`notebooks/trackml_train_swan.ipynb`):
```bash
python scripts/trackml_export.py --data <data dir>/trackml --out <data dir>/trackml_prepared \
    --manifest configs/trackml_splits.json
python scripts/trackml_train.py --data <data dir>/trackml_prepared --out outputs/trackml_model_d64_e40 \
    --epochs 40 --d 64 --sectors 4
python scripts/trackml_eval.py --data <data dir>/trackml --split test --device cuda --precision fp16 \
    --checkpoint models/trackml_d64_e40/best.pt \
    --out-json docs/bench/trackml_eval_fp16.json --out-png docs/trackml_eval_fp16.png
python scripts/trackml_bench.py --data <data dir>/trackml_prepared \
    --checkpoint models/trackml_d64_e40/best.pt --out-json docs/bench/trackml_speed.json
```
Toy-detector studies (generation, classic seeders, scans): see
[docs/history.md](docs/history.md#toy-detector-commands). Keep large samples outside the
repo; `data/` and `outputs/` are git-ignored.

## Running with Docker
Docker packs the code, Python, PyTorch and every library into one *image*, so the
project runs the same way on any machine without setting up an environment. A
*container* is a running copy of that image. Install
[Docker Desktop](https://www.docker.com/products/docker-desktop/), then from the repo folder:
```bash
mkdir -p data outputs                   # folders shared with the container
docker compose run --rm test            # build the image (first time only), run the tests
docker compose run --rm fetch-data      # download 100 open TrackML events into ./data
docker compose run --rm eval            # evaluate the trained model on the 15 test events
```
Results appear in `./outputs`. On a Linux machine with an NVIDIA GPU and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
`docker compose --profile gpu run --rm eval-gpu` builds a CUDA image and runs the same
evaluation on the GPU in fp16. On CERN lxplus, see
[docs/docker.md](docs/docker.md#on-cern-lxplus). The [Dockerfile](Dockerfile) is commented step by step;
[docs/docker.md](docs/docker.md) explains the ideas behind it.

## Repository layout
```
src/pileup_tf/
  model/hit_graph.py     graph building (NumPy, GPU, triplets first), attention model, fp16 helpers, loss
  trackml.py             TrackML loading, collision labels, layer pairs and triplets
  generator.py, geometry.py, config.py   toy detector with pileup and hit timing
  seeding/sbt.py         search-by-triplet seeder (reference); classic.py: first version
  metrics.py, evaluate.py, timing.py     matching, efficiencies, intervals, timing
scripts/
  fetch_trackml.py, trackml_export.py    get the open data, split train/val/test
  trackml_train.py, trackml_eval.py      train; evaluate against the classic methods
  trackml_bench.py                       inference speed and accuracy parity per variant
  trackml_headline.py, operating_curve.py, plot_*.py   figures
  generate.py, run_baseline.py, scan.py, tune_classic.py, bench_filter.py   toy studies
models/trackml_d64_e40/  trained model (1 MB) and its training history
configs/                 toy setups, tuned cuts, TrackML event splits
docs/                    figures, summary, slides; docs/bench/ holds every raw result (JSON)
notebooks/               SWAN GPU notebooks
Dockerfile, docker-compose.yml   container image and named commands (tests, data, eval)
tests/                   pytest suite
```

## More
- [docs/trackml_summary.md](docs/trackml_summary.md): the TrackML study, results and take-aways.
- [docs/history.md](docs/history.md): how it works, full results with details (toy detector
  at μ = 40, TrackML curves and speed table), the first seeder and what it taught, roadmap.
- [docs/evaluation_protocol.md](docs/evaluation_protocol.md): data and labels, metric
  definitions, seeds, the evaluation protocol and the benchmark rules.

Data: *TrackML Particle Tracking Challenge*, CERN/Kaggle,
[doi:10.5281/zenodo.4730167](https://doi.org/10.5281/zenodo.4730167), CC-BY-4.0.
