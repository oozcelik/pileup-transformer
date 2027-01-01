# Project history and full results

The full record behind the [README](../README.md): how the method works, every result with its
details, the first seeder and what it taught, the toy detector, and the roadmap. The
TrackML study is summarised in [trackml_summary.md](trackml_summary.md); how results are
measured is in [evaluation_protocol.md](evaluation_protocol.md).

## How it works (no physics needed)
![Explainer: many collisions, hits, search window, collision tagging](explainer.png)

At the Large Hadron Collider, each time the beams cross, about 40 proton–proton
collisions happen at once (*pileup*). Their particles fly through thin sensor planes,
and each crossing leaves a *hit*, a dot with a position and nothing else. Software has to
join the dots into particle paths (*tracks*), millions of times per second.

It does so step by step: two hits on neighbouring planes define a straight line, and the
next hit is searched for inside a small *search window* around where the line predicts it.
The window size is a trade-off. Too narrow, and particles that get nudged by the detector
material are lost. Too wide, and hits from *other* collisions get picked up, creating fake
tracks (*ghosts*). This project trains a small transformer to estimate, for each hit, which
collision it belongs to, so the window can be wide without the wrong hits getting in.
Detectors can do something similar with picosecond timing sensors; the question here is
how much of that benefit software alone can recover.

The same per-hit tag has a second use, in the *trigger*: the first, fast decision on
which beam crossings to keep. At the future High-Luminosity LHC about 200 collisions
overlap, and usually only one of them is interesting. If each hit's collision is known,
the hits of the other ~199 can be dropped *before* tracking, so far fewer hits have to be
joined into tracks. That is what the [TrackML results](#trackml-at-μ--200-trigger-use-case)
below measure.

## Toy detector: results at μ = 40
All numbers: benchmark setup (`configs/benchmark.yaml`), μ = 40, 50 evaluation events,
68% intervals.

![Efficiency, displaced-track efficiency and ghost rate vs search-window size](operating_curve_mu40.png)

- **A realistic classic baseline.** The reference seeder follows the published
  *Search by Triplet* algorithm used for the LHCb vertex detector (written from the paper,
  `seeding/sbt.py`). It makes about one seed per track and takes **14–35 ms per event** on
  one CPU core, depending on the window size. (My first, simpler seeder was 5–7× slower;
  its results are kept below as history.)
- **Wide windows find more particles.** Opening the window from 0.16 mm to 1.0 mm raises
  the efficiency for displaced tracks (from K_S-like decays) from 40% to 90%.
- **Without collision information, wide windows backfire.** Ghosts grow from 0.16% to
  0.67%, and overall efficiency peaks at 98.27%, then falls, because hits from other
  collisions are picked up by the wrong tracks.
- **With collision information they don't.** At the widest window, overall efficiency reaches
  98.6–98.7% and ghosts stay at 0.01–0.14%, depending on the source:

  | Collision information at 1.0 mm windows | Efficiency | Ghosts | ms/event |
  |---|---|---|---|
  | none | 98.15% | 0.67% | 35 |
  | 20 ps hit-time sensors | 98.60% | 0.08% | 24 |
  | z₀ from truth smeared by ±5 mm, no timing (**stand-in for the model**) | 98.56% | 0.14% | 24 |
  | perfect (truth) | 98.70% | 0.01% | 22 |

  The green line is not a trained model: it is the truth smeared by 5 mm, a stand-in for
  what the model has to learn.
- **Model cost (timing check, untrained).** A 20k-parameter local-attention model costs
  2.5 ms/event on a GPU (a ~2/7 slice of an A100), copies included. On one CPU core it
  costs ~110 ms, too slow against a 15–35 ms baseline.
- **Not shown yet:** a model trained on the toy detector. Whether it reaches the green
  stand-in line, and at what cost, is the M2 question. (A model trained on TrackML
  is below.)

## TrackML at μ = 200 (trigger use case)
In a trigger, the goal is less work: keep the hits of the one interesting collision (here
a top-quark pair, 2.4% of all hits) and drop the rest before tracking. The study uses the
four innermost cylindrical sensor layers around the beam (the *barrel pixel layers*,
radii 32–172 mm), where tracking usually starts.

**In one picture:** with a fixed budget of hits to track, how many of the interesting
collision's hits survive?

![Interesting hits kept at a budget of 5, 10 and 20% of all hits: tuned classic triplets, the model, the model with triplets first, perfect positions](trackml_headline.png)

Counting all particles (left), the model and the tuned classic method are level. The model
keeps more hits of slow particles (middle), the classic method more of fast ones (right),
which a trigger cares about most. The hatched bars show how much a perfect per-hit estimate
would gain: the room left for the model.

The full curves, for experts. Every method first estimates where the interesting collision sits along the beam, then
keeps the hits that seem to come from within a window around it. Each point on a curve is
one window size (0.05–10 mm). Up and to the left is better: more interesting hits kept
for less tracking work.

![Hard-scatter hits kept vs hits kept, TrackML, trained model](trackml_eval.png)

All numbers: 15 test events, never used in training or model selection.

- **Classic methods (no ML).** Straight-line *pairs* of hits are unselective. *Triplets*
  (three aligned hits) are clean. Their cuts (pT > 0.2 GeV, 3 mm, 0.01 rad) are the best of 18
  settings on the validation events. Until January 2027 this study used untuned cuts at
  pT > 0.5 GeV, which lost the slow tracks (59% at a 20% budget instead of 70%) and made the
  model look better than it is.
- **The model.** A 244k-parameter attention model on a graph of candidate hit pairs
  estimates each hit's collision position: within 0.5 mm for 85% of hits from
  particles above 1 GeV (median error 0.09 mm), and for 50% of hits below 0.5 GeV.
- **Where it wins.** On hits of slow particles (pT < 0.5 GeV): 62% against 55% for triplets
  at 20% of hits kept.
- **Where it doesn't, yet.** On fast particles the triplets keep more at every budget up to
  20%: 66% against 55% at 5% of hits kept. Over all pT the two are level.
- **Triplets first.** `build_triplet_graph_torch` keeps only the links that belong to a
  loosely cut triplet within 5 mm of the interesting collision: 42 k instead of 1.26 M. The
  trained model runs on them unchanged and keeps 70% at a 20% budget. On validation events,
  windows of 3 to 10 mm gave the same result within errors. On a CPU:

  | Per event on a 4-core CPU (median) | Graph | Model | Total |
  |---|---|---|---|
  | full graph (1.26 M links) | 480 ms | 3803 ms | 4284 ms |
  | triplets first (42 k links) | 214 ms | 109 ms | 332 ms |

- **Headroom.** With perfect per-hit positions (dashed), 84% of the fast-track hits would
  be kept with only 5% of all hits. The flat part of that curve comes from locating the
  interesting collision itself: the triplet estimate is within 0.5 mm in 12 of 15 events.
  TrackML packs its collisions very densely (about 25 per mm), which makes this hard.
- **Speed.** **221 ms per event end to end (4.8 events/s)** on a 2/7 slice of an A100
  (MIG 2g.10gb), from hits in memory to per-hit results back on the host: 3× faster
  than this model's first pipeline, with the same physics result
  ([`docs/bench/trackml_speed.json`](bench/trackml_speed.json)). The same pipeline
  on a 70 W Tesla T4 inference card takes 278 ms
  ([`docs/bench/trackml_speed_t4.json`](bench/trackml_speed_t4.json)):

  | Pipeline (per event, median) | Graph | Model | Total | GPU memory | Total on a T4 |
  |---|---|---|---|---|---|
  | graph in NumPy on the CPU, model in fp32 | 362 ms | 293 ms | 655 ms | 6.6 GB | 1221 ms |
  | graph built on the GPU (identical edges) | 23 ms | 293 ms | 316 ms | 6.6 GB | 463 ms |
  | + attention blocks in fp16 | 23 ms | 197 ms | 221 ms | 3.4 GB | 278 ms |

  In fp16 the predictions move by less than 0.05 mm for 99% of hits, and the share
  within 0.5 mm of the truth is unchanged, on both cards. The model is limited by memory
  traffic, not arithmetic: halving the bytes moved gave most of its 1.5× speed-up (1.8×
  on the T4, which has less memory bandwidth). The T4's slower NumPy column reflects
  that node's CPU, not the GPU. It is now 90% of
  the time; fusing its gather/scatter steps (`torch.compile`, which needs Triton, not
  available on SWAN) is the next lever.

What it took to get here, in short:
- Hits from tracks below the graph's pT threshold get no edge to their own track,
  so their position can't be found. Lowering the threshold from 0.5 to 0.2 GeV doubled
  the accuracy on slow tracks (21% → 41% within 0.5 mm), at 2.4× the edges.
- The bigger graph and model no longer fit in the 10 GB GPU slice. Gradient checkpointing
  halves the memory of a training step; training on four azimuth sectors per event cuts
  it to a third.
- A 4× bigger model (d = 64) gained 2–7 points in every pT bin.

Training: 70 events, model chosen on 15 validation events, 40 epochs in ~55 min on
the GPU slice.

Built with Python, NumPy and PyTorch (CPU and CUDA), on CERN SWAN GPUs. Every result
comes from a script in `scripts/`, with seeded, non-overlapping event samples and
68% intervals. Raw numbers are in `docs/bench/` and `configs/`.

## History: first seeder (v1) and what it taught
The sections below come from the first, simpler seeder (`seeding/classic.py`, code
defaults). It seeded every triplet and cleaned up at the end, so it produced ~7 seeds
per track and was 5–7× slower than the search-by-triplet baseline. The physics lessons
still hold; its absolute timings and "time a filter can save" do not.

![Tuned classic baseline vs pileup](baseline_scan_tuned_eff99.png)

CPU/GPU timing check of the untrained filter, measured against v1:

![Seeding time per event and filter cost, CPU vs GPU (v1 baseline)](bench_timing_mu40.png)

The windows are tuned per μ to 99% efficiency (`configs/tuned/classic_eff99.yaml`)
and evaluated on 200 separate events per μ.

| μ | Efficiency | Ghost rate (no time → 20 ps) | Triplets / event | Fake triplets (no time → 20 ps) | ms / event |
|---|---|---|---|---|---|
| 20 | 99.1% | 0.06% → 0.01% | 3.7k | 2.7% → 0.6% | 40 |
| 40 | 99.1% | 0.17% → 0.04% | 7.8k → 7.2k | 7.2% → 1.2% | 75 |

- With 12 precise planes, the tuned classic seeder is already close to optimal
  at 99% efficiency. Pileup mainly costs time, which grows roughly linearly with μ.
- Timing cuts ghosts by about 4×, but saves little time once the windows are tuned.
- Most accepted triplets are **genuine but redundant**: about 7 per reconstructed track.
  A pure real-vs-fake triplet filter therefore has at most ~7% to remove here.
- **Perfect-filter upper bound** (truth-based filter between triplets and following, μ = 40):
  - Looser windows recover low-momentum tracks (p < 2 GeV efficiency: 95% → 99%).
    For the classic method alone, though, the extra fakes win the clean-up:
    overall efficiency stalls, then collapses (95% at 0.8 mm, 89% at 1.5 mm).
  - With the perfect filter, the best point improves only slightly
    (98.93% → 99.29% ± 0.09%, ghosts 0.66% → 0.25%). It also stays near that
    best point as windows open, at about 100 ms/event, while classic grows to 1.5 s.
  - A harder setup (40 µm hits, 10× noise, 95% hit efficiency) shows the same:
    96.4% → 96.8%.
  - The remaining loss is in track following and multiple scattering at low p,
    not in seeding.
  - **M2 goal:** match classic efficiency, per momentum bin, with fewer ghosts and
    stable time as the windows open. A large efficiency gain is not expected.

## Toy detector (units: mm, ns, GeV)
- **Vertex region:** 12 pixel planes at z = 200 to 750 mm, field-free, σxy = 12 µm.
- **Dipole:** a single thin pT kick (1.2 GeV) at z = 5 m.
- **Downstream region:** 6 planes at z = 7.8 to 9.2 m, σxy = 80 µm.
- **Pileup:** N_PV ~ Poisson(μ). Luminous region σz = 45 mm, σt = 180 ps.
  Each collision has a negative-binomial multiplicity with a mean of 30 particles in 2 < η < 5.
- **Hit effects:** 98% efficiency, noise hits, Highland multiple scattering,
  and per-hit time resolution σt (≤ 0 disables timing).
- **Displaced decays (optional):** K_S-like neutral particles (cτ = 26.8 mm) decaying to
  two charged pions away from the collision point.

All defaults are in `src/pileup_tf/config.py`. YAML files only override the values they
list. **`configs/benchmark.yaml` is the reference setup** for milestone 2: search-by-triplet
seeding, no beamline-pointing cut, 0.5 displaced decays per collision, 97% hit
efficiency, 20 noise hits per plane, 1.5% X₀ per plane.

## Classic baselines
- **`seeding/sbt.py` (reference):** search-by-triplet style, from the published algorithm
  (Cámpora Pérez et al., IEEE Access 2019). Planes are processed from the downstream end
  towards the beam. At each plane, existing tracks are extended first; new triplets are
  then seeded only from unused hits, keeping the best triplet per middle hit. Three-hit
  tracks are kept only if clean.
- **`seeding/classic.py` (v1, history):** seeds every triplet on every plane, follows all
  of them, and removes duplicates at the end.

Both support the same options: Δφ and extrapolation windows, an optional
beamline-pointing cut, an optional hit-time cut (time-of-flight-corrected times agree
within 3·√2·σt), a triplet-filter hook, and a per-hit collision estimate (z₀, t₀): hits
are only combined when their estimates agree.

## Toy-detector commands
```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest -q

.venv/bin/python scripts/generate.py --mu 20 --n-events 500 --out data/mu20.npz
.venv/bin/python scripts/run_baseline.py --in data/mu20.npz --time-cut on
.venv/bin/python scripts/scan.py --n-events 200 --out-dir outputs/scan   # ~2 min on lxplus

# fair baseline: tune windows per mu to 99 % efficiency, then evaluate with the frozen cuts
.venv/bin/python scripts/tune_classic.py --target-eff 0.99 --out configs/tuned/classic_eff99.yaml
.venv/bin/python scripts/scan.py --tuned configs/tuned/classic_eff99.yaml --out-dir outputs/scan_tuned

# reference benchmark setup (search-by-triplet seeding, displaced decays, no pointing cut)
.venv/bin/python scripts/scan.py --config configs/benchmark.yaml --n-events 200 --out-dir outputs/scan_benchmark
```

## Roadmap
- **M1 (done):** toy detector, metrics harness, v1 baseline.
- **M1b (done):** search-by-triplet reference seeder, benchmark setup with displaced decays,
  headroom of pileup suppression measured with truth.
- **M2b timing check (done):** untrained-model timing on CPU and GPU (`scripts/bench_filter.py`,
  `notebooks/bench_filter_swan.ipynb`); a GPU port of the classic seeder is still to do.
- **TrackML model (first version done):** per-hit collision position on open TrackML data
  at μ = 200, evaluated against classic hit selection on held-out events, with an inference
  benchmark (graph building on the GPU and fp16 inference: 3× faster end to end than its first version), and a triplet-first graph (13× faster
  end to end on a CPU). Next: time that on a GPU, retrain on the smaller graph, and fuse the
  gather/scatter kernels.
- **M2 (next):** retune the reference seeder on the benchmark setup; then train a
  local-attention model that estimates each hit's collision (z₀, plus t₀ when the hit
  has a time), used by the seeder for pileup suppression before seeding. Compare it with
  the hit-time cut across timing resolutions.
- **M3:** compress the model (int8 or distilled) and measure latency on an Apple M4 (MLX / Core ML).
- **M4:** cross-attention matching between vertex-region and downstream segments.
