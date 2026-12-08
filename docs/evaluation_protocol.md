# Evaluation protocol, data and benchmark rules

How results in this repository are measured. Back to the [README](../README.md); full
results are in [history.md](history.md).

## Data
- **Toy detector** (`src/pileup_tf/generator.py`): generated on the fly; every event is
  reproduced exactly from its seed, so no data files are published.
- **TrackML** (open simulation of an HL-LHC-style detector, μ = 200, no hit timing):
  *TrackML Particle Tracking Challenge*, CERN/Kaggle, [doi:10.5281/zenodo.4730167](https://doi.org/10.5281/zenodo.4730167),
  licence CC-BY-4.0. Not re-hosted here; fetch the events used with
  ```bash
  python scripts/fetch_trackml.py --archive train_1.zip --n-events 100 --out <data dir>
  ```
  The script reads single events out of the 16 GB archive with HTTP range requests.
  Collision labels come from the particle IDs: bits 52–63 of `particle_id` identify the
  collision (all decay and material-interaction particles carry their parent collision's
  ID). Collision 1 is the hard scatter (ttbar): highest summed pT in 95% of events. Note
  that TrackML packs its ~150 collisions into a z spread of only ~6 mm, far denser than
  the ~50 mm expected at the HL-LHC, so separating collisions by position is harder than
  in reality.

## Metrics
- A track matches a particle when at least 70% of its hits come from that particle.
- Efficiency is computed over reconstructible particles (at least 3 vertex-region hits).
- Rates carry Clopper–Pearson 68% intervals; timing uses a bootstrap error.

## Seeds (events never overlap)
Event `i` of a sample uses the random stream `(seed, i)`. Samples with different
seeds are therefore independent:

| Purpose | Seed |
|---|---|
| Baseline evaluation (`scan.py` default) | 1 |
| Classic-cut tuning (`tune_classic.py` default) | 1000 |
| M2 training / validation / test | 2000 / 3000 / 4000 (reserved) |

## Evaluation protocol for milestone 2 (fixed before any model exists)
1. **Fair baseline.** The reference is the search-by-triplet seeder on the benchmark setup,
   with its windows retuned per μ and per timing setting on the tuning sample, and
   frozen in `configs/tuned/`. It includes the strong non-ML option "hit-time cut plus
   wider windows". (The v1 tuning to 99% in `configs/tuned/classic_eff99.yaml` is history;
   the benchmark setup tops out around 98.4%.)
2. **Equal efficiency.** Sweep each method's operating curve (efficiency vs ghost rate and
   time) on the *same* evaluation events, and read the comparison off the curves. A single
   tuned point is not enough: tuned cuts reproduce their efficiency only within
   ±0.1–0.2% on a new sample. At equal efficiency, compare per event:
   - triplets kept,
   - ghost rate,
   - wall time, with model inference *included*, on every device in the
     M2b benchmark (below), following its timing rules.
3. **Robustness.** Train on μ = 1 to 30 only, then test at μ = 40, which the model never saw.
4. **Timing scan.** Repeat the comparison for hit-time resolutions none / 80 / 40 / 20 ps:
   the learned estimate should matter most where timing is absent or coarse. Also report
   displaced-track efficiency separately, so pileup suppression cannot quietly remove
   tracks that do not point back to a collision.
5. **Splits by seed.** Train, validation and test events come from disjoint seeds (table above).
6. **Same metrics.** Both methods go through `metrics.py`, with the same 70%
   matching and the same 68% Clopper–Pearson intervals.

## M2b: CPU/GPU benchmark (spec)
The question is not only whether the model is accurate. It is also whether the
model **costs less time than it saves**. Every triplet it rejects saves
track-following time; if inference costs more than that, the filter isn't worth it.

Every cell uses the same events at each μ:

| Method | CPU | GPU (A100, SWAN) | Apple M4 |
|---|---|---|---|
| Classic seeding | NumPy (now) | CuPy port | NumPy |
| Classic + transformer filter | PyTorch, CPU | PyTorch, CUDA | MLX or PyTorch MPS; later int8 |

**Measured per cell**
- Time per event, end to end (including host↔device copies), split into
  candidate generation / model / following.
- Throughput in events/s at batch sizes 1, 8 and 64. This shows whether batching
  keeps the GPU busy. Batch 1 is the trigger-latency case.
- Peak memory, model size and parameter count.
- **Physics parity:** efficiency and ghost rate agree across devices within the
  68% intervals. The CuPy classic port should match NumPy exactly apart from
  floating-point ties. A difference beyond that is a bug, not a result.

**Timing rules**
- Warm-up events before measuring; the first GPU calls are slow.
- `torch.cuda.synchronize()` (or `cupy.cuda.Device().synchronize()`) before stopping
  the clock, because GPU calls return before the work finishes.
- Event generation is excluded. Errors come from the bootstrap over events (`timing.py`).
- Each result records the hardware (CPU/GPU model) and the versions of Python,
  NumPy, CuPy, PyTorch, CUDA and MLX.

**Model budget**
- Local attention, about 50k–200k parameters.
- At μ = 40 it scores the ~8–11k triplets of an event in one batched pass.
- Preferred design: embed each hit once, then score triplets with a small MLP on
  the three hit embeddings, so the cost grows with the number of hits rather than
  candidates × neighbours.
- **Before training:** estimate FLOPs per event and time a randomly initialised
  model on CPU and GPU at μ = 40 sizes. If even the untrained forward pass can't
  beat the time it would save, change the architecture first.
