# pileup-transformer

A small attention model that filters track-seed candidates in a particle detector,
measured on CPU and GPU. It is built on a fully public toy detector and uses no
experiment-internal code or data.

At the LHC, each bunch crossing contains many simultaneous proton–proton collisions
(*pileup*, μ). Track reconstruction starts with *seeding*: forming candidate
segments from hits on three consecutive detector planes. As μ grows, the number of
candidate combinations explodes, and so does the processing time per event. This
project asks whether a learned filter can remove fake candidates early, cheaply
enough to pay for its own run time, at μ = 40 (the High-Luminosity LHC regime).

**Status: work in progress.** The toy detector and tuned baseline (M1) are done, and so
is the CPU/GPU timing check (M2b). Training the model (M2) is next.

## Results so far
![Seeding time per event and filter cost, CPU vs GPU](docs/bench_timing_mu40.png)

- **A fair baseline.** The classic seeding windows are tuned per μ to 99% efficiency
  on a separate sample. At μ = 40 the tuned seeder takes about 85 ms/event on one CPU core.
- **Headroom, measured with a perfect (truth) filter.** Wider windows recover
  low-momentum tracks. The classic algorithm, however, then drowns in fake candidates:
  its time grows from 85 to 267 ms, and its efficiency collapses at very wide windows.
  Removing every fake raises efficiency from 98.93% to 99.29% ± 0.09% and cuts ghost
  tracks 2.6×. That is the ceiling for any learned filter here.
- **Does a filter pay for its own run time?** On a GPU (a ~2/7 slice of an A100), a
  20k-parameter local-attention model costs **2.5 ms/event**, copies included. Classic
  seeding plus this filter at the wider windows then takes **87 ms, the same as tuned
  classic**. On one CPU core the same model costs about 110 ms, so it pays off only at
  the widest windows. A 141k-parameter model costs 14 ms on the GPU.
- **Not shown yet:** the model is untrained, so these are timing results only. Whether a
  trained 20k model reaches the perfect-filter gain is the M2 question.

Built with Python, NumPy and PyTorch (CPU and CUDA), on CERN SWAN GPUs. Every result
comes from a script in `scripts/`, with seeded, non-overlapping event samples and
68% intervals. Raw numbers are in `docs/bench/` and `configs/tuned/`.

## Tuned baseline: what it shows
![Tuned classic baseline vs pileup](docs/baseline_scan_tuned_eff99.png)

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

All defaults are in `src/pileup_tf/config.py`. YAML files such as `configs/default.yaml`
only override the values they list.

## Classic baseline (`seeding/classic.py`)
The seeder runs in four steps:
1. Doublets on consecutive planes, cut on Δφ, dr/dz and pointing to the beamline.
2. Triplets, by extrapolating each doublet to the next plane.
3. Forward following, allowing at most one missing plane in a row.
4. Greedy clean-up of candidates that share hits.

With `use_time`, each step also requires the time-of-flight-corrected hit times to
agree within 3·√2·σt.

## Usage
```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest -q

.venv/bin/python scripts/generate.py --mu 20 --n-events 500 --out data/mu20.npz
.venv/bin/python scripts/run_baseline.py --in data/mu20.npz --time-cut on
.venv/bin/python scripts/scan.py --n-events 200 --out-dir outputs/scan   # ~2 min on lxplus

# fair baseline: tune windows per mu to 99 % efficiency, then evaluate with the frozen cuts
.venv/bin/python scripts/tune_classic.py --target-eff 0.99 --out configs/tuned/classic_eff99.yaml
.venv/bin/python scripts/scan.py --tuned configs/tuned/classic_eff99.yaml --out-dir outputs/scan_tuned
```
Keep large samples on EOS (`/eos/user/...`), not AFS. `data/` and `outputs/` are git-ignored.

Metrics follow these definitions:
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
1. **Fair baseline.** The classic cuts are retuned per μ and per timing setting to
   the same target efficiency (99%) with `tune_classic.py`. The frozen settings
   are in `configs/tuned/`, and the comparison always uses those, never the defaults.
2. **Equal efficiency.** Sweep each method's operating curve (efficiency vs cost) on
   the *same* evaluation events, and read the comparison off the curves. A single
   tuned point is not enough: the tuned cuts reproduce 99% only within ±0.1–0.2%
   on a new sample. At 99% efficiency, compare per event:
   - triplets kept,
   - ghost rate,
   - wall time, with model inference *included*, on every device in the
     M2b benchmark (below), following its timing rules.
3. **Robustness.** Train on μ = 1 to 30 only, then test at μ = 40, which the model never saw.
4. **Harder setups.** Repeat the comparison with fewer planes, more noise and lower hit
   efficiency (config changes only). That is where efficiency gains could appear.
5. **Splits by seed.** Train, validation and test events come from disjoint seeds (table above).
6. **Same metrics.** Both methods go through `metrics.py`, with the same 70%
   matching and the same 68% Clopper–Pearson intervals.

## Roadmap
- **M1 (done):** toy detector, classic baseline tuned per μ, metrics harness.
- **M2b timing check (done):** untrained-model timing on CPU and GPU (`scripts/bench_filter.py`,
  `notebooks/bench_filter_swan.ipynb`); a GPU port of the classic seeder is still to do.
- **M2 (next):** train the local-attention filter, with and without hit time.
  Compare it with the tuned baseline at equal efficiency.
- **M3:** compress the model (int8 or distilled) and measure latency on an Apple M4 (MLX / Core ML).
- **M4:** cross-attention matching between vertex-region and downstream segments.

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
