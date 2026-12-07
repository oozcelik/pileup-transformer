# pileup-transformer

Time-aware track seeding at high pileup: a fully public toy forward tracker,
a classic seeding baseline, and (next) a transformer that scores seeds and
matches segments using hit positions and times.

## Status
**Work in progress.** No transformer yet.

**Milestone 1: done.** Toy generator plus classic baseline, with an
efficiency, ghost-rate and timing harness.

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
```
Keep large samples on EOS (`/eos/user/...`), not AFS. `data/` and `outputs/` are git-ignored.

Metrics follow these definitions:
- A track matches a particle when at least 70% of its hits come from that particle.
- Efficiency is computed over reconstructible particles (at least 3 vertex-region hits).
- Rates carry Clopper–Pearson 68% intervals; timing uses a bootstrap error.

## Roadmap
- **M2:** a local-attention transformer that scores triplets, with and without time.
  Compare it with this baseline at fixed throughput.
- **M3:** compress the model (int8 or distilled) and measure latency on an Apple M4 (MLX / Core ML).
- **M4:** cross-attention matching between vertex-region and downstream segments.
