# Summary: learned per-hit collision tagging on TrackML (μ = 200)

**Question.** At the HL-LHC about 200 collisions overlap per beam crossing, and usually
only one is interesting. Its hits are 2.4% of all hits. Can a small model tell, for
every hit, which collision it came from, well enough to drop the other collisions' hits
*before* tracking? And is it fast enough to be useful?

**Setup.**
- **Data:** open TrackML simulation, the 4 barrel pixel layers, about 27k hits per
  event; 70 events for training, 15 for validation (choosing the model), 15 for testing
  (never seen).
- **Model:** each hit is linked to the hits on other layers that could belong to the
  same track, about 1.3 M links per event. A 244k-parameter attention model decides
  which links to trust and estimates each hit's collision position along the beam.
- **Comparison:** classic non-ML hit selection (triplets of hits, with the cuts tuned on the
  validation events), plus
  "perfect positions" as the ceiling, all scored on the same test events.

Figures: [headline](trackml_headline.png), [full curves](trackml_eval.png).
Raw numbers: [`bench/trackml_eval.json`](bench/trackml_eval.json),
[`bench/trackml_speed.json`](bench/trackml_speed.json).

## Results

**Accuracy (test events)**

| Hits | Within 0.5 mm of the true collision | Median error |
|---|---|---|
| fast particles (pT > 1 GeV) | 85% | 0.09 mm |
| slow particles (pT < 0.5 GeV) | 50% | 0.49 mm |

**Against the classic method:** interesting hits kept [%] at a fixed hit budget

| Budget (share of all hits kept) | 5% | 10% | 20% |
|---|---|---|---|
| all particles: triplets / **model** / triplets first | 45 / **45** / 46 | 59 / **58** / 59 | 70 / **71** / 70 |
| slow particles (pT < 0.5 GeV) | 21 / **27** / 28 | 40 / **45** / 44 | 55 / **62** / 58 |
| fast particles (pT > 1 GeV) | 66 / **55** / 59 | 74 / **64** / 68 | 81 / **75** / 77 |
| ceiling (perfect positions, all particles) | 77 | 79 | 88 |

An earlier version of this page said 71% vs 59% at 20%. The classic method was then cut at
pT > 0.5 GeV, while the model's graph went down to 0.2 GeV. With both on the same range they
are level. On the 15 validation events they are level too (49% vs 50%); the absolute numbers
are lower there because the interesting collision is located in only 7 of 15 events, against
12 of 15 in the test events.

**Triplets first.** The model spends its time on 1.26 million candidate links, most of them
wrong. Keeping only links that are part of a loosely cut triplet near the interesting
collision leaves 42,000. The same trained model runs on them unchanged
([`bench/trackml_speed_cpu.json`](bench/trackml_speed_cpu.json)):

| Per event on a 4-core CPU (median) | Graph | Model | Total |
|---|---|---|---|
| full graph (1.26 M links) | 480 ms | 3803 ms | 4284 ms |
| triplets first (42 k links) | 214 ms | 109 ms | 332 ms |

The model step is 35× faster, the whole chain 13×. Not timed on a GPU yet.

**Speed** (one event at a time, A100 MIG 2g.10gb = 2/7 of an A100): **221 ms per event,
4.8 events/s, 3.4 GB of GPU memory**. That's 3× faster than this model's first pipeline, with
identical accuracy.

| Pipeline (per event, median) | Graph | Model | Total | GPU memory |
|---|---|---|---|---|
| graph in NumPy on the CPU, model in fp32 | 362 ms | 293 ms | 655 ms | 6.6 GB |
| graph built on the GPU (identical edges) | 23 ms | 293 ms | 316 ms | 6.6 GB |
| + attention blocks in fp16 | 23 ms | 197 ms | 221 ms | 3.4 GB |

## Takeaways

1. **The model is level with a well-tuned classic method.** It keeps more hits of slow
   particles, the triplets keep more of fast ones.
2. **There's real headroom.** With perfect per-hit positions, 77–88% of the interesting
   hits would be kept, well above both methods.
3. **The graph limits accuracy more than the model does.** Hits from slow tracks had no
   link to their own track-mates. Lowering the graph's pT threshold from 0.5 to 0.2 GeV
   doubled slow-track accuracy (21% → 41% within 0.5 mm) before any model change.
4. **Model size mattered next.** A 4× bigger model gained 2–7 points in every pT bin.
   Training longer added only 1–3 points, and it has now converged.
5. **GPU memory shaped the design.** On a 10 GB GPU slice, the bigger graph and model
   only fit with gradient checkpointing (½ the memory) and training on four azimuth
   sectors per event (⅓).
6. **Speed is limited by memory traffic, not arithmetic.** A 4× bigger model was only
   1.6× slower; fp16 gave 1.5× by halving the bytes moved; building the graph on the
   GPU made it 16× faster (362 → 23 ms) with identical results.
7. **Fair evaluation changed the conclusions, twice.** Centring every method on the same
   vertex estimate and splitting results by pT came first. Later, tuning the classic cuts as
   carefully as the model removed most of the model's apparent lead. One limit sits outside
   the model: the vertex estimate misses in 3 of 15 events, capping every method.
8. **A cheap classic step in front saves most of the model's work.** 30× fewer links, almost
   the same result.

## Limitations

- Only 15 test events: the numbers are solid to a few percent, not finer.
- Barrel pixel layers only, and TrackML packs collisions about 8× denser than the real
  HL-LHC, which makes this harder than reality.
- Speed measured one event at a time on a GPU slice; the full model is
  slower than the classic method (a Numba-compiled triplet search over the same hits takes about
  30 ms on one CPU core), so filtering with it first does not save time yet.

## Next steps

1. **Time triplets-first on a GPU**, and retrain the model on the smaller graph, where it
   could also be smaller.
2. **Speed:** process several events at once, fuse kernels (`torch.compile`, which
   needs Triton on SWAN).
3. **Toy detector:** train the model there too, and test it against picosecond timing.
