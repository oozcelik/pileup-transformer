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
- **Comparison:** classic non-ML hit selection (pairs and triplets of hits), plus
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
| fast particles: triplets / **model** | 72 / **55** | 79 / **64** | 84 / **74** |
| all particles: triplets / **model** | 48 / **45** | 54 / **58** | 59 / **71** |
| ceiling (perfect positions, all particles) | 77 | 79 | 87 |

**Speed** (one event at a time, A100 MIG 2g.10gb = 2/7 of an A100): **221 ms per event,
4.8 events/s, 3.4 GB of GPU memory**. That's 3× faster than the first pipeline, with
identical accuracy.

| Pipeline (per event, median) | Graph | Model | Total | GPU memory |
|---|---|---|---|---|
| graph in NumPy on the CPU, model in fp32 | 362 ms | 293 ms | 655 ms | 6.6 GB |
| graph built on the GPU (identical edges) | 23 ms | 293 ms | 316 ms | 6.6 GB |
| + attention blocks in fp16 | 23 ms | 197 ms | 221 ms | 3.4 GB |

## Takeaways

1. **The approach works but doesn't beat the classic method where a trigger needs it
   most yet.** The model wins when counting all particles with a budget of 10% or more
   of hits; for fast particles, the triplets still win at every budget.
2. **There's real headroom.** With perfect per-hit positions, 77–87% of the interesting
   hits would be kept, well above both methods. The model closes part of that gap, not
   all of it.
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
7. **Fair evaluation changed the conclusions.** Centring every method on the same vertex
   estimate, splitting results by pT and checking a hidden-pT-cut hypothesis (it was
   wrong) all changed what the plot said. One limit sits outside the model: the vertex
   estimate misses in 3 of 15 events, capping every method.

## Limitations

- Only 15 test events: the numbers are solid to a few percent, not finer.
- Barrel pixel layers only, and TrackML packs collisions about 8× denser than the real
  HL-LHC, which makes this harder than reality.
- Speed measured one event at a time on a GPU slice; no direct speed comparison with
  the classic method yet.

## Next steps

1. **Combine the model with the triplets:** keep their clean selection, and let the
   model add back the hits they miss. This is the most promising route to win at tight
   budgets.
2. **Speed:** process several events at once, fuse kernels (`torch.compile`, which
   needs Triton on SWAN), and time the classic method for a direct comparison.
3. **Toy detector:** train the model there too, and test it against picosecond timing.
