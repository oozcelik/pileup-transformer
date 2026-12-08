# Presentation Q&A cheat sheet

Answers to the questions most likely to come up about the [slides](presentation.pdf).
Numbers are from [bench/trackml_speed.json](bench/trackml_speed.json),
[bench/trackml_eval.json](bench/trackml_eval.json) and the
[study summary](trackml_summary.md).

## Why was half precision (fp16) safe?

**Short answer:** only the parts that are robust to rounding run in fp16. The two parts
that are not, the softmax and the final position average, stay in fp32. The result was
then measured against full fp32 on the test events, and the accuracy did not change.

### 1. What runs in fp16 and what does not
- **fp16:** the 3 attention blocks, which do most of the arithmetic on about 1.3 M edges
  per event (`half_blocks` in `src/pileup_tf/model/hit_graph.py`).
- **fp32, the softmax.** The scores are cast to fp32 before the softmax and back after it.
  - fp16 overflows above 65 504, which is already e¹¹.
  - Each hit's softmax sums over many edges; in fp16 the small terms get lost in the sum.
- **fp32, the readout.** The output is an attention-weighted average of each edge's z0,
  the beam position it points to. Positions reach about ±200 mm, and between 128 and
  256 mm fp16 can only represent steps of 0.125 mm. That rounding would be comparable to
  the model's median error on fast particles (0.09 mm), so positions stay in fp32.
- **Training stayed in fp32.** fp16 is used only at inference.

### 2. Why the design keeps the errors small
The output is a weighted average of exact fp32 positions, so fp16 can only nudge the
**weights**, never the positions. A small error in the weights moves the result only a
little, and only when a hit's candidate pairs point to positions far apart. That is why
almost every hit stays put and only a small tail moves.

### 3. The measurement
Same trained model (d=64, 40 epochs), same 15 test events. For every hit, the predicted
position was compared with the reference: graph built in NumPy, model in fp32.

| Variant | Median shift | 99th percentile | Hits moved >0.1 mm | Within 0.5 mm of truth |
|---|---|---|---|---|
| reference (NumPy graph, fp32) | 0 | 0 | 0% | 63.51% |
| GPU graph, fp32 | 0.0000005 mm | 0.00001 mm | 0% | 63.51% |
| GPU graph, **fp16 blocks** | 0.0004 mm | **0.043 mm** | 0.33% | 63.51% |

- The GPU-fp32 row isolates the cause: building the graph on the GPU changes nothing,
  so the whole fp16 difference comes from half precision.
- Scale: 0.043 mm is about 1/12 of the 0.5 mm window used in the results and about half
  the median error on fast particles. The accuracy metric is unchanged to two decimals.

### 4. Why it is faster
- The workload is limited by memory bandwidth, not arithmetic: about 1.3 M edge tensors
  per event are read and written several times.
- An fp16 tensor is half the bytes, so memory falls from 6.6 to 3.4 GB and the model step
  becomes 1.5× faster (293 → 197 ms).
- It is not 2× because the softmax, the readout and the scatter operations stay in fp32.

### 5. The weak points (say them before someone else does)
- **The tail.** 0.33% of hits move by more than 0.1 mm. TrackML packs about 25 collisions
  per mm (one per 0.04 mm), so a few hits may switch to a neighbouring collision. The
  overall metric shows this does not matter in aggregate, but the tail was not studied
  hit by hit.
- **Checked: the headline chart holds in fp16.** The full evaluation was re-run with the
  fp16 model (`--precision fp16`, [bench/trackml_eval_fp16.json](bench/trackml_eval_fp16.json)).
  All 18 hit-budget numbers agree with fp32 to 0.1 point (one moves 64.1 → 64.2), and the
  per-pT accuracies agree to within 0.03 points.
- **Small sample.** 15 events is enough for a parity check (it compares the same hits
  with themselves), not for claims about rare cases.
- **Why not bf16?** At inference fp16 keeps more precision bits (10 vs 7), and range is
  not a problem because the softmax is in fp32. In training, bf16 autocast was tried to
  save memory; it saved only about 10%, so it was dropped.

## Questions on the rest of the talk

**Why a graph and not a plain transformer?**
Full attention over 27k hits means 7.5×10⁸ pairs per event. The graph keeps only the
~1.3 M pairs that a real track could form (bend compatible with pT > 0.2 GeV, pointing
back to the beam region), so the attention is sparse by construction.

**What does the model actually output?**
For each hit: a position along the beam (an attention-weighted average of its pairs'
z0), an uncertainty, and a noise score. It never invents a position; it learns which
pairs to trust.

**Why did lowering the graph threshold help so much?**
At 0.5 GeV, slow particles (which curl in the magnetic field) had almost no correct
partners in the graph, so no model could place them. At 0.2 GeV their accuracy went from
21% to 41%, at the cost of 2.4× more edges. A wider model and longer training then
brought it to 50%.

**Is gradient checkpointing really identical?**
Yes. It recomputes the same operations in the backward pass instead of storing them; a
unit test checks that the gradients match. Step memory went from 6.3 to 3.1 GB.

**Why does sector training not change the answer?**
Each event is split into 4 φ sectors with a 0.3 rad overlap margin, and the loss only
counts the hits in each sector's core. Every scored hit therefore still sees its full
neighbourhood. This let a 4× bigger model train in 2.2 GB.

**Why does the classic method still win on fast particles?**
Three aligned hits are a very strong filter for nearly straight tracks. I first
suspected a hidden momentum cut in the baseline, tested it, and was wrong. The model
wins on all particles once 10% or more of the hits may be kept, because it handles the
slow, curling tracks that triplets miss.

**How was the evaluation made fair?**
- Every method is centred on the same collision estimate (from triplets).
- Results are shown for all momenta, not only fast particles.
- Results are split by particle momentum and by interesting vs pileup hits.
- The splits are 70 train / 15 validation / 15 test events.
- Rates come with 68% Clopper–Pearson intervals.
- A ceiling (perfect per-hit positions) shows how much room is left.

**How much faster was the graph building, and was it the same graph?**
362 → 23 ms (16×), rewritten from NumPy to PyTorch on the GPU. A test checks that the
edges are identical; the per-hit outputs agree to 0.00001 mm.

**Why does torch.compile not appear in the results?**
It needs Triton, which the SWAN image lacks. The benchmark script includes the variant
and records the failure; it is the next step.

**Is TrackML realistic?**
It is harder than reality: about 25 collisions per mm, roughly 8× the density expected at
the HL-LHC. Only the barrel pixel layers were used.

**What would you do with more GPU time?**
- Batch events and fuse the per-edge attention (torch.compile/Triton or a custom CUDA
  kernel).
- Combine the model with triplets: the classic method for fast particles, the model for
  slow ones.
- Add hit timing, which the toy detector in the repo already simulates.

**How long does it take, end to end?**
221 ms per event (4.8 events/s) on an A100 MIG 2g.10gb slice: 23 ms graph + 197 ms
model, against 655 ms for the first version.
