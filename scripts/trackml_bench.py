"""Inference speed of the per-hit collision model on TrackML events (forward pass only).

For each checkpoint, on the prepared test events (never used in training):
  graph build   hit-pair graph from the hits, numpy on CPU (part of the pipeline,
                timed separately because it does not run on the GPU)
  model         forward pass with the graph already on the device: CUDA-synchronised
                wall time per event after warm-up, median and 90th percentile
  end-to-end    host-to-device copy + forward pass + copy of the results back
Also: hits/s and edges/s of the model, peak GPU memory, and the device name
(on SWAN a MIG slice, e.g. "A100 ... MIG 2g.10gb" = 2/7 of an A100's compute).

  python scripts/trackml_bench.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml_prepared \
      --checkpoint outputs/trackml_model/best.pt outputs/trackml_model_d64/best.pt \
      --out-json docs/bench/trackml_speed.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pileup_tf.model.hit_graph import HitCollisionModel, build_graph, to_torch

FIELDS = ("x", "y", "z", "r", "phi", "layer", "z_coll", "noise", "pt", "hard")


def load_events(path, max_events=None):
    d = np.load(path)
    off = d["event_offsets"]
    n = len(off) - 1 if max_events is None else min(max_events, len(off) - 1)
    return [{f: d[f][off[k]:off[k + 1]] for f in FIELDS} for k in range(n)]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stats_ms(t):
    t = np.asarray(t) * 1e3
    return {"median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90)), "mean_ms": float(np.mean(t))}


def bench(path, events, device, warmup, repeats):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = HitCollisionModel(a["d"], a["blocks"], a["heads"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    pt_min = a.get("graph_pt_min", 0.5)

    build, graphs = [], []
    for arr in events:
        t0 = time.perf_counter()
        graphs.append(build_graph(arr, pt_min=pt_min))
        build.append(time.perf_counter() - t0)
    n_hits = np.array([len(g["nodes"]) for g in graphs])
    n_edges = np.array([len(g["src"]) for g in graphs])

    on_dev = [to_torch(g, device) for g in graphs]

    def run(t):
        return model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for k in range(warmup):
            run(on_dev[k % len(on_dev)])
        sync(device)
        model_t, e2e_t = [], []
        for _ in range(repeats):
            for g, t in zip(graphs, on_dev):
                t0 = time.perf_counter()
                run(t)
                sync(device)
                model_t.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                mu, _, noise = run(to_torch(g, device))
                mu.cpu(), noise.cpu()
                e2e_t.append(time.perf_counter() - t0)
    per_event_model = np.asarray(model_t).reshape(repeats, -1).mean(axis=0)
    out = {"checkpoint": str(path), "d": a["d"], "blocks": a["blocks"], "heads": a["heads"],
           "n_params": ckpt["n_params"], "graph_pt_min": pt_min, "events": len(events), "repeats": repeats,
           "hits_per_event": float(n_hits.mean()), "edges_per_event": float(n_edges.mean()),
           "graph_build_cpu": stats_ms(build), "model": stats_ms(model_t), "end_to_end": stats_ms(e2e_t),
           "model_hits_per_s": float(n_hits.sum() / per_event_model.sum()),
           "model_edges_per_s": float(n_edges.sum() / per_event_model.sum())}
    if device.type == "cuda":
        out["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with test.npz (scripts/trackml_export.py)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-events", type=int)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="passes over the events")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    events = load_events(Path(args.data) / f"{args.split}.npz", args.max_events)
    print(f"{len(events)} {args.split} events on {name}", flush=True)
    results = []
    for path in args.checkpoint:
        r = bench(path, events, device, args.warmup, args.repeats)
        results.append(r)
        if device.type == "cuda":
            torch.cuda.empty_cache()  # free this model's memory before the next one
        mem = f", peak GPU memory {r['peak_gpu_memory_gb']:.2f} GB" if "peak_gpu_memory_gb" in r else ""
        print(f"{path}: d={r['d']}, {r['n_params'] / 1e3:.0f}k params, graph pT >= {r['graph_pt_min']:g} GeV, "
              f"{r['hits_per_event']:.0f} hits / {r['edges_per_event'] / 1e6:.2f} M edges per event\n"
              f"  graph build (CPU) {r['graph_build_cpu']['median_ms']:.0f} ms | model {r['model']['median_ms']:.1f} ms "
              f"(p90 {r['model']['p90_ms']:.1f}) | end-to-end {r['end_to_end']['median_ms']:.1f} ms | "
              f"{r['model_hits_per_s'] / 1e6:.2f} M hits/s, {r['model_edges_per_s'] / 1e6:.1f} M edges/s{mem}",
              flush=True)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"device": name, "torch": torch.__version__, "args": vars(args),
                                               "results": results}, indent=1))
    print(f"-> {args.out_json}")


if __name__ == "__main__":
    main()
