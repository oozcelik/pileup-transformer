"""Inference speed of the per-hit collision model on TrackML events, per pipeline variant.

Per event, from the hit arrays in memory to the per-hit results back on the host:
  graph    build the hit-pair graph: numpy on the CPU (then copied to the device), or
           torch on the device itself (pair_edges_torch; identical edges)
  model    forward pass
  total    graph + model + copy of the results to the host
Times are wall clock, CUDA-synchronised, after warm-up: median and 90th percentile.

Variants (--variants, default all):
  numpy-fp32          numpy graph on the CPU, model in float32 (the original pipeline)
  gpu-fp32            graph built on the device, model in float32
  gpu-fp16            ... attention blocks in float16 (z0 average stays float32)
  triplet-fp32        triplets first: graph of only the edges in loose triplets near the
                      interesting collision (finding it included), model in float32
  triplet-fp16        ... attention blocks in float16
  gpu-fp16-compile    ... and torch.compile (fused kernels; compile time reported apart)

Physics parity: every variant's predictions are compared with numpy-fp32 on the same
hits (for triplet-*: the hits that still have an edge; |dz| median / p99 / share above 0.1 mm) and with the truth (share of real hits
within 0.5 mm of their collision). A speed-up must not change these.

  python scripts/trackml_bench.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml_prepared \
      --checkpoint outputs/trackml_model_d64_e40/best.pt --out-json docs/bench/trackml_speed.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pileup_tf.model.hit_graph import HitCollisionModel, build_graph, build_graph_torch, build_triplet_graph_torch, half_blocks, to_torch

FIELDS = ("x", "y", "z", "r", "phi", "layer", "z_coll", "noise", "pt", "hard")
VARIANTS = {  # graph builder, block dtype, compile
    "numpy-fp32": ("numpy", None, False),
    "gpu-fp32": ("torch", None, False),
    "gpu-fp16": ("torch", torch.float16, False),
    "triplet-fp32": ("triplets", None, False),
    "triplet-fp16": ("triplets", torch.float16, False),
    "gpu-fp16-compile": ("torch", torch.float16, True),
}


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


def load_model(ckpt, device, block_dtype, compile_):
    a = ckpt["args"]
    model = HitCollisionModel(a["d"], a["blocks"], a["heads"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    if block_dtype is not None:
        half_blocks(model, block_dtype)
    return torch.compile(model, dynamic=True) if compile_ else model


def run_variant(ckpt, events, device, variant, warmup, repeats):
    builder, block_dtype, compile_ = VARIANTS[variant]
    pt_min = ckpt["args"].get("graph_pt_min", 0.5)
    model = load_model(ckpt, device, block_dtype, compile_)

    def graph(arr):
        if builder == "numpy":
            return to_torch(build_graph(arr, pt_min=pt_min), device)
        if builder == "triplets":
            return build_triplet_graph_torch(arr, device=device)[0]
        return build_graph_torch(arr, pt_min=pt_min, device=device)

    def model_fwd(g):
        mu, _, noise = model(g["nodes"], g["edges"], g["src"], g["dst"], g["z0"])
        return mu, noise

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        t0 = time.perf_counter()
        for k in range(warmup if not compile_ else max(warmup, len(events))):  # compile sees every size once
            model_fwd(graph(events[k % len(events)]))
        sync(device)
        warmup_s = time.perf_counter() - t0
        t_graph, t_model, t_total, preds, n_edges = [], [], [], [], []
        for rep in range(repeats):
            for arr in events:
                t0 = time.perf_counter()
                g = graph(arr)
                sync(device)
                t1 = time.perf_counter()
                mu, noise = model_fwd(g)
                sync(device)
                t2 = time.perf_counter()
                mu, noise = mu.cpu().numpy(), noise.cpu().numpy()
                t3 = time.perf_counter()
                t_graph.append(t1 - t0)
                t_model.append(t2 - t1)
                t_total.append(t3 - t0)
                if rep == 0:
                    if builder == "triplets":  # no edge: not near the interesting collision, no estimate
                        mu[np.setdiff1d(np.arange(len(mu)), g["dst"].cpu().numpy())] = np.nan
                    preds.append(mu)
                    n_edges.append(int(g["src"].numel()))
    out = {"variant": variant, "graph": builder, "block_dtype": str(block_dtype).replace("torch.", "") if block_dtype
           else "float32", "compiled": compile_, "warmup_s": warmup_s, "graph_ms": stats_ms(t_graph),
           "model_ms": stats_ms(t_model), "total_ms": stats_ms(t_total), "edges_per_event": float(np.mean(n_edges)),
           "hits_per_event": float(np.mean([len(e["r"]) for e in events])),
           "events_per_s": float(1.0 / np.mean(t_total))}
    if device.type == "cuda":
        out["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    return out, preds


def parity(preds, ref, events):
    """Agreement with the reference variant and with the truth, over real hits."""
    dz, err, n_real = [], [], 0
    for mu, mu_ref, arr in zip(preds, ref, events):
        real = np.isfinite(arr["z_coll"]) & np.isfinite(mu)
        n_real += int(np.isfinite(arr["z_coll"]).sum())
        dz.append(np.abs(mu - mu_ref)[real])
        err.append(np.abs(mu - arr["z_coll"])[real])
    dz, err = np.concatenate(dz), np.concatenate(err)
    return {"share_of_real_hits_with_estimate": len(err) / n_real,
            "dz_vs_ref_median_mm": float(np.median(dz)), "dz_vs_ref_p99_mm": float(np.percentile(dz, 99)),
            "share_dz_vs_ref_above_0p1mm": float(np.mean(dz > 0.1)), "within_0p5mm_all": float(np.mean(err < 0.5))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with test.npz (scripts/trackml_export.py)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-events", type=int)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="passes over the events")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    events = load_events(Path(args.data) / f"{args.split}.npz", args.max_events)
    print(f"{len(events)} {args.split} events on {name}, torch {torch.__version__}", flush=True)
    results = []
    for path in args.checkpoint:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        a = ckpt["args"]
        print(f"\n{path}: d={a['d']}, {ckpt['n_params'] / 1e3:.0f}k params, "
              f"graph pT >= {a.get('graph_pt_min', 0.5):g} GeV", flush=True)
        print(f"  {'variant':18s} {'graph':>8s} {'model':>8s} {'total':>8s} {'events/s':>9s} {'GPU mem':>8s}  "
              f"{'|dz| p99':>9s} {'>0.1 mm':>8s} {'<0.5 mm':>8s}", flush=True)
        ref = None
        for v in args.variants:
            try:
                r, preds = run_variant(ckpt, events, device, v, args.warmup, args.repeats)
            except Exception as exc:  # e.g. torch.compile unavailable: report, keep going
                print(f"  {v:18s} failed: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}", flush=True)
                results.append({"checkpoint": str(path), "variant": v, "error": f"{type(exc).__name__}: {exc}"[:500]})
                continue
            if ref is None:
                ref = preds  # the first variant (numpy-fp32 by default) is the reference
                r["reference"] = True
            r.update(parity(preds, ref, events), checkpoint=str(path), d=a["d"], n_params=ckpt["n_params"],
                     graph_pt_min=a.get("graph_pt_min", 0.5))
            results.append(r)
            mem = f"{r['peak_gpu_memory_gb']:6.2f}GB" if "peak_gpu_memory_gb" in r else f"{'-':>8s}"
            print(f"  {v:18s} {r['graph_ms']['median_ms']:6.1f}ms {r['model_ms']['median_ms']:6.1f}ms "
                  f"{r['total_ms']['median_ms']:6.1f}ms {r['events_per_s']:9.2f} {mem}  "
                  f"{r['dz_vs_ref_p99_mm']:7.3f}mm {100 * r['share_dz_vs_ref_above_0p1mm']:7.2f}% "
                  f"{100 * r['within_0p5mm_all']:7.2f}%" + (f"  (compile+warm-up {r['warmup_s']:.0f} s)"
                                                           if r["compiled"] else ""), flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"device": name, "torch": torch.__version__, "args": vars(args),
                                               "results": results}, indent=1))
    print(f"-> {args.out_json}")


if __name__ == "__main__":
    main()
