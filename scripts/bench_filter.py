"""Go/no-go timing for the triplet filter, before any training.

For each window setting, on the same events and the same machine:
  classic         classic seeding, no filter (NumPy, CPU)
  classic+perfect classic seeding with the truth (oracle) filter: the time left
                  once fakes are removed, so classic - classic+perfect is the
                  most a filter can save
  model           the untrained TripletFilter scoring all triplets of the event,
                  per device and batch size: end to end (host->device copy,
                  neighbour search, forward pass, mask back to host) and model only
The filter pays off if model time < saving. Weights don't change the cost, so
an untrained model gives the real timing.

  python scripts/bench_filter.py --mu 40 --devices auto --out outputs/bench/lxplus.json
"""

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch

from pileup_tf.config import Config
from pileup_tf.evaluate import oracle_filter
from pileup_tf.generator import generate_events
from pileup_tf.model.triplet_filter import TripletFilter, hit_features, make_batch
from pileup_tf.seeding.classic import find_tracks
from pileup_tf.timing import Stopwatch, bootstrap_mean


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def devices(arg):
    if arg != "auto":
        return [torch.device(d) for d in arg.split(",")]
    out = [torch.device("cpu")]
    if torch.cuda.is_available():
        out.append(torch.device("cuda"))
    if torch.backends.mps.is_available():
        out.append(torch.device("mps"))
    return out


def hardware():
    cpu = platform.processor()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    info = {"host": platform.node(), "cpu": cpu, "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    return info


def prepare(cfg, tables, tol, dphi, use_time):
    """Time classic seeding with and without the perfect filter; collect model inputs."""
    cfg.seeding.tol_xy, cfg.seeding.dphi_max = tol, dphi
    n_a = len(cfg.geometry.vertex.z)
    hits = tables["hits"]
    plain, perfect = Stopwatch(), Stopwatch()
    events = []
    for _, h in hits[hits.plane < n_a].groupby("event_id"):
        c = {k: h[k].to_numpy() for k in ("x", "y", "z", "t", "plane", "particle_id")}
        args = (c["x"], c["y"], c["z"], c["t"], c["plane"], cfg.geometry.vertex.z, cfg.seeding,
                cfg.response.sigma_t, use_time)
        with plain:
            res = find_tracks(*args)
        with perfect:
            find_tracks(*args, triplet_filter=oracle_filter(c))
        events.append((hit_features(c["x"], c["y"], c["z"], c["t"], c["plane"], n_a), res.triplets))
    return events, plain.samples, perfect.samples


def time_model(model, dev, events, batch, amp, warmup, min_reps, max_seconds):
    n_batches = max(1, len(events) // batch)
    batches = [make_batch([events[(i * batch + j) % len(events)] for j in range(batch)]) for i in range(n_batches)]
    dtypes = (torch.float32, torch.long, torch.long, torch.long)
    autocast = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    e2e, model_only = [], []
    start, rep = time.perf_counter(), 0
    with torch.inference_mode(), autocast:
        while rep < warmup + min_reps or (time.perf_counter() - start < max_seconds and rep < warmup + 200):
            arrays = batches[rep % n_batches]
            sync(dev)
            t0 = time.perf_counter()
            tensors = [torch.from_numpy(a).to(dev, dt) for a, dt in zip(arrays, dtypes)]
            keep = (model(*tensors) > 0).cpu()
            sync(dev)
            t1 = time.perf_counter()
            model(*tensors)
            sync(dev)
            t2 = time.perf_counter()
            if rep >= warmup:
                e2e.append((t1 - t0) / batch * 1e3)
                model_only.append((t2 - t1) / batch * 1e3)
            rep += 1
    del keep
    peak = (torch.cuda.max_memory_allocated() if dev.type == "cuda"
            else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024))
    return e2e, model_only, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mu", type=float, default=40)
    ap.add_argument("--windows", nargs="+", default=["0.16,0.005", "0.4,0.02", "0.8,0.04"],
                    help="tol_xy,dphi_max pairs; the first is the tuned classic reference")
    ap.add_argument("--time-cut", action="store_true", help="apply the 20 ps time cut in seeding")
    ap.add_argument("--n-events", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--devices", default="auto", help="'auto' or e.g. cpu,cuda,mps")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 64])
    ap.add_argument("--cpu-threads", type=int, default=1, help="1 matches the single-threaded NumPy seeder")
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast on CUDA")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--min-reps", type=int, default=5)
    ap.add_argument("--max-seconds", type=float, default=10.0, help="per (window, device, batch) cell")
    ap.add_argument("--out", default="outputs/bench/bench.json")
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(0)
    cfg = Config()
    cfg.physics.mu = args.mu
    cfg.response.sigma_t = 0.020
    tables = generate_events(cfg, args.n_events, args.seed)
    model = TripletFilter(d=args.d, layers=args.layers, k=args.k).eval()
    n_params = sum(p.numel() for p in model.parameters())
    info = hardware()
    print(f"{info}\nmodel: {n_params} parameters, {n_params * 4 / 1e3:.0f} kB (float32)\n", flush=True)

    rows = []
    for w in args.windows:
        tol, dphi = map(float, w.split(","))
        events, plain, perfect = prepare(cfg, tables, tol, dphi, args.time_cut)
        classic, classic_err = bootstrap_mean(np.array(plain) * 1e3)
        filtered, _ = bootstrap_mean(np.array(perfect) * 1e3)
        hits = np.mean([f.shape[0] for f, _ in events])
        trip = np.mean([t.shape[0] for _, t in events])
        gflop = model.flops_per_event(hits, trip) / 1e9
        print(f"window tol={tol} dphi={dphi}: {hits:.0f} hits/ev, {trip:.0f} triplets/ev, {gflop:.2f} GFLOP/ev; "
              f"classic {classic:.1f} ms, classic+perfect filter {filtered:.1f} ms -> saving {classic - filtered:.1f} ms",
              flush=True)
        for dev in devices(args.devices):
            model.to(dev)
            for b in args.batch_sizes:
                e2e, only, peak = time_model(model, dev, events, b, args.amp, args.warmup, args.min_reps,
                                             args.max_seconds)
                ms, ms_err = bootstrap_mean(e2e)
                ms_only, _ = bootstrap_mean(only)
                row = {"mu": args.mu, "tol_xy": tol, "dphi_max": dphi, "device": dev.type, "batch": b,
                       "hits_per_event": hits, "triplets_per_event": trip, "gflop_per_event": gflop,
                       "model_ms": ms, "model_ms_err": ms_err, "model_only_ms": ms_only,
                       "events_per_s": 1e3 / ms, "classic_ms": classic, "classic_ms_err": classic_err,
                       "classic_perfect_ms": filtered, "saving_ms": classic - filtered,
                       "hybrid_ms": filtered + ms, "pays_off": bool(ms < classic - filtered),
                       "peak_mem_mb": peak / 1e6, "reps": len(e2e)}
                rows.append(row)
                print(f"  {dev.type:<4} batch {b:>3}: model {ms:8.2f} ± {ms_err:.2f} ms/ev "
                      f"(model only {ms_only:7.2f}), {1e3 / ms:8.1f} ev/s, hybrid {filtered + ms:7.1f} ms "
                      f"vs classic {classic:.1f} -> {'PAYS OFF' if row['pays_off'] else 'too slow'}", flush=True)
            model.to("cpu")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"hardware": info, "args": vars(args), "n_params": n_params, "rows": rows}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
