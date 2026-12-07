"""Trigger question on TrackML: keep the hard-scatter hits, drop the rest.

For barrel pixel hits, sweep the selection window and score:
  x: fraction of all hits kept (less is less tracking work)
  y: fraction of hard-scatter hits kept, from particles with pT > 1 GeV
Methods:
  pairs        non-ML: hit pairs pointing to the hard-scatter z found from pairs
  triplets     non-ML: three aligned hits pointing to the hard-scatter z found from triplets
  model        (with --checkpoint) per-hit collision z from the trained model, kept if
               within the window of the hard-scatter z found from triplets, and not
               classified as noise
  perfect collision position   headroom: each hit's true collision z; limited by how
                               densely TrackML packs its collisions
  perfect identity             keep exactly the hard-scatter hits

Evaluate on the held-out test events (never used in training) with --split test.

  python scripts/trackml_eval.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml \
      --split test --checkpoint outputs/trackml_model/best.pt \
      --out-json docs/bench/trackml_eval.json --out-png docs/trackml_eval.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pileup_tf.metrics import clopper_pearson  # noqa: E402
from pileup_tf.plotting import INK, INK_MUTED, RC, SERIES_STYLE, style_axes  # noqa: E402
from pileup_tf.trackml import (BARREL_PIXEL_LAYERS, BARREL_PIXEL_VOLUME, collision_z, hard_scatter_z,  # noqa: E402
                               hit_arrays, keep_mask, layer_pairs, layer_triplets, list_events, load_event)

WINDOWS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
PAIRS, TRIPLETS, MODEL, PERFECT = ("pairs (non-ML)", "triplets (non-ML)", "transformer (this project)",
                                   "perfect collision position (headroom)")


class ModelPredictor:
    """Loads a trackml_train.py checkpoint; predicts per-hit collision z and noise."""

    def __init__(self, path, device="cpu"):
        import torch

        from pileup_tf.model.hit_graph import HitCollisionModel, build_graph, to_torch

        self.torch, self.build_graph, self.to_torch = torch, build_graph, to_torch
        ckpt = torch.load(path, map_location=device, weights_only=False)
        a = ckpt["args"]
        self.model = HitCollisionModel(a["d"], a["blocks"], a["heads"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.device, self.info = device, {"epoch": ckpt["epoch"], "val": ckpt["val"], "n_params": ckpt["n_params"]}

    def __call__(self, arrays):
        t = self.to_torch(self.build_graph(arrays), self.device)
        with self.torch.inference_mode():
            mu, _, noise = self.model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])
        return mu.cpu().numpy(), self.torch.sigmoid(noise).cpu().numpy()


def run(data_dir, events, pt_min_eff, predictor=None):
    methods = [PAIRS, TRIPLETS] + ([MODEL] if predictor else []) + [PERFECT]
    counts = {(m, w): np.zeros(4, dtype=np.int64) for m in methods for w in WINDOWS}
    dz, share, model_err = {"pairs": [], "triplets": []}, [], []
    for k, ev in enumerate(events):
        h = load_event(data_dir, ev)
        zc = collision_z(data_dir, ev)
        z_true = float(zc[1])
        i, o, z0, pt = layer_pairs(h)
        trip, tz0, tpt = layer_triplets(h)
        z_pairs, z_trip = hard_scatter_z(z0, pt), hard_scatter_z(tz0, tpt)
        dz["pairs"].append(z_pairs - z_true)
        dz["triplets"].append(z_trip - z_true)
        barrel = ((h.volume_id == BARREL_PIXEL_VOLUME) & h.layer_id.isin(BARREL_PIXEL_LAYERS)).to_numpy()
        hs = barrel & h.hard.to_numpy() & (h.pt.to_numpy() > pt_min_eff)
        share.append([(barrel & h.hard.to_numpy()).sum(), barrel.sum()])
        hit_zc = zc.reindex(h.collision.to_numpy()).to_numpy()
        if predictor:
            rows = np.flatnonzero(barrel)  # hit_arrays keeps the barrel hits in this order
            mu, p_noise = predictor(hit_arrays(h, zc))
            z_model = np.full(len(h), np.nan)
            z_model[rows] = np.where(p_noise < 0.5, mu, np.nan)
            sel = np.isfinite(hit_zc[rows]) & (h.pt.to_numpy()[rows] > 1.0)
            model_err.append(np.abs(mu[sel] - hit_zc[rows][sel]))
        for w in WINDOWS:
            k_trip = np.zeros(len(h), dtype=bool)
            k_trip[trip[np.abs(tz0 - z_trip) < w].ravel()] = True
            masks = {PAIRS: keep_mask(len(h), i, o, z0, z_pairs, w), TRIPLETS: k_trip,
                     PERFECT: np.abs(hit_zc - z_true) < w}
            if predictor:
                masks[MODEL] = np.abs(z_model - z_trip) < w
            for m, keep in masks.items():
                counts[(m, w)] += [(keep & barrel).sum(), barrel.sum(), (keep & hs).sum(), hs.sum()]
        if (k + 1) % 5 == 0:
            print(f"  {k + 1}/{len(events)} events", flush=True)
    rows_out = []
    for (m, w), (kept, total, hs_kept, hs_total) in counts.items():
        lo, hi = clopper_pearson(hs_kept, hs_total)
        rows_out.append({"method": m, "window_mm": w, "hits_kept": kept / total, "hs_eff": hs_kept / hs_total,
                         "hs_eff_lo": lo, "hs_eff_hi": hi, "n_hs": int(hs_total), "n_hits": int(total)})
    s = np.array(share).sum(axis=0)
    summary = {"events": len(events), "hard_scatter_share": s[0] / s[1],
               **{f"hs_z_err_median_mm_{k}": float(np.median(np.abs(v))) for k, v in dz.items()},
               **{f"hs_z_within_0p5mm_{k}": float(np.mean(np.abs(np.array(v)) < 0.5)) for k, v in dz.items()}}
    if predictor:
        e = np.concatenate(model_err)
        summary.update(model_hit_z_median_err_mm=float(np.median(e)), model_hit_z_within_0p5mm=float(np.mean(e < 0.5)),
                       model=predictor.info)
    return rows_out, summary


def plot(rows, summary, pt_min_eff, split, path):
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    style = {PAIRS: SERIES_STYLE[0], TRIPLETS: SERIES_STYLE[1], MODEL: SERIES_STYLE[2], PERFECT: SERIES_STYLE[3]}
    for m in methods:
        color, marker = style[m]
        sel = sorted((r for r in rows if r["method"] == m), key=lambda r: r["window_mm"])
        x = [r["hits_kept"] * 100 for r in sel]
        y = [r["hs_eff"] * 100 for r in sel]
        yerr = [[(r["hs_eff"] - r["hs_eff_lo"]) * 100 for r in sel], [(r["hs_eff_hi"] - r["hs_eff"]) * 100 for r in sel]]
        ax.errorbar(x, y, yerr=yerr, color=color, marker=marker, markersize=6, linewidth=2, capsize=0,
                    label=m, markeredgecolor="white", markeredgewidth=1)
    share = summary["hard_scatter_share"] * 100
    color, marker = SERIES_STYLE[4]
    ax.scatter([share], [100], s=70, color=color, marker=marker, edgecolor="white", zorder=5,
               label="perfect identity (keep exactly the hard-scatter hits)")
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    ax.set_xlabel("Hits kept for tracking  (less is better: less work)")
    ax.set_ylabel(f"Hard-scatter hits kept, pT > {pt_min_eff:g} GeV [%]")
    ax.set_title("TrackML, μ = 200: keep the interesting collision's hits, drop the rest", loc="left",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style_axes(ax)
    where = f"{summary['events']} {split} events" if split else f"{summary['events']} events"
    fig.text(0.01, -0.02, f"{where}, barrel pixel layers. Each curve sweeps the selection window "
             f"({WINDOWS[0]:g}-{WINDOWS[-1]:g} mm). Hard-scatter hits are {share:.1f}% of all hits. "
             "Error bars: 68% intervals.", fontsize=8, color=INK_MUTED, ha="left", va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="raw TrackML event directory")
    ap.add_argument("--split", choices=["train", "val", "test"], help="events of this split (from --manifest)")
    ap.add_argument("--manifest", default="configs/trackml_splits.json")
    ap.add_argument("--n-events", type=int, default=100, help="without --split: first N events")
    ap.add_argument("--checkpoint", help="trained model (scripts/trackml_train.py); adds the model curve")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pt-min-eff", type=float, default=1.0, help="hard-scatter hits counted from particles above this pT")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    if args.split:
        events = [f"{e:09d}" for e in json.loads(Path(args.manifest).read_text())["splits"][args.split]["events"]]
    else:
        events = list_events(args.data)[:args.n_events]
    predictor = ModelPredictor(args.checkpoint, args.device) if args.checkpoint else None
    rows, summary = run(args.data, events, args.pt_min_eff, predictor)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"args": vars(args), "summary": summary, "rows": rows}, indent=1))
    plot(rows, summary, args.pt_min_eff, args.split, args.out_png)
    print(json.dumps(summary, indent=1))
    print(f"-> {args.out_json}, {args.out_png}")


if __name__ == "__main__":
    main()
