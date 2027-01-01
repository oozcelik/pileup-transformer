"""Trigger question on TrackML: keep the hard-scatter hits, drop the rest.

For barrel pixel hits, sweep the selection window and score:
  x: fraction of all hits kept (less is less tracking work)
  y: fraction of hard-scatter hits kept; left panel only from particles with
     pT > --pt-min-eff, right panel all of them

Every method is centred on the same estimate of the hard-scatter z, the one found
from triplets, so no curve is helped or hurt by a different vertex estimate.
Methods:
  pairs              non-ML: hit pairs pointing within the window
  triplets, retuned  non-ML: three aligned hits pointing within the window, with the cuts
                     retuned on the validation events (TUNED_CUTS). The fair reference:
                     like the model's graph it goes down to pT 0.2 GeV
  transformer        per-hit collision z from the trained model within the window,
                     and not classified as noise
  triplets first     the same model, unchanged, on the few edges that are part of a loose
                     triplet near the interesting collision (build_triplet_graph_torch)
  perfect position   each hit's true collision z within the window: headroom for the
                     transformer, limited by how densely TrackML packs its collisions
  perfect identity   keep exactly the hard-scatter hits (one point)
The JSON also has, not plotted:
  triplets (non-ML)               the first cuts (pT > 0.5 GeV), used for the comparison before
                                  January 2027; unfair to the classic method, as the model's
                                  graph went down to 0.2 GeV
  perfect position, true centre   the window around the true hard-scatter z; the gap
                                  to "perfect position" is the cost of the vertex estimate
  transformer / perfect + on a high-pT pair   the same, and the hit is on a hit pair with
                                  estimated pT > --pt-min-eff (any z0). A check that the
                                  triplets do not win by a hidden pT cut: on TrackML test
                                  events this removes only ~5% of the kept hits.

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

WINDOWS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
PAIRS, TRIPLETS, TUNED = "pairs (non-ML)", "triplets (non-ML)", "triplets, retuned (non-ML)"
# best share of interesting hits (all pT) at a 20% hit budget on the 15 validation events, from
# pT > 0.5/0.3/0.2 GeV x 1/3/5 mm x 0.01/0.03 rad
TUNED_CUTS = {"pt_min": 0.2, "dz0_max": 3.0, "dphi_max": 0.01}
MODEL, MODEL_PAIR = "transformer (this project)", "transformer + on a high-pT pair"
FIRST = "transformer, triplets first"
PERFECT, PERFECT_PAIR = "perfect collision position (headroom)", "perfect position + on a high-pT pair (headroom)"
PERFECT_TRUE = "perfect position, true centre"  # JSON only, as are the "+ pair" variants
PLOTTED = [PAIRS, TUNED, MODEL, FIRST, PERFECT]
# (color, marker, linestyle); headroom dashed in the colour of the curve it bounds
STYLE = {PAIRS: (*SERIES_STYLE[0], "-"), TUNED: (*SERIES_STYLE[1], "-"), MODEL: (*SERIES_STYLE[2], "-"),
         FIRST: (*SERIES_STYLE[3], "-"),
         PERFECT: (SERIES_STYLE[2][0], "D", "--")}
PT_BINS = [0.0, 0.5, 1.0, 2.0, np.inf]


class ModelPredictor:
    """Loads a trackml_train.py checkpoint; predicts per-hit collision z and noise."""

    def __init__(self, path, device="cpu", precision="fp32"):
        import torch

        from pileup_tf.model.hit_graph import (
            HitCollisionModel,
            build_graph,
            build_graph_torch,
            build_triplet_graph_torch,
            half_blocks,
            to_torch,
        )

        if precision == "fp16" and not str(device).startswith("cuda"):
            raise SystemExit("--precision fp16 needs a GPU (--device cuda)")
        self.build_triplet_graph_torch = build_triplet_graph_torch
        self.torch, self.build_graph, self.build_graph_torch, self.to_torch = torch, build_graph, build_graph_torch, to_torch
        ckpt = torch.load(path, map_location=device, weights_only=False)
        a = ckpt["args"]
        self.model = HitCollisionModel(a["d"], a["blocks"], a["heads"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        if precision == "fp16":
            half_blocks(self.model, torch.float16)  # attention blocks only; softmax and z0 average stay fp32
        # on a GPU the graph is built there too (same edges as build_graph, tested)
        self.gpu_graph = str(device).startswith("cuda")
        self.graph_pt_min = a.get("graph_pt_min", 0.5)  # rebuild the graph the model was trained on
        self.device, self.info = device, {"epoch": ckpt["epoch"], "val": ckpt["val"], "n_params": ckpt["n_params"],
                                          "graph_pt_min": self.graph_pt_min, "precision": precision,
                                          "graph_builder": "torch" if self.gpu_graph else "numpy"}

    def __call__(self, arrays):
        if self.gpu_graph:
            t = self.build_graph_torch(arrays, pt_min=self.graph_pt_min, device=self.device)
        else:
            t = self.to_torch(self.build_graph(arrays, pt_min=self.graph_pt_min), self.device)
        with self.torch.inference_mode():
            mu, _, noise = self.model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])
        return mu.float().cpu().numpy(), self.torch.sigmoid(noise.float()).cpu().numpy()


    def triplets_first(self, arrays):
        """Collision z per hit from the triplet-first graph (nan: no edge, or called noise), the
        z of the interesting collision found on the way, and the number of edges."""
        t, z_ref = self.build_triplet_graph_torch(arrays, device=self.device)
        with self.torch.inference_mode():
            mu, _, noise = self.model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])
        keep = self.torch.zeros(len(mu), dtype=self.torch.bool, device=mu.device)
        keep[t["dst"]] = True
        mu = self.torch.where(keep & (noise < 0), mu, self.torch.nan)
        return mu.float().cpu().numpy(), z_ref, int(t["src"].numel())


def _err_stats(e):
    e = np.asarray(e)
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "median_err_mm": float(np.median(e)), "within_0p5mm": float(np.mean(e < 0.5)),
            "within_0p2mm": float(np.mean(e < 0.2))}


def _event_stats(dz):
    """Per-event vertex error: few values, so give the count and an interval."""
    a = np.abs(np.asarray(dz, dtype=float))
    ok = np.isfinite(a)
    k, n = int(np.sum(a[ok] < 0.5)), len(a)
    lo, hi = clopper_pearson(k, n)
    return {"median_abs_err_mm": float(np.median(a[ok])) if ok.any() else None, "within_0p5mm": f"{k}/{n}",
            "within_0p5mm_interval_68": [lo, hi], "not_found": int(np.sum(~ok)), "per_event_mm": [float(x) for x in dz]}


def run(data_dir, events, pt_min_eff, predictor=None):
    methods = [PAIRS, TRIPLETS, TUNED] + ([MODEL, FIRST, MODEL_PAIR] if predictor else []) + [PERFECT, PERFECT_PAIR, PERFECT_TRUE]
    # kept, total, then hard-scatter hits kept and total: pT > cut, all pT, pT < 0.5 GeV
    counts = {(m, w): np.zeros(8, dtype=np.int64) for m in methods for w in WINDOWS}
    dz, share = {"pairs": [], "triplets": []}, []
    err = {"hard_scatter": [], "pileup": [], "all_pt_gt1_before_veto": []}
    err_pt = {k: [] for k in range(len(PT_BINS) - 1)}
    vetoed_hs, n_edges = [0, 0], []
    for k, ev in enumerate(events):
        h = load_event(data_dir, ev)
        zc = collision_z(data_dir, ev)
        z_true = float(zc[1])
        i, o, z0, pt = layer_pairs(h)
        trip, tz0, tpt = layer_triplets(h)
        tuned, tuned_z0, _ = layer_triplets(h, **TUNED_CUTS)
        z_pairs, z_ref = hard_scatter_z(z0, pt), hard_scatter_z(tz0, tpt)  # z_ref: the common centre
        dz["pairs"].append(z_pairs - z_true)
        dz["triplets"].append(z_ref - z_true)
        barrel = ((h.volume_id == BARREL_PIXEL_VOLUME) & h.layer_id.isin(BARREL_PIXEL_LAYERS)).to_numpy()
        hard, hit_pt = h.hard.to_numpy(), h.pt.to_numpy()
        hs_all = barrel & hard
        hs = hs_all & (hit_pt > pt_min_eff)
        hs_low = hs_all & (hit_pt < 0.5)
        share.append([hs_all.sum(), barrel.sum()])
        hit_zc = zc.reindex(h.collision.to_numpy()).to_numpy()
        on_pair = np.zeros(len(h), dtype=bool)  # on a pair with estimated pT above the efficiency cut
        on_pair[i[pt > pt_min_eff]] = on_pair[o[pt > pt_min_eff]] = True
        if predictor:
            rows = np.flatnonzero(barrel)  # hit_arrays keeps the barrel hits in this order
            mu, p_noise = predictor(hit_arrays(h, zc))
            z_model = np.full(len(h), np.nan)
            z_model[rows] = np.where(p_noise < 0.5, mu, np.nan)
            z_first = np.full(len(h), np.nan)
            z_first[rows], z_ref_first, n = predictor.triplets_first(hit_arrays(h, zc))
            n_edges.append(n)
            assert abs(z_ref_first - z_ref) < 1e-3 or not np.isfinite(z_ref), "both find the same collision"
            real = np.isfinite(hit_zc[rows])
            e_raw = np.abs(mu - hit_zc[rows])
            err["all_pt_gt1_before_veto"].append(e_raw[real & (hit_pt[rows] > 1.0)])  # as the training val metric
            kept = real & np.isfinite(z_model[rows])  # after the noise veto, as in the selection
            hard_r = hard[rows]
            err["hard_scatter"].append(e_raw[kept & hard_r])
            err["pileup"].append(e_raw[kept & ~hard_r])
            for b in err_pt:
                inb = kept & (hit_pt[rows] >= PT_BINS[b]) & (hit_pt[rows] < PT_BINS[b + 1])
                err_pt[b].append(e_raw[inb])
            vetoed_hs[0] += int(np.sum(hard_r & ~np.isfinite(z_model[rows])))
            vetoed_hs[1] += int(np.sum(hard_r))
        for w in WINDOWS:
            k_trip = np.zeros(len(h), dtype=bool)
            k_trip[trip[np.abs(tz0 - z_ref) < w].ravel()] = True
            k_tuned = np.zeros(len(h), dtype=bool)
            k_tuned[tuned[np.abs(tuned_z0 - z_ref) < w].ravel()] = True
            perfect = np.abs(hit_zc - z_ref) < w
            masks = {PAIRS: keep_mask(len(h), i, o, z0, z_ref, w), TRIPLETS: k_trip, TUNED: k_tuned,
                     PERFECT: perfect,
                     PERFECT_PAIR: perfect & on_pair, PERFECT_TRUE: np.abs(hit_zc - z_true) < w}
            if predictor:
                masks[MODEL] = np.abs(z_model - z_ref) < w
                masks[FIRST] = np.abs(z_first - z_ref) < w
                masks[MODEL_PAIR] = masks[MODEL] & on_pair
            for m, keep in masks.items():
                keep = keep & barrel
                counts[(m, w)] += [keep.sum(), barrel.sum(), (keep & hs).sum(), hs.sum(),
                                   (keep & hs_all).sum(), hs_all.sum(), (keep & hs_low).sum(), hs_low.sum()]
        if (k + 1) % 5 == 0:
            print(f"  {k + 1}/{len(events)} events", flush=True)
    rows_out = []
    for (m, w), (kept, total, hs_k, hs_n, hsa_k, hsa_n, hsl_k, hsl_n) in counts.items():
        lo, hi = clopper_pearson(hs_k, hs_n)
        alo, ahi = clopper_pearson(hsa_k, hsa_n)
        llo, lhi = clopper_pearson(hsl_k, hsl_n)
        rows_out.append({"method": m, "window_mm": w, "hits_kept": kept / total,
                         "hs_eff": hs_k / hs_n, "hs_eff_lo": lo, "hs_eff_hi": hi,
                         "hs_eff_all_pt": hsa_k / hsa_n, "hs_eff_all_pt_lo": alo, "hs_eff_all_pt_hi": ahi,
                         "hs_eff_low_pt": hsl_k / hsl_n, "hs_eff_low_pt_lo": llo, "hs_eff_low_pt_hi": lhi,
                         "n_hs": int(hs_n), "n_hs_all_pt": int(hsa_n), "n_hits": int(total)})
    s = np.array(share).sum(axis=0)
    summary = {"events": len(events), "hard_scatter_share": s[0] / s[1], "centre": "hard-scatter z from triplets",
               "hs_vertex_z": {k: _event_stats(v) for k, v in dz.items()}}
    if predictor:
        cat = {k: np.concatenate(v) for k, v in err.items()}
        summary["model_hit_z"] = {
            "hard_scatter": _err_stats(cat["hard_scatter"]),
            "pileup": _err_stats(cat["pileup"]),
            "by_pt_GeV": {f"{PT_BINS[b]:g}-{PT_BINS[b + 1]:g}": _err_stats(np.concatenate(err_pt[b])) for b in err_pt},
            "all_pt_gt1_before_veto": _err_stats(cat["all_pt_gt1_before_veto"]),
            "hard_scatter_hits_vetoed_as_noise": vetoed_hs[0] / max(vetoed_hs[1], 1),
            "note": "after the noise veto unless stated; all_pt_gt1_before_veto matches the training val metric"}
        summary["model"] = predictor.info
        summary["triplets_first_edges_per_event"] = float(np.mean(n_edges))
    summary["tuned_triplet_cuts"] = TUNED_CUTS
    return rows_out, summary


def plot(rows, summary, pt_min_eff, split, path):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, constrained_layout=True)
    methods = [m for m in PLOTTED if any(r["method"] == m for r in rows)]
    share = summary["hard_scatter_share"] * 100
    panels = [("hs_eff", f"Hard-scatter hits kept, pT > {pt_min_eff:g} GeV [%]"),
              ("hs_eff_all_pt", "Hard-scatter hits kept, all pT [%]")]
    for ax, (key, ylabel) in zip(axes, panels):
        for m in methods:
            color, marker, ls = STYLE[m]
            sel = sorted((r for r in rows if r["method"] == m), key=lambda r: r["window_mm"])
            x = [r["hits_kept"] * 100 for r in sel]
            y = [r[key] * 100 for r in sel]
            yerr = [[(r[key] - r[f"{key}_lo"]) * 100 for r in sel], [(r[f"{key}_hi"] - r[key]) * 100 for r in sel]]
            ax.errorbar(x, y, yerr=yerr, color=color, marker=marker, markersize=5, linewidth=2, linestyle=ls,
                        capsize=0, label=m, markeredgecolor="white", markeredgewidth=1)
        color, marker = SERIES_STYLE[4]
        ax.scatter([share], [100], s=70, color=color, marker=marker, edgecolor="white", zorder=5,
                   label="perfect identity (keep exactly the hard-scatter hits)")
        ax.set_xscale("log")
        ticks = [1, 2, 5, 10, 20, 50, 100]
        ax.set_xticks(ticks, [f"{t}%" for t in ticks])
        ax.set_xlabel("Hits kept for tracking  (less is better: less work)")
        ax.set_ylabel(ylabel)
        style_axes(ax)
    axes[0].set_title("TrackML, μ = 200: keep the interesting collision's hits, drop the rest", loc="left",
                      fontsize=11, color=INK)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    where = f"{summary['events']} {split} events" if split else f"{summary['events']} events"
    fig.text(0.01, -0.02, f"{where}, barrel pixel layers. Each curve sweeps the selection window "
             f"({WINDOWS[0]:g}-{WINDOWS[-1]:g} mm) around the hard-scatter z found from triplets "
             f"(within 0.5 mm of the truth in {summary['hs_vertex_z']['triplets']['within_0p5mm']} events). "
             f"Hard-scatter hits are {share:.1f}% of all hits. Error bars: 68% intervals.",
             fontsize=8, color=INK_MUTED, ha="left", va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="raw TrackML event directory")
    ap.add_argument("--split", choices=["train", "val", "test"], help="events of this split (from --manifest)")
    ap.add_argument("--manifest", default="configs/trackml_splits.json")
    ap.add_argument("--n-events", type=int, default=100, help="without --split: first N events")
    ap.add_argument("--checkpoint", help="trained model (scripts/trackml_train.py); adds the model curves")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32",
                    help="fp16: attention blocks in half precision (GPU only; softmax and z0 average stay fp32)")
    ap.add_argument("--pt-min-eff", type=float, default=1.0, help="left panel: hard-scatter hits above this pT")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    if args.split:
        events = [f"{e:09d}" for e in json.loads(Path(args.manifest).read_text())["splits"][args.split]["events"]]
    else:
        events = list_events(args.data)[:args.n_events]
    predictor = ModelPredictor(args.checkpoint, args.device, args.precision) if args.checkpoint else None
    rows, summary = run(args.data, events, args.pt_min_eff, predictor)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"args": vars(args), "summary": summary, "rows": rows}, indent=1))
    plot(rows, summary, args.pt_min_eff, args.split, args.out_png)
    print(json.dumps(summary, indent=1))
    print(f"-> {args.out_json}, {args.out_png}")


if __name__ == "__main__":
    main()
