"""Trigger question on TrackML: keep the hard-scatter hits, drop the rest.

For barrel pixel hits, sweep the selection window and score:
  x: fraction of all hits kept (less is less tracking work)
  y: fraction of hard-scatter hits kept, from particles with pT > 1 GeV
Methods:
  pairs        non-ML: hit pairs pointing to the hard-scatter z found from pairs
  triplets     non-ML: three aligned hits pointing to the hard-scatter z found from triplets
  perfect collision position   headroom: each hit's true collision z (what a perfect
                               per-hit z0 estimate would give); limited by how densely
                               TrackML packs its collisions
  perfect identity             keep exactly the hard-scatter hits

  python scripts/trackml_baseline.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml \
      --out-json docs/bench/trackml_baseline.json --out-png docs/trackml_baseline.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pileup_tf.metrics import clopper_pearson  # noqa: E402
from pileup_tf.plotting import INK, INK_MUTED, RC, SERIES_STYLE, style_axes  # noqa: E402
from pileup_tf.trackml import (BARREL_PIXEL_VOLUME, collision_id, hard_scatter_z, keep_mask,  # noqa: E402
                               layer_pairs, layer_triplets, list_events, load_event)

WINDOWS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
METHODS = ["pairs (non-ML)", "triplets (non-ML)", "perfect collision position (headroom)"]


def collision_z(data_dir, event):
    p = pd.read_csv(Path(data_dir) / f"event{event}-particles.csv.gz")
    c = collision_id(p.particle_id)
    prim = (np.hypot(p.vx, p.vy) < 1.0).to_numpy()
    return pd.Series(p.vz.to_numpy()[prim]).groupby(c[prim]).median()


def run(data_dir, events, pt_min_eff):
    counts = {(m, w): np.zeros(4, dtype=np.int64) for m in METHODS for w in WINDOWS}
    dz, share = {"pairs": [], "triplets": []}, []
    for k, ev in enumerate(events):
        h = load_event(data_dir, ev)
        zc = collision_z(data_dir, ev)
        z_true = float(zc[1])
        i, o, z0, pt = layer_pairs(h)
        trip, tz0, tpt = layer_triplets(h)
        z_pairs, z_trip = hard_scatter_z(z0, pt), hard_scatter_z(tz0, tpt)
        dz["pairs"].append(z_pairs - z_true)
        dz["triplets"].append(z_trip - z_true)
        barrel = (h.volume_id == BARREL_PIXEL_VOLUME).to_numpy()
        hs = barrel & h.hard.to_numpy() & (h.pt.to_numpy() > pt_min_eff)
        share.append([(barrel & h.hard.to_numpy()).sum(), barrel.sum()])
        hit_zc = zc.reindex(h.collision.to_numpy()).to_numpy()
        for w in WINDOWS:
            k_trip = np.zeros(len(h), dtype=bool)
            k_trip[trip[np.abs(tz0 - z_trip) < w].ravel()] = True
            masks = {METHODS[0]: keep_mask(len(h), i, o, z0, z_pairs, w), METHODS[1]: k_trip,
                     METHODS[2]: np.abs(hit_zc - z_true) < w}
            for m, keep in masks.items():
                counts[(m, w)] += [(keep & barrel).sum(), barrel.sum(), (keep & hs).sum(), hs.sum()]
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(events)} events", flush=True)
    rows = []
    for (m, w), (kept, total, hs_kept, hs_total) in counts.items():
        lo, hi = clopper_pearson(hs_kept, hs_total)
        rows.append({"method": m, "window_mm": w, "hits_kept": kept / total, "hs_eff": hs_kept / hs_total,
                     "hs_eff_lo": lo, "hs_eff_hi": hi, "n_hs": int(hs_total), "n_hits": int(total)})
    s = np.array(share).sum(axis=0)
    summary = {"events": len(events), "hard_scatter_share": s[0] / s[1],
               **{f"hs_z_err_median_mm_{k}": float(np.median(np.abs(v))) for k, v in dz.items()},
               **{f"hs_z_within_0p5mm_{k}": float(np.mean(np.abs(np.array(v)) < 0.5)) for k, v in dz.items()}}
    return rows, summary


def plot(rows, summary, pt_min_eff, path):
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
    for m, (color, marker) in zip(METHODS, SERIES_STYLE):
        sel = sorted((r for r in rows if r["method"] == m), key=lambda r: r["window_mm"])
        x = [r["hits_kept"] * 100 for r in sel]
        y = [r["hs_eff"] * 100 for r in sel]
        yerr = [[(r["hs_eff"] - r["hs_eff_lo"]) * 100 for r in sel], [(r["hs_eff_hi"] - r["hs_eff"]) * 100 for r in sel]]
        ax.errorbar(x, y, yerr=yerr, color=color, marker=marker, markersize=6, linewidth=2, capsize=0,
                    label=m, markeredgecolor="white", markeredgewidth=1)
    share = summary["hard_scatter_share"] * 100
    color, marker = SERIES_STYLE[3]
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
    fig.text(0.01, -0.02, f"{summary['events']} events, barrel pixel layers. Each curve sweeps the selection window "
             f"({WINDOWS[0]:g}-{WINDOWS[-1]:g} mm). Hard-scatter hits are {share:.1f}% of all hits. "
             "Error bars: 68% intervals.", fontsize=8, color=INK_MUTED, ha="left", va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-events", type=int, default=100)
    ap.add_argument("--pt-min-eff", type=float, default=1.0, help="hard-scatter hits counted from particles above this pT")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    events = list_events(args.data)[:args.n_events]
    rows, summary = run(args.data, events, args.pt_min_eff)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"args": vars(args), "summary": summary, "rows": rows}, indent=1))
    plot(rows, summary, args.pt_min_eff, args.out_png)
    print(json.dumps(summary, indent=1))
    print(f"-> {args.out_json}, {args.out_png}")


if __name__ == "__main__":
    main()
