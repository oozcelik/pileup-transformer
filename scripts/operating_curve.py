"""Operating curves: efficiency vs ghost rate as the seeding windows open.

Runs the reference seeder on the same evaluation events for several methods,
along a path of increasingly wide (tol_xy, dphi_max) windows:
  no timing             search-by-triplet alone
  20 ps hit-time cut    the classic way to use timing
  z0 estimate (5 mm)    per-hit collision position, no timing: truth smeared by
                        5 mm, a stand-in for the learned model's target
  perfect collision     per-hit collision from truth: the upper bound

  python scripts/operating_curve.py --config configs/benchmark.yaml --mu 40 --n-events 50 \
      --out-json docs/bench/operating_curve_mu40.json --out-png docs/operating_curve_mu40.png
  # redraw the figure from the saved results, without re-running:
  python scripts/operating_curve.py --replot docs/bench/operating_curve_mu40.json --out-png docs/operating_curve_mu40.png
"""

import argparse
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pileup_tf.config import load_config  # noqa: E402
from pileup_tf.evaluate import run_classic, truth_hit_vertex  # noqa: E402
from pileup_tf.generator import generate_events, smear_time  # noqa: E402
from pileup_tf.plotting import INK, INK_MUTED, RC, SERIES_STYLE, style_axes  # noqa: E402

WINDOWS = [(0.12, 0.005), (0.16, 0.005), (0.2, 0.01), (0.3, 0.01), (0.4, 0.015),
           (0.5, 0.02), (0.6, 0.03), (0.8, 0.04), (1.0, 0.06)]


def methods(cfg, sigma_t, z_res):
    """(label, use_time, sigma_t of the hits, hit-vertex factory, (dz, dt) windows)."""
    k = 3 * np.sqrt(2)
    return [
        ("No timing", False, None, None, None),
        (f"{sigma_t * 1e3:.0f} ps hit-time cut", True, sigma_t, None, None),
        (f"z₀ from truth smeared by ±{z_res:g} mm, no timing (stand-in for the model)", False, None,
         truth_hit_vertex(cfg, z_res, 0.0), (k * z_res, np.inf)),
        ("Perfect collision information", False, None, truth_hit_vertex(cfg), (1e-3, 1e-3)),
    ]


def run(cfg, tables, sigma_t, z_res, seed):
    rows = []
    timed = {**tables, "hits": smear_time(tables["hits"], sigma_t, seed)}
    for label, use_time, st, make_vertex, cuts in methods(cfg, sigma_t, z_res):
        for tol, dphi in WINDOWS:
            c = copy.deepcopy(cfg)
            c.seeding.tol_xy, c.seeding.dphi_max = tol, dphi
            if st is not None:
                c.response.sigma_t = st
            if cuts is not None:
                c.seeding.vertex_dz_max, c.seeding.vertex_dt_max = cuts
            s = run_classic(timed if use_time else tables, c, use_time, make_hit_vertex=make_vertex)
            rows.append({"method": label, "tol_xy": tol, "dphi_max": dphi, **s})
            print(f"{label:<45} tol={tol:<4} eff={s['efficiency']['value']:.4f} "
                  f"displaced={s['efficiency_displaced']['value']:.3f} ghost={s['ghost_rate']['value']:.4f} "
                  f"ms={s['ms_per_event']['value']:.1f}", flush=True)
    return rows


# labels of results saved before the legend was reworded
RENAMED = {"z₀ estimate ±5 mm, no timing (model target)": "z₀ from truth smeared by ±5 mm, no timing "
           "(stand-in for the model)"}


def plot(rows, mu, n_events, path):
    """Three panels against the search-window size: efficiency, displaced-track
    efficiency, ghost rate. One line per method."""
    plt.rcParams.update(RC)
    rows = [{**r, "method": RENAMED.get(r["method"], r["method"])} for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    names = list(dict.fromkeys(r["method"] for r in rows))
    panels = (("efficiency", "Efficiency, all tracks [%]", "higher is better"),
              ("efficiency_displaced", "Efficiency, displaced tracks [%]", "higher is better"),
              ("ghost_rate", "Ghost rate [%]", "lower is better"))
    for ax, (key, title, hint) in zip(axes, panels):
        for name, (color, marker) in zip(names, SERIES_STYLE):
            sel = [r for r in rows if r["method"] == name]
            x = [r["tol_xy"] for r in sel]
            y = [r[key]["value"] * 100 for r in sel]
            yerr = [[(r[key]["value"] - r[key]["lo"]) * 100 for r in sel],
                    [(r[key]["hi"] - r[key]["value"]) * 100 for r in sel]]
            ax.errorbar(x, y, yerr=yerr, color=color, marker=marker, markersize=6, linewidth=2, capsize=0,
                        label=name, markeredgecolor="white", markeredgewidth=1)
        if key == "ghost_rate":
            # linear near zero (perfect information can reach 0 ghosts), logarithmic above
            ax.set_yscale("symlog", linthresh=0.01, linscale=0.4)
            ticks = [0, 0.01, 0.03, 0.1, 0.3, 1]
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.set_ylim(-0.002, None)
            ax.axhline(0.01, color=INK_MUTED, linewidth=0.8, linestyle=":")  # where the scale changes
        ax.set_xlabel("Search window (tol) [mm]  →  wider")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.text(0.99, 0.02, hint, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK_MUTED)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=9)
    fig.text(0.01, -0.02, f"μ = {mu:g}, {n_events} evaluation events, search-by-triplet seeding on the benchmark "
             "setup. The azimuth window opens together with tol (0.005 → 0.06 rad). Error bars: 68% intervals; "
             "at 0.01% ghosts the sample holds only ~5 ghost tracks.\nGhost-rate axis: logarithmic above the "
             "dotted line at 0.01%, linear below it, so that 0 fits.",
             fontsize=8, color=INK_MUTED, ha="left", va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--mu", type=float, default=40)
    ap.add_argument("--n-events", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1, help="evaluation seed")
    ap.add_argument("--sigma-t", type=float, default=0.020, help="hit time resolution for the time-cut curve [ns]")
    ap.add_argument("--z-res", type=float, default=5.0, help="z0 resolution of the stand-in model [mm]")
    ap.add_argument("--out-json")
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--replot", help="redraw from a saved --out-json file instead of running")
    args = ap.parse_args()

    if args.replot:
        saved = json.loads(Path(args.replot).read_text())
        plot(saved["rows"], saved["args"]["mu"], saved["args"]["n_events"], args.out_png)
        print(f"-> {args.out_png}")
        return
    if not args.out_json:
        ap.error("--out-json is required unless --replot is given")

    cfg = load_config(args.config)
    cfg.physics.mu = args.mu
    tables = generate_events(cfg, args.n_events, args.seed)
    rows = run(cfg, tables, args.sigma_t, args.z_res, args.seed)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"args": vars(args), "windows": WINDOWS, "rows": rows}, indent=1))
    plot(rows, args.mu, args.n_events, args.out_png)
    print(f"-> {args.out_json}, {args.out_png}")


if __name__ == "__main__":
    main()
