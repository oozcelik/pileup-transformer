"""Headline figure for the README: interesting hits kept at a fixed budget of hits.

Reads the per-window rows of scripts/trackml_eval.py (no re-run needed) and reads each
method's curve at fixed shares of all hits kept (interpolated in log(share), as the
curves are plotted). Three panels: hard-scatter hits of all pT, from slow particles
(pT < 0.5 GeV) and from fast ones (pT > 1 GeV). Bars: triplets (classic, cuts retuned on the
validation events), the trained model on its full graph and on the triplet-first graph,
and perfect per-hit positions (headroom, hatched).

  python scripts/trackml_headline.py --in-json docs/bench/trackml_eval.json --out-png docs/trackml_headline.png
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pileup_tf.plotting import INK, INK_MUTED, RC, SERIES_STYLE, style_axes  # noqa: E402

METHODS = [("triplets, retuned (non-ML)", "classic method (triplets, tuned)", SERIES_STYLE[1][0], None),
           ("transformer (this project)", "this project's model", SERIES_STYLE[2][0], None),
           ("transformer, triplets first", "model, triplets first (30× fewer links)", SERIES_STYLE[0][0], None),
           ("perfect collision position (headroom)", "perfect positions (ceiling)", SERIES_STYLE[3][0], "///")]
BUDGETS = [0.05, 0.10, 0.20]


def at_budget(rows, method, key, budget):
    """Efficiency at a share of hits kept, interpolated in log(share); None if outside the curve."""
    r = sorted((x for x in rows if x["method"] == method), key=lambda x: x["hits_kept"])
    x = np.log([p["hits_kept"] for p in r])
    y = [p[key] for p in r]
    if not x[0] <= np.log(budget) <= x[-1]:
        return None
    return float(np.interp(np.log(budget), x, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-json", default="docs/bench/trackml_eval.json")
    ap.add_argument("--out-png", default="docs/trackml_headline.png")
    args = ap.parse_args()
    d = json.load(open(args.in_json))
    rows, n_events = d["rows"], d["summary"]["events"]

    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, constrained_layout=True)
    panels = [("hs_eff_all_pt", "All particles"), ("hs_eff_low_pt", "Slow particles (pT < 0.5 GeV)"),
              ("hs_eff", "Fast particles (pT > 1 GeV)")]
    width, gap = 0.2, 0.02
    table = {}
    for ax, (key, title) in zip(axes, panels):
        for j, (method, label, color, hatch) in enumerate(METHODS):
            vals = [at_budget(rows, method, key, b) for b in BUDGETS]
            table[(key, label)] = vals
            xs = np.arange(len(BUDGETS)) + (j - (len(METHODS) - 1) / 2) * (width + gap)
            for x, v in zip(xs, vals):
                if v is None:
                    continue
                ax.bar(x, 100 * v, width, color="white" if hatch else color, edgecolor=color, hatch=hatch,
                       linewidth=1.2 if hatch else 0, label=label if x == xs[0] else None)
                ax.text(x, 100 * v + 1.5, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(BUDGETS)), [f"keep {100 * b:.0f}% of hits" for b in BUDGETS])
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(0, 118)
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(axis="x", length=0)
        style_axes(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Interesting collision's hits kept [%]")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("TrackML, 200 collisions per crossing: how many of the interesting collision's hits survive "
                 "a fixed hit budget", x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.03, f"{n_events} test events, barrel pixel layers. Read off the curves of docs/trackml_eval.png "
             "at fixed shares of all hits kept. Higher is better.", fontsize=8, color=INK_MUTED, ha="left", va="top")
    fig.savefig(args.out_png, dpi=150, bbox_inches="tight")
    for (key, label), vals in table.items():
        print(f"{key:14s} {label:40s} " + "  ".join("  -  " if v is None else f"{100 * v:5.1f}" for v in vals))
    print(f"-> {args.out_png}")


if __name__ == "__main__":
    main()
