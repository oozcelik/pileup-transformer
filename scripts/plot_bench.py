"""Summary figure of the CPU/GPU timing check (from committed benchmark JSON).

  python scripts/plot_bench.py --small docs/bench/swan_small.json --default docs/bench/swan.json \
      --out docs/bench_timing_mu40.png
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pileup_tf.plotting import INK, INK_MUTED, RC, SERIES_STYLE, style_axes  # noqa: E402


def pick(rows, device, batch):
    return {r["tol_xy"]: r for r in rows if r["device"] == device and r["batch"] == batch}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small", required=True, help="bench JSON of the small model (cpu + cuda)")
    ap.add_argument("--default", required=True, help="bench JSON of the default model (cuda)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    small, default = json.load(open(args.small)), json.load(open(args.default))
    b = args.batch
    s_cpu, s_gpu = pick(small["rows"], "cpu", b), pick(small["rows"], "cuda", b)
    d_gpu = pick(default["rows"], "cuda", b)
    tols = sorted(s_cpu)
    x = list(range(len(tols)))
    labels = [f"{t:g} mm" + ("\n(tuned)" if i == 0 else "") for i, t in enumerate(tols)]
    k_small, k_default = small["n_params"] // 1000, default["n_params"] // 1000

    plt.rcParams.update(RC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    series = [
        ("Classic (CPU, NumPy)", [s_cpu[t]["classic_ms"] for t in tols], [s_cpu[t]["classic_ms_err"] for t in tols]),
        (f"Classic + {k_small}k filter (CPU, 1 core)", [s_cpu[t]["hybrid_ms"] for t in tols], None),
        (f"Classic + {k_small}k filter (GPU)", [s_gpu[t]["hybrid_ms"] for t in tols], None),
        (f"Classic + {k_default}k filter (GPU)", [d_gpu[t]["hybrid_ms"] for t in tols], None),
    ]
    for (name, y, err), (color, marker) in zip(series, SERIES_STYLE):
        ax1.errorbar(x, y, yerr=err, color=color, marker=marker, markersize=7, linewidth=2, capsize=0,
                     label=name, markeredgecolor="white", markeredgewidth=1)
    tuned = s_cpu[tols[0]]["classic_ms"]
    ax1.axhline(tuned, color=INK_MUTED, linewidth=1, linestyle="--")
    ax1.annotate(f"tuned classic: {tuned:.0f} ms", (x[0], tuned), xytext=(6, -8), textcoords="offset points",
                 ha="left", va="top", color=INK_MUTED, fontsize=9)
    ax1.set_xticks(x, labels)
    ax1.set_xlabel("Seeding search window (opened to recover low-momentum tracks)")
    ax1.set_ylim(0, None)
    ax1.set_title("Total seeding time per event, μ = 40 [ms]", loc="left", fontsize=11, color=INK)
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    style_axes(ax1)

    mid = tols[1]
    bars = [
        (f"{k_small}k model, GPU", s_gpu[mid]["model_ms"], SERIES_STYLE[2][0]),
        (f"{k_default}k model, GPU", d_gpu[mid]["model_ms"], SERIES_STYLE[3][0]),
        (f"{k_small}k model, CPU (1 core)", s_cpu[mid]["model_ms"], SERIES_STYLE[1][0]),
    ]
    saving = s_cpu[mid]["saving_ms"]
    y = list(range(len(bars)))[::-1]
    ax2.barh(y, [v for _, v, _ in bars], color=[c for _, _, c in bars], height=0.55)
    for yi, (_, v, _) in zip(y, bars):
        ax2.annotate(f"{v:.1f} ms", (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                     color=INK, fontsize=9)
    ax2.axvline(saving, color=INK_MUTED, linewidth=1, linestyle="--")
    ax2.annotate(f"max. time a filter\ncan save: {saving:.0f} ms", (saving, (y[0] + y[1]) / 2), xytext=(5, 0),
                 textcoords="offset points", va="center", color=INK_MUTED, fontsize=9)
    ax2.set_yticks(y, [n for n, _, _ in bars])
    ax2.set_xlim(0, max(v for _, v, _ in bars) * 1.25)
    ax2.set_title(f"Filter cost per event at {mid:g} mm [ms]", loc="left", fontsize=11, color=INK)
    style_axes(ax2)

    hw = small["hardware"]
    fig.text(0.01, -0.02, f"Untrained filter (timing only), end to end incl. host↔device copies, batch {b}, "
             f"64 events. CPU: {hw['cpu']}, 1 thread. GPU: {hw.get('gpu', 'n/a')} (MIG slice ≈ 2/7 of an A100).",
             fontsize=8, color=INK_MUTED, ha="left", va="top")
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
