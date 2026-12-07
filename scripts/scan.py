"""Scan pileup and time resolution with the classic seeder.

For each mu one set of events is generated; the same events are then
re-smeared for every time resolution, so the curves differ only by timing.

  python scripts/scan.py --n-events 200 --out-dir outputs/scan
"""

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import yaml  # noqa: E402

from pileup_tf.config import Seeding, load_config  # noqa: E402
from pileup_tf.evaluate import run_classic, series_label, timing_variants  # noqa: E402
from pileup_tf.generator import generate_events  # noqa: E402
from pileup_tf.plotting import INK, RC, SERIES_STYLE, style_axes  # noqa: E402


def tuned_seeding(tuned, mu, sigma_t):
    """Frozen seeding cuts for (mu, sigma_t) from a tune_classic.py output."""
    for e in tuned["settings"]:
        same_t = (e["sigma_t"] is None and sigma_t is None) or (
            e["sigma_t"] is not None and sigma_t is not None and abs(e["sigma_t"] - sigma_t) < 1e-9)
        if abs(e["mu"] - mu) < 1e-9 and same_t:
            return Seeding(**e["seeding"])
    raise KeyError(f"no tuned seeding for mu={mu}, sigma_t={sigma_t}; rerun tune_classic.py with these values")


def run_scan(cfg, mus, sigma_ts, n_events, seed, tuned=None):
    rows = []
    for mu in mus:
        cfg_mu = copy.deepcopy(cfg)
        cfg_mu.physics.mu = mu
        tables = generate_events(cfg_mu, n_events, seed)
        for sigma_t, use_time, t, c in timing_variants(tables, cfg_mu, sigma_ts, seed):
            if tuned is not None:
                c = copy.deepcopy(c)
                c.seeding = tuned_seeding(tuned, mu, sigma_t)
            s = run_classic(t, c, use_time)
            label = series_label(sigma_t)
            rows.append({"mu": mu, "series": label, "sigma_t": sigma_t, **s})
            print(f"mu={mu:>4g}  {label:<24} eff={s['efficiency']['value']:.4f} "
                  f"ghost={s['ghost_rate']['value']:.4f} triplets/ev={s['triplets_per_event']:.0f} "
                  f"ms/ev={s['ms_per_event']['value']:.1f}", flush=True)
    return rows


def write_table(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mu", "series", "efficiency", "eff_lo", "eff_hi", "efficiency_displaced", "eff_displaced_lo",
                    "eff_displaced_hi", "ghost_rate", "ghost_lo", "ghost_hi", "clone_rate",
                    "doublets_kept_per_event", "triplets_per_event", "ms_per_event", "ms_err"])
        for r in rows:
            e, g, d = r["efficiency"], r["ghost_rate"], r["efficiency_displaced"]
            w.writerow([r["mu"], r["series"], e["value"], e["lo"], e["hi"], d["value"], d["lo"], d["hi"],
                        g["value"], g["lo"], g["hi"], r["clone_rate"]["value"], r["doublets_kept_per_event"],
                        r["triplets_per_event"], r["ms_per_event"]["value"], r["ms_per_event"]["err"]])


def plot(rows, path):
    series = list(dict.fromkeys(r["series"] for r in rows))
    has_displaced = any(r.get("efficiency_displaced", {}).get("n", 0) for r in rows)
    panels = [
        ("efficiency", "Efficiency (reconstructible)", False),
        ("ghost_rate", "Ghost rate", False),
        ("efficiency_displaced", "Efficiency, displaced tracks", False) if has_displaced
        else ("doublets_kept_per_event", "Doublets passing cuts / event", True),
        ("ms_per_event", "Seeding time / event [ms]", True),
    ]
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for ax, (key, title, log) in zip(axes.flat, panels):
        for k, name in enumerate(series):
            color, marker = SERIES_STYLE[k % len(SERIES_STYLE)]
            sel = [r for r in rows if r["series"] == name]
            mu = [r["mu"] for r in sel]
            v = [r[key]["value"] if isinstance(r[key], dict) else r[key] for r in sel]
            if key in ("efficiency", "ghost_rate", "efficiency_displaced"):
                yerr = [[x - r[key]["lo"] for x, r in zip(v, sel)], [r[key]["hi"] - x for x, r in zip(v, sel)]]
            elif key == "ms_per_event":
                yerr = [r[key]["err"] for r in sel]
            else:
                yerr = None
            ax.errorbar(mu, v, yerr=yerr, color=color, marker=marker, markersize=6, linewidth=2,
                        capsize=0, label=name, markeredgecolor="white", markeredgewidth=1)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("μ (collisions per crossing)")
        if log:
            ax.set_yscale("log")
        style_axes(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(series), frameon=False)
    fig.savefig(path, dpi=150)
    fig.savefig(Path(path).with_suffix(".pdf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML overrides")
    ap.add_argument("--mus", type=float, nargs="+", default=[1, 5, 10, 20, 40])
    ap.add_argument("--sigma-ts", type=float, nargs="+", default=[0.020, 0.040, 0.080], help="ns")
    ap.add_argument("--n-events", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tuned", help="frozen per-mu seeding cuts from tune_classic.py")
    ap.add_argument("--out-dir", default="outputs/scan")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    tuned = yaml.safe_load(Path(args.tuned).read_text()) if args.tuned else None
    rows = run_scan(cfg, args.mus, args.sigma_ts, args.n_events, args.seed, tuned)
    (out / "results.json").write_text(json.dumps(
        {"config": cfg.to_dict(), "tuned": args.tuned, "seed": args.seed, "rows": rows}, indent=2))
    write_table(rows, out / "results.csv")
    plot(rows, out / "scan.png")
    print(f"-> {out}/results.json, results.csv, scan.png, scan.pdf")


if __name__ == "__main__":
    main()
