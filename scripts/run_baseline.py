"""Run the classic seeder on a generated file and print/save the metrics.

  python scripts/run_baseline.py --in data/mu20.npz --time-cut on --out outputs/mu20_time.json
"""

import argparse
import json
from pathlib import Path

from pileup_tf.config import load_config
from pileup_tf.evaluate import run_classic
from pileup_tf.io import load_events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--time-cut", choices=["on", "off"], default="off")
    ap.add_argument("--seeding-config", help="YAML whose 'seeding' section replaces the file's seeding cuts")
    ap.add_argument("--out", help="write the metrics as JSON")
    args = ap.parse_args()

    tables, cfg = load_events(args.inp)
    if args.seeding_config:
        cfg.seeding = load_config(args.seeding_config).seeding
    summary = run_classic(tables, cfg, use_time=args.time_cut == "on")
    summary.update(mu=cfg.physics.mu, sigma_t=cfg.response.sigma_t, time_cut=args.time_cut == "on")

    e, g = summary["efficiency"], summary["ghost_rate"]
    print(f"mu={cfg.physics.mu:g}  sigma_t={cfg.response.sigma_t * 1e3:.0f} ps  time cut {args.time_cut}")
    print(f"  efficiency  {e['value']:.4f}  [{e['lo']:.4f}, {e['hi']:.4f}]")
    print(f"  ghost rate  {g['value']:.4f}  [{g['lo']:.4f}, {g['hi']:.4f}]")
    print(f"  triplets/ev {summary['triplets_per_event']:.0f}   "
          f"time/ev {summary['ms_per_event']['value']:.1f} +- {summary['ms_per_event']['err']:.1f} ms")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
