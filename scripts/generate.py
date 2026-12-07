"""Generate toy events and save them as .npz.

  python scripts/generate.py --mu 20 --n-events 500 --out data/mu20.npz
"""

import argparse

from pileup_tf.config import load_config
from pileup_tf.generator import generate_events
from pileup_tf.io import save_events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML overrides (default: built-in reference setup)")
    ap.add_argument("--mu", type=float, help="mean number of collisions per crossing")
    ap.add_argument("--sigma-t", type=float, help="per-hit time resolution in ns (<= 0: no timing)")
    ap.add_argument("--n-events", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mu is not None:
        cfg.physics.mu = args.mu
    if args.sigma_t is not None:
        cfg.response.sigma_t = args.sigma_t

    tables = generate_events(cfg, args.n_events, args.seed)
    save_events(args.out, tables, cfg)
    print(f"{args.n_events} events, {len(tables['hits'])} hits, {len(tables['particles'])} particles -> {args.out}")


if __name__ == "__main__":
    main()
