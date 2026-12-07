"""Tune the classic seeding windows per mu (and per timing setting) to a fixed
efficiency, and freeze the result as YAML.

For every (mu, time setting) the grid of (tol_xy, dphi_max) is scanned on a
dedicated tuning sample (its own seed, disjoint from evaluation events).
Among settings with efficiency >= target, the one with the fewest accepted
triplets per event is chosen (deterministic throughput proxy; ghost rate breaks
ties). If no setting reaches the target, the most efficient one is kept and
flagged with target_reached: false.

  python scripts/tune_classic.py --target-eff 0.99 --out configs/tuned/classic_eff99.yaml
"""

import argparse
import copy
import itertools
import math
from dataclasses import asdict
from pathlib import Path

import yaml

from pileup_tf.config import load_config
from pileup_tf.evaluate import run_classic, series_label, timing_variants
from pileup_tf.generator import generate_events


def tune(cfg, mus, sigma_ts, grid, target, seed, min_particles):
    settings = []
    for mu in mus:
        cfg_mu = copy.deepcopy(cfg)
        cfg_mu.physics.mu = mu
        # enough events for ~min_particles reconstructible particles (~87 % of generated)
        n_events = max(20, math.ceil(min_particles / (0.87 * cfg.physics.mult_mean * mu)))
        tables = generate_events(cfg_mu, n_events, seed)
        for sigma_t, use_time, t, c in timing_variants(tables, cfg_mu, sigma_ts, seed):
            trials = []
            for tol, dphi in itertools.product(grid["tol_xy"], grid["dphi_max"]):
                c_try = copy.deepcopy(c)
                c_try.seeding.tol_xy, c_try.seeding.dphi_max = tol, dphi
                s = run_classic(t, c_try, use_time)
                trials.append((c_try.seeding, s))
            passing = [tr for tr in trials if tr[1]["efficiency"]["value"] >= target]
            if passing:
                best = min(passing, key=lambda tr: (tr[1]["triplets_per_event"], tr[1]["ghost_rate"]["value"]))
            else:
                best = max(trials, key=lambda tr: tr[1]["efficiency"]["value"])
            seeding, s = best
            entry = {
                "mu": float(mu),
                "sigma_t": sigma_t,
                "time_cut": use_time,
                "seeding": asdict(seeding),
                "tuning": {
                    "target_reached": bool(passing),
                    # chosen at the tightest grid value: the optimum may lie outside the grid
                    "at_grid_edge": seeding.tol_xy == min(grid["tol_xy"]) or seeding.dphi_max == min(grid["dphi_max"]),
                    "n_events": n_events,
                    "efficiency": round(s["efficiency"]["value"], 5),
                    "ghost_rate": round(s["ghost_rate"]["value"], 5),
                    "triplets_per_event": round(s["triplets_per_event"], 1),
                    "ms_per_event": round(s["ms_per_event"]["value"], 2),
                },
            }
            settings.append(entry)
            print(f"mu={mu:>4g}  {series_label(sigma_t):<24} tol={seeding.tol_xy:<4g} dphi={seeding.dphi_max:<5g} "
                  f"eff={s['efficiency']['value']:.4f} ghost={s['ghost_rate']['value']:.4f} "
                  f"triplets/ev={s['triplets_per_event']:.0f}{'' if passing else '  TARGET NOT REACHED'}",
                  flush=True)
    return settings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML overrides")
    ap.add_argument("--mus", type=float, nargs="+", default=[1, 5, 10, 20, 40])
    ap.add_argument("--sigma-ts", type=float, nargs="+", default=[0.020, 0.040, 0.080], help="ns")
    ap.add_argument("--tol-xy", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.6, 0.8])
    ap.add_argument("--dphi-max", type=float, nargs="+", default=[0.01, 0.015, 0.02, 0.03, 0.05])
    ap.add_argument("--target-eff", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=1000, help="tuning sample seed; keep disjoint from evaluation")
    ap.add_argument("--min-particles", type=int, default=20000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    grid = {"tol_xy": args.tol_xy, "dphi_max": args.dphi_max}
    settings = tune(cfg, args.mus, args.sigma_ts, grid, args.target_eff, args.seed, args.min_particles)
    doc = {"target_efficiency": args.target_eff, "tuning_seed": args.seed, "grid": grid,
           "base_config": args.config, "settings": settings}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
