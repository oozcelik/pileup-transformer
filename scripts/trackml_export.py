"""Export TrackML barrel-pixel hits with truth for model training.

Splits by event (never mixing hits of one event across splits). Each split is one
compressed .npz with concatenated per-hit arrays (see trackml.hit_arrays) plus
  event_offsets  hits of event k are rows event_offsets[k]:event_offsets[k+1]
  event_ids      TrackML event numbers
  hs_z           true z of the hard scatter, per event
A JSON manifest lists the events and counts per split.

  python scripts/trackml_export.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml \
      --out /eos/user/o/oozcelik/pileup-transformer/data/trackml_prepared \
      --manifest configs/trackml_splits.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pileup_tf.trackml import collision_id, hit_arrays, list_events, load_event


def collision_z(data_dir, event):
    p = pd.read_csv(Path(data_dir) / f"event{event}-particles.csv.gz")
    c = collision_id(p.particle_id)
    prim = (np.hypot(p.vx, p.vy) < 1.0).to_numpy()
    return pd.Series(p.vz.to_numpy()[prim]).groupby(c[prim]).median()


def export(data_dir, events, path):
    parts, offsets, hs_z = [], [0], []
    for ev in events:
        zc = collision_z(data_dir, ev)
        a = hit_arrays(load_event(data_dir, ev), zc)
        parts.append(a)
        offsets.append(offsets[-1] + len(a["x"]))
        hs_z.append(float(zc[1]))
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(path, **arrays, event_offsets=np.array(offsets, dtype=np.int64),
                        event_ids=np.array([int(e) for e in events]), hs_z=np.array(hs_z, dtype=np.float32))
    return {"events": [int(e) for e in events], "n_hits": int(offsets[-1]),
            "noise_fraction": float(arrays["noise"].mean()), "hard_fraction": float(arrays["hard"].mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", type=int, nargs=3, default=[70, 15, 15], help="events for train, val, test")
    args = ap.parse_args()

    events = list_events(args.data)
    n_train, n_val, n_test = args.split
    if n_train + n_val + n_test > len(events):
        raise SystemExit(f"only {len(events)} events available")
    splits = {"train": events[:n_train], "val": events[n_train:n_train + n_val],
              "test": events[n_train + n_val:n_train + n_val + n_test]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "TrackML train_1 (doi:10.5281/zenodo.4730167, CC-BY-4.0)",
                "hits": "barrel pixel layers (volume 8, layers 2/4/6/8)", "splits": {}}
    for name, evs in splits.items():
        info = export(args.data, evs, out / f"{name}.npz")
        manifest["splits"][name] = info
        print(f"{name}: {len(evs)} events, {info['n_hits']} hits, noise {info['noise_fraction']:.1%}, "
              f"hard scatter {info['hard_fraction']:.2%}", flush=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=1))
    print(f"-> {out}, {args.manifest}")


if __name__ == "__main__":
    main()
