"""Train the per-hit collision-position model on TrackML (barrel pixel hits).

Reads train.npz / val.npz from scripts/trackml_export.py, builds the hit-pair
graph of every event once, trains one event per step, and evaluates the
validation events after each epoch. The checkpoint with the best validation
score (share of pT > 1 GeV hits whose estimated collision z is within 0.5 mm of
the truth) is kept.

  python scripts/trackml_train.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml_prepared \
      --out outputs/trackml_model --epochs 20
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pileup_tf.model.hit_graph import HitCollisionModel, build_graph, loss_fn, to_torch

FIELDS = ("x", "y", "z", "r", "phi", "layer", "z_coll", "noise", "pt", "hard")


def load_split(path, max_events=None):
    """One (graph, truth) pair per event, graphs built once (numpy)."""
    d = np.load(path)
    off = d["event_offsets"]
    n = len(off) - 1 if max_events is None else min(max_events, len(off) - 1)
    events = []
    for k in range(n):
        s = slice(off[k], off[k + 1])
        arr = {f: d[f][s] for f in FIELDS}
        events.append((build_graph(arr), arr))
    return events


def evaluate(model, events, device):
    model.eval()
    errs, losses = [], []
    with torch.inference_mode():
        for g, arr in events:
            t = to_torch(g, device)
            mu, log_sigma, noise = model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])
            z_true = torch.from_numpy(arr["z_coll"]).to(device)
            loss, _ = loss_fn(mu, log_sigma, noise, z_true, torch.from_numpy(arr["noise"]).to(device))
            losses.append(float(loss))
            sel = np.isfinite(arr["z_coll"]) & (arr["pt"] > 1.0)
            errs.append(np.abs(mu.cpu().numpy()[sel] - arr["z_coll"][sel]))
    e = np.concatenate(errs)
    return {"loss": float(np.mean(losses)), "within_0p5mm": float(np.mean(e < 0.5)),
            "within_0p2mm": float(np.mean(e < 0.2)), "median_err_mm": float(np.median(e))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with train.npz and val.npz")
    ap.add_argument("--out", default="outputs/trackml_model")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--max-train-events", type=int)
    ap.add_argument("--max-val-events", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: torch default)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train = load_split(Path(args.data) / "train.npz", args.max_train_events)
    val = load_split(Path(args.data) / "val.npz", args.max_val_events)
    print(f"{len(train)} train / {len(val)} val events, graphs built in {time.time() - t0:.0f} s, device {device}",
          flush=True)

    model = HitCollisionModel(args.d, args.blocks, args.heads).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train))
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tr = time.time(), []
        for k in rng.permutation(len(train)):
            g, arr = train[k]
            t = to_torch(g, device)
            mu, log_sigma, noise = model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])
            loss, _ = loss_fn(mu, log_sigma, noise, torch.from_numpy(arr["z_coll"]).to(device),
                              torch.from_numpy(arr["noise"]).to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr.append(float(loss.detach()))
        m = evaluate(model, val, device)
        m.update(epoch=epoch, train_loss=float(np.mean(tr)), seconds=round(time.time() - t0, 1))
        history.append(m)
        print(json.dumps(m), flush=True)
        if m["within_0p5mm"] > best:
            best = m["within_0p5mm"]
            torch.save({"state_dict": model.state_dict(), "args": vars(args), "n_params": n_params,
                        "epoch": epoch, "val": m}, out / "best.pt")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "n_params": n_params, "history": history},
                                                 indent=1))
    print(f"best validation share within 0.5 mm: {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
