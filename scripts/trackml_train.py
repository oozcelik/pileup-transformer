"""Train the per-hit collision-position model on TrackML (barrel pixel hits).

Reads train.npz / val.npz from scripts/trackml_export.py, builds the hit-pair
graph of every event once, trains one event per step, and evaluates the
validation events after each epoch. The checkpoint with the best validation
score (share of all real hits, any pT, whose estimated collision z is within
0.5 mm of the truth) is kept. The log also has the pT > 1 GeV share
("within_0p5mm", as in earlier runs) and the share per pT bin.

The graph joins hits whose bend fits pT >= --graph-pt-min. Hits of tracks below
it get no edge to their own track-mates, so their z cannot be found: 0.5 GeV
leaves ~38% of pT < 0.5 GeV hits with a usable edge, 0.2 GeV ~71% (2.4x the edges).

Memory: with --sectors N each training step sees one azimuth sector (2 pi / N wide,
plus --sector-margin on each side as context, not in the loss), so a step needs
roughly (1/N + margin/pi) of the memory. Validation runs on full events. On the
10 GB SWAN GPU slice at 0.2 GeV: d=32 fits with --sectors 1; d=48/64 need --sectors 4.

  python scripts/trackml_train.py --data /eos/user/o/oozcelik/pileup-transformer/data/trackml_prepared \
      --out outputs/trackml_model --epochs 20
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from pileup_tf.model.hit_graph import HitCollisionModel, build_graph, loss_fn, phi_sector, to_torch

FIELDS = ("x", "y", "z", "r", "phi", "layer", "z_coll", "noise", "pt", "hard")


PT_BINS = [0.0, 0.5, 1.0, 2.0, np.inf]


def load_split(path, max_events=None, graph_pt_min=0.5):
    """One (graph, truth) pair per event, graphs built once (numpy)."""
    d = np.load(path)
    off = d["event_offsets"]
    n = len(off) - 1 if max_events is None else min(max_events, len(off) - 1)
    events = []
    for k in range(n):
        s = slice(off[k], off[k + 1])
        arr = {f: d[f][s] for f in FIELDS}
        events.append((build_graph(arr, pt_min=graph_pt_min), arr))
    return events


def evaluate(model, events, device):
    model.eval()
    errs, pts, losses = [], [], []
    with torch.inference_mode():
        for g, arr in events:
            t = to_torch(g, device)
            mu, log_sigma, noise = model(t["nodes"], t["edges"], t["src"], t["dst"], t["z0"])
            z_true = torch.from_numpy(arr["z_coll"]).to(device)
            loss, _ = loss_fn(mu, log_sigma, noise, z_true, torch.from_numpy(arr["noise"]).to(device))
            losses.append(float(loss))
            sel = np.isfinite(arr["z_coll"])
            errs.append(np.abs(mu.cpu().numpy()[sel] - arr["z_coll"][sel]))
            pts.append(arr["pt"][sel])
    e_all, pt = np.concatenate(errs), np.concatenate(pts)
    e = e_all[pt > 1.0]
    m = {"loss": float(np.mean(losses)), "within_0p5mm": float(np.mean(e < 0.5)),
         "within_0p2mm": float(np.mean(e < 0.2)), "median_err_mm": float(np.median(e)),
         "within_0p5mm_all": float(np.mean(e_all < 0.5)), "median_err_mm_all": float(np.median(e_all))}
    for lo, hi in zip(PT_BINS[:-1], PT_BINS[1:]):
        b = (pt >= lo) & (pt < hi)
        m[f"within_0p5mm_pt_{lo:g}-{hi:g}"] = float(np.mean(e_all[b] < 0.5)) if b.any() else None
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with train.npz and val.npz")
    ap.add_argument("--out", default="outputs/trackml_model")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--graph-pt-min", type=float, default=0.2,
                    help="join hits whose bend fits pT >= this (GeV); lower finds low-pT tracks, costs edges")
    ap.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True,
                    help="recompute activations in the backward pass: half the GPU memory, ~30%% slower")
    ap.add_argument("--sectors", type=int, default=1, help="train on this many azimuth sectors per event")
    ap.add_argument("--sector-margin", type=float, default=0.3, help="context on each side of a sector (rad)")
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
    train = load_split(Path(args.data) / "train.npz", args.max_train_events, args.graph_pt_min)
    val = load_split(Path(args.data) / "val.npz", args.max_val_events, args.graph_pt_min)
    n_edges = np.mean([len(g["src"]) for g, _ in train])
    print(f"{len(train)} train / {len(val)} val events, graphs built in {time.time() - t0:.0f} s "
          f"(pT >= {args.graph_pt_min:g} GeV, {n_edges / 1e6:.2f} M edges/event), device {device}", flush=True)

    model = HitCollisionModel(args.d, args.blocks, args.heads).to(device)
    model.grad_checkpoint = args.grad_checkpoint
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train) * args.sectors)
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tr = time.time(), []
        for k in rng.permutation(len(train)):
            g, arr = train[k]
            t = to_torch(g, device)
            z_true, is_noise = torch.from_numpy(arr["z_coll"]).to(device), torch.from_numpy(arr["noise"]).to(device)
            phi = torch.from_numpy(arr["phi"]).to(device)
            start = rng.uniform(0, 2 * math.pi)  # random sector boundaries for every event and epoch
            for j in range(args.sectors):
                if args.sectors == 1:
                    sub, keep, core = t, slice(None), None
                else:
                    sub, keep, core = phi_sector(t, phi, start + 2 * math.pi * j / args.sectors,
                                                 math.pi / args.sectors, args.sector_margin)
                mu, log_sigma, noise = model(sub["nodes"], sub["edges"], sub["src"], sub["dst"], sub["z0"])
                loss, _ = loss_fn(mu, log_sigma, noise, z_true[keep], is_noise[keep], mask=core)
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
        if m["within_0p5mm_all"] > best:
            best = m["within_0p5mm_all"]
            torch.save({"state_dict": model.state_dict(), "args": vars(args), "n_params": n_params,
                        "epoch": epoch, "val": m}, out / "best.pt")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "n_params": n_params, "history": history},
                                                 indent=1))
    print(f"best validation share within 0.5 mm (all hits): {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
