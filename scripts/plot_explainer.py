"""Explainer figure for readers without a physics background (README).

Panels 1-2 use a real simulated event from this project; panels 3-4 are schematic.

  python scripts/plot_explainer.py --out docs/explainer.png
"""

import argparse
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

from pileup_tf.config import Config  # noqa: E402
from pileup_tf.generator import generate_event  # noqa: E402
from pileup_tf.plotting import INK, INK_MUTED, RC, SERIES_STYLE  # noqa: E402

BLUE, ORANGE, AQUA = (c for c, _ in SERIES_STYLE[:3])
GREY, LIGHT = "#b9b8b0", "#dcdbd5"


def caption(ax, text, y=-0.04, width=78):
    ax.text(0.0, y, textwrap.fill(" ".join(text.split()), width), transform=ax.transAxes, ha="left", va="top",
            fontsize=9.5, color=INK)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=12.5, color=INK, fontweight="bold", pad=8)


def panel_collisions(ax, event, geo):
    p, v = event["particles"], event["vertices"]
    planes = np.array(geo.vertex.z)
    half = geo.vertex.half_x
    for zp in planes:
        ax.plot([zp, zp], [-half, half], color=LIGHT, lw=3, solid_capstyle="butt", zorder=1)
    ax.axhline(0, color=INK_MUTED, lw=0.8, zorder=0)
    ax.text(-140, 3, "beam", color=INK_MUTED, fontsize=8.5)

    # highlight three collisions spread along the beam
    order = np.argsort(v.z.to_numpy())
    pick = [v.vertex_id.to_numpy()[order[int(f * (len(order) - 1))]] for f in (0.15, 0.5, 0.85)]
    colours = dict(zip(pick, (BLUE, ORANGE, AQUA)))
    theta = 2 * np.arctan(np.exp(-p.eta.to_numpy()))
    tx = np.tan(theta) * np.cos(p.phi.to_numpy())
    vz = v.set_index("vertex_id").z.reindex(p.vertex_id).to_numpy()
    for k in range(len(p)):
        vid = p.vertex_id.iat[k]
        z = np.linspace(vz[k], planes[-1], 2)
        x = tx[k] * (z - vz[k])
        if abs(x[-1]) > half:  # stop where the track leaves the planes
            z[-1] = vz[k] + np.sign(x[-1]) * half / tx[k]
            x[-1] = np.sign(x[-1]) * half
        hl = vid in colours
        ax.plot(z, x, color=colours.get(vid, GREY), lw=0.9 if hl else 0.4, alpha=0.9 if hl else 0.3,
                zorder=3 if hl else 2)
    ax.scatter(v.z, np.zeros(len(v)), s=10, color=INK_MUTED, zorder=4)
    for vid, c in colours.items():
        ax.scatter([v.set_index("vertex_id").z[vid]], [0], s=55, color=c, edgecolor="white", lw=1.2, zorder=5)
    ax.text(planes.mean(), half + 6, "12 sensor planes", ha="center", fontsize=8.5, color=INK_MUTED)
    ax.set_xlim(-160, 800)
    ax.set_ylim(-half - 8, half + 14)
    ax.axis("off")
    title(ax, "1. Many collisions at once")
    caption(ax, f"Side view of one simulated beam crossing: {len(v)} proton–proton collisions (dots on the beam\n"
                f"line) happen at the same moment. Each sends particles (lines) through the sensor planes.\n"
                "Three collisions are coloured; in reality nothing is coloured.")


def panel_hits(ax, event, geo):
    h = event["hits"]
    h = h[h.plane == 6]
    half = geo.vertex.half_x
    ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fc="none", ec=LIGHT, lw=1.5))
    ax.scatter(h.x, h.y, s=3, color=INK_MUTED, lw=0)
    ax.add_patch(Circle((0, 0), geo.vertex.r_min, fc="white", ec=LIGHT, lw=1))
    ax.annotate("beam passes\nthrough here", (0, 0), xytext=(18, 30), fontsize=8.5, color=INK_MUTED,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5),
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.8))
    ax.set_aspect("equal")
    ax.set_xlim(-half - 2, half + 2)
    ax.set_ylim(-half - 2, half + 2)
    ax.axis("off")
    title(ax, "2. What the computer actually sees")
    caption(ax, f"One sensor plane, seen along the beam: {len(h)} dots (\"hits\"), all alike.\n"
                "The job: connect dots across the 12 planes into particle paths (\"tracks\"),\n"
                "in a few milliseconds, 30 million times per second.")


def schematic(ax, wide, tagged):
    """Three planes, two hits on a track, the predicted point and the search box."""
    zs = [0.0, 1.0, 2.0]
    for z in zs:
        ax.plot([z, z], [-1.1, 1.6], color=LIGHT, lw=4, solid_capstyle="butt", zorder=1)
    ax.plot([zs[0], zs[1]], [0.0, 0.25], color=BLUE, lw=2, zorder=3)
    ax.plot([zs[1], zs[2]], [0.25, 0.5], color=BLUE, lw=1.5, ls="--", zorder=3)
    ax.scatter([zs[0], zs[1]], [0.0, 0.25], s=70, color=BLUE, edgecolor="white", lw=1.2, zorder=5)
    box = 0.42 if wide else 0.12
    ax.add_patch(FancyBboxPatch((zs[2] - 0.09, 0.5 - box), 0.18, 2 * box, boxstyle="round,pad=0.01",
                                fc="#2a78d61a", ec=BLUE, lw=1.4, zorder=2))
    ax.text(zs[2] + 0.14, 0.5 + box + 0.05, "search window", fontsize=8.5, color=BLUE, ha="left")

    true_hit, wrong_hit = (zs[2], 0.69), (zs[2], 0.32)  # true hit scattered away from the prediction
    others = [(zs[2], -0.6), (zs[2], 1.25), (zs[2], -0.2)]
    ax.scatter(*zip(*others), s=40, color=GREY, zorder=4)
    if tagged:
        ax.scatter(*true_hit, s=95, color=BLUE, edgecolor="white", lw=1.2, zorder=5)
        ax.scatter(*wrong_hit, s=95, color=ORANGE, edgecolor="white", lw=1.2, zorder=5)
        ax.plot([wrong_hit[0] - 0.07, wrong_hit[0] + 0.07], [wrong_hit[1] - 0.07, wrong_hit[1] + 0.07],
                color=INK, lw=1.6, zorder=6)
        ax.plot([wrong_hit[0] - 0.07, wrong_hit[0] + 0.07], [wrong_hit[1] + 0.07, wrong_hit[1] - 0.07],
                color=INK, lw=1.6, zorder=6)
        ax.annotate("same collision: keep", true_hit, xytext=(-1.15, 1.25), fontsize=9, color=BLUE,
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
        ax.annotate("other collision: reject", wrong_hit, xytext=(-1.15, -0.85), fontsize=9, color=ORANGE,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    else:
        ax.scatter(*true_hit, s=55, color=GREY, zorder=4)
        ax.scatter(*wrong_hit, s=55, color=GREY, zorder=4)
        ax.annotate("the real next hit\n(the particle was nudged)", true_hit, xytext=(-1.15, 1.25), fontsize=9,
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.8))
        ax.annotate("a hit from another collision\nthat happens to lie close", wrong_hit, xytext=(-1.15, -0.85),
                    fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.8))
    ax.text(zs[0], -1.25, "plane 1", ha="center", fontsize=8, color=INK_MUTED)
    ax.text(zs[1], -1.25, "plane 2", ha="center", fontsize=8, color=INK_MUTED)
    ax.text(zs[2], -1.25, "plane 3", ha="center", fontsize=8, color=INK_MUTED)
    ax.set_xlim(-1.25, 2.9)
    ax.set_ylim(-1.4, 1.75)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mu", type=float, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Config()
    cfg.physics.mu = args.mu
    event = generate_event(cfg, np.random.default_rng([args.seed, 0]))

    plt.rcParams.update(RC)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), gridspec_kw={"hspace": 0.42, "wspace": 0.12})
    panel_collisions(axes[0, 0], event, cfg.geometry)
    panel_hits(axes[0, 1], event, cfg.geometry)

    schematic(axes[1, 0], wide=True, tagged=False)
    title(axes[1, 0], "3. Following a track: the search window")
    caption(axes[1, 0], "A straight line through two hits predicts where the next one should be. Hits inside a\n"
                        "box around that point are candidates. Narrow box: tracks that get nudged by the\n"
                        "material are lost. Wide box: hits from other collisions sneak in and create fake\n"
                        "tracks (\"ghosts\").", y=0.0)

    schematic(axes[1, 1], wide=True, tagged=True)
    title(axes[1, 1], "4. Our idea: tag every hit with its collision")
    caption(axes[1, 1], "A small transformer (the architecture behind LLMs) looks at each hit and its\n"
                        "neighbours and estimates which collision it came from. Then the box can be wide,\n"
                        "finding more particles, without picking up hits from the wrong collision.\n"
                        "Simulation target: about 5x fewer fake tracks, without extra timing hardware.", y=0.0)

    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
