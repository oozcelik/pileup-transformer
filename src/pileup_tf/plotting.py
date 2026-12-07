"""Shared matplotlib style for the project's figures."""

# categorical slots 1-5 (validated light palette); markers give a second channel
SERIES_STYLE = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#eda100", "D"), ("#e87ba4", "v")]
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

RC = {"font.size": 10, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
      "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK}


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
