"""Draw the single-bottleneck network path as a vector PDF."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def draw(output):
    width, height = 390, 160
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(width / 72, height / 72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
        ax.set_axis_off()

        ink = "#182430"
        free = "#f1f4f7"
        used = "#344f67"
        left, split, right = 113, 190, 278
        bottom, top = 82, 105
        route = (bottom + top) / 2
        sender, receiver = 51, 340

        def arrow(start, end, style="->", line_width=1.3):
            ax.add_patch(
                FancyArrowPatch(
                    start, end, arrowstyle=style, mutation_scale=10,
                    linewidth=line_width, color=ink, shrinkA=0, shrinkB=0,
                )
            )

        def label(x, y, text, *, size=12, color=ink, **kwargs):
            ax.text(x, y, text, fontsize=size, color=color, ha="center", va="center", **kwargs)

        ax.plot([sender, sender, left - 12], [35, route, route], color=ink, linewidth=1.3)
        arrow((left - 12, route), (left, route))
        ax.plot([right, receiver, receiver], [route, route, 47], color=ink, linewidth=1.3)
        arrow((receiver, 47), (receiver, 35))
        label((right + receiver) / 2 + 24, route + 12, r"Output capacity $C$", size=10.5)

        ax.add_patch(Rectangle((left, bottom), split - left, top - bottom, facecolor=free))
        ax.add_patch(Rectangle((split, bottom), right - split, top - bottom, facecolor=used))
        ax.add_patch(
            Rectangle((left, bottom), right - left, top - bottom, fill=False, edgecolor=ink, linewidth=1.2)
        )
        label((left + split) / 2, route, "Free")
        label((split + right) / 2, route, "Used", color="white")

        ax.vlines([left, right], top, 132, color=ink, linewidth=0.7)
        arrow((left, 122), (right, 122), "<->", 0.8)
        label(
            (left + right) / 2, 122, r"Buffer capacity $Q_{max}$", size=11,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
        label((left + right) / 2, 145, "Router queue", size=14, fontweight="bold")

        ax.vlines([split, right], 54, bottom, color=ink, linewidth=0.7)
        arrow((split, 64), (right, 64), "<->", 0.8)
        label(
            (split + right) / 2, 64, r"Backlog $Q(t)$", size=10.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )

        for x, node in ((sender, "Sender"), (receiver, "Receiver")):
            ax.add_patch(
                Rectangle((x - 43, 8), 86, 27, facecolor=free, edgecolor=ink, linewidth=1.2)
            )
            label(x, 21.5, node)

        fig.savefig(output, metadata={"Title": "Single-bottleneck network path"})
        plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parents[1] / "Figure_1.pdf")
