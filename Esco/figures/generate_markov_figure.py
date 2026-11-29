"""Render the two held-out delay diagnostics used in the article."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def draw(data, output):
    observed = data["observed"]
    forecast = data["one_step"]["markov_3"]
    paths = data["simulated_markov_3"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.axisbelow": True})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.95))
    fig.subplots_adjust(left=.105, right=.982, top=.9, bottom=.29, wspace=.38)
    measured = {"color": "#163c58", "marker": "o", "lw": 1.6, "ms": 3.7}
    estimated = {"color": "#a34d2b", "marker": "s", "lw": 1.6, "ms": 3.6,
                 "linestyle": "--", "markerfacecolor": "white", "markeredgewidth": 1.0}

    thresholds = np.asarray(data["thresholds_ms"])
    left.plot(thresholds, 100 * np.asarray(observed["positive_tail"]), **measured)
    left.plot(thresholds, 100 * np.asarray(forecast["positive_tail"]), **estimated)
    left.set(xscale="log", yscale="log", xlabel="Rise threshold (ms)", ylabel="Probability (%)")
    left.set_xticks([.25, 1, 5, 20, 100, 250], ["0.25", "1", "5", "20", "100", "250"])
    left.set_yticks([.0001, .001, .01, .1, 1, 10])
    left.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
    left.set_title("One-step rise", loc="left", fontsize=10)

    x = np.arange(len(data["quantile_levels"]))
    net_changes = [v["horizon_quantiles"]["10"] for v in paths]
    right.plot(x, observed["horizon_quantiles"]["10"], **measured)
    right.plot(x, np.mean(net_changes, axis=0), **estimated)
    labels = [f"{100*q:g}" for q in data["quantile_levels"]]
    right.set_xticks(x, labels)
    right.set(yscale="log", xlabel="Percentile", ylabel="Absolute net change (ms)", ylim=(1, 450))
    right.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    right.set_title("Ten-step change", loc="left", fontsize=10)
    for ax in (left, right):
        ax.grid(axis="y", color="#dedede", lw=.55)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", labelsize=8, length=3)
    fig.legend(left.lines, ["Observed", "Three-regime model"], loc="lower center",
               bbox_to_anchor=(.5, .005), ncol=2, frameon=False)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    manuscript = Path(__file__).resolve().parents[1]
    data = json.loads((manuscript / "evaluation" / "markov_increment_check.json").read_text(encoding="utf-8"))
    draw(data, manuscript / "Figure_2.pdf")
