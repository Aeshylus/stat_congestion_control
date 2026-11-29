"""Compare probability distributions for the marginal 60 ms Delay increment."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import optimize, special, stats

from delay_data import TARGET_COLUMNS, calls


def increments(cache, dataset, size):
    manifest, raw = calls(cache / dataset)
    offsets = np.asarray(manifest["offsets"], dtype=np.int64)
    n_steps = np.maximum(np.diff(offsets) - 1, 0)
    delay = raw[:, TARGET_COLUMNS[1]]
    with np.load(cache / "short60" / dataset / "test.npz") as split:
        test_ids = np.unique(split["call_id"])
    train_ids = np.setdiff1d(np.arange(len(n_steps)), test_ids)
    cumulative = np.r_[0, np.cumsum(n_steps[train_ids])]
    rng = np.random.default_rng(74211)
    sampled = np.sort(rng.choice(cumulative[-1], min(size, cumulative[-1]), replace=False))
    call_number = np.searchsorted(cumulative, sampled, side="right") - 1
    row = offsets[train_ids[call_number]] + sampled - cumulative[call_number]
    train = delay[row + 1].astype(np.float64) - delay[row]
    test = np.concatenate([np.diff(delay[offsets[i]:offsets[i + 1]].astype(np.float64)) for i in test_ids])
    return train[np.isfinite(train)], test[np.isfinite(test)], len(test_ids)


def scipy_fit(distribution, x):
    params = distribution.fit(x)
    return lambda value: distribution.cdf(value, *params), {"scipy_parameters": list(map(float, params))}


def signed_magnitude_fit(kind, x):
    negative = x[x < 0]
    magnitudes = (-negative, x[x > 0])
    negative_weight = len(negative) / len(x)
    params = []
    if kind == "split_student_t":
        # The absolute value of a centered Student t has twice the density on x > 0.
        for side in magnitudes:
            def loss(log_params):
                df, scale = np.exp(log_params)
                return -(stats.t.logpdf(side, df, scale=scale) + np.log(2)).mean()

            fit = optimize.minimize(loss, np.log([2, np.median(side)]), method="L-BFGS-B",
                                    bounds=[(-4, 7), (-9, 12)])
            params.append(tuple(np.exp(fit.x)))

        def cdf(value):
            df_minus, scale_minus = params[0]
            df_plus, scale_plus = params[1]
            negative_cdf = 2 * negative_weight * stats.t.cdf(value, df_minus, scale=scale_minus)
            positive_cdf = negative_weight + (1 - negative_weight) * (2 * stats.t.cdf(value, df_plus, scale=scale_plus) - 1)
            return np.where(value < 0, negative_cdf, positive_cdf)
    else:
        for side in magnitudes:
            shape, _, scale = stats.lognorm.fit(side, floc=0)
            params.append((shape, scale))

        def cdf(value):
            shape_minus, scale_minus = params[0]
            shape_plus, scale_plus = params[1]
            negative_cdf = negative_weight * stats.lognorm.sf(-value, shape_minus, scale=scale_minus)
            positive_cdf = negative_weight + (1 - negative_weight) * stats.lognorm.cdf(value, shape_plus, scale=scale_plus)
            return np.where(value < 0, negative_cdf, positive_cdf)
    return cdf, {"negative_weight": negative_weight, "negative_parameters": list(params[0]),
                 "positive_parameters": list(params[1])}


def scale_mixture(kind, count, x):
    magnitude = np.abs(x)
    weights = np.full(count, 1 / count)
    scales = np.quantile(magnitude, np.linspace(.3, .97, count))
    if kind == "laplace":
        norm_const = np.log(2)
        moment = magnitude
        power = 1
        distribution = stats.laplace
    else:
        norm_const = .5 * np.log(2 * np.pi)
        moment = magnitude ** 2
        power = 2
        distribution = stats.norm
    previous = -np.inf
    for _ in range(650):
        distance = moment[:, None] / (power * scales ** power)
        log_terms = np.log(weights / scales) - norm_const - distance
        log_density = special.logsumexp(log_terms, axis=1, keepdims=True)
        likelihood = log_density.mean()
        if likelihood - previous < 1e-9:
            break
        previous = likelihood
        resp = np.exp(log_terms - log_density)
        counts = resp.sum(axis=0)
        weights = counts / len(x)
        scales = ((resp * moment[:, None]).sum(axis=0) / counts) ** (1 / power)

    def cdf(value):
        return sum(weight * distribution.cdf(value, scale=scale) for weight, scale in zip(weights, scales))

    return cdf, {"weights": weights.tolist(), "scales_ms": scales.tolist()}


def fit_candidates(x):
    candidates = {
        "normal": partial(scipy_fit, stats.norm), "logistic": partial(scipy_fit, stats.logistic),
        "laplace": partial(scipy_fit, stats.laplace), "student_t": partial(scipy_fit, stats.t),
        "generalized_normal": partial(scipy_fit, stats.gennorm),
        "split_student_t": partial(signed_magnitude_fit, "split_student_t"),
        "signed_lognormal": partial(signed_magnitude_fit, "signed_lognormal"),
    }
    for kind in ("normal", "laplace"):
        for count in (2, 3):
            candidates[f"{kind}_mixture_{count}"] = partial(scale_mixture, kind, count)
    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(zip(candidates, pool.map(lambda fit: fit(x), candidates.values())))


def with_zero_atom(cdf, p_zero):
    return lambda value, *, left=False: (1 - p_zero) * cdf(value) + p_zero * (value > 0 if left else value >= 0)


def assess(train, test):
    p_zero = float((train == 0).mean())
    models = fit_candidates(train[train != 0])
    support, counts = np.unique(test, return_counts=True)
    cumulative = np.cumsum(counts) / len(test)
    before = cumulative - counts / len(test)
    tail_points = np.array([5., 10., 20., 50., 100., 250.])
    test.sort()
    empirical_abs_tail = np.searchsorted(test, -tail_points) / len(test) + 1 - np.searchsorted(test, tail_points, side="right") / len(test)
    thresholds = np.geomspace(1, 300, 160)
    empirical_curve = np.searchsorted(test, -thresholds) / len(test) + 1 - np.searchsorted(test, thresholds, side="right") / len(test)
    report = {"train_sample": len(train), "test_pairs": len(test), "p_zero_fit": p_zero,
              "p_zero_test": float((test == 0).mean()), "tail_thresholds_ms": tail_points.tolist(),
              "observed_two_sided_tail": empirical_abs_tail.tolist(), "fits": {}}
    curves = {"empirical": empirical_curve}
    for name, (cdf, params) in models.items():
        full = with_zero_atom(cdf, p_zero)
        predict = full(support)
        predict_left = predict - p_zero * (support == 0)
        ks = float(max(np.abs(predict - cumulative).max(), np.abs(predict_left - before).max()))
        tails = full(-tail_points, left=True) + 1 - full(tail_points)
        curves[name] = full(-thresholds, left=True) + 1 - full(thresholds)
        report["fits"][name] = {"ks_cdf": ks, "two_sided_tail": tails.tolist(), "params": params}
    return report, thresholds, curves


LABELS = {"normal": "Нормальний", "logistic": "Логістичний", "laplace": "Лапласа",
          "student_t": "Стьюдента t", "generalized_normal": "Узагальнений нормальний",
          "split_student_t": "Двобічний t", "signed_lognormal": "Двобічний логнормальний",
          "laplace_mixture_2": "Суміш 2 розподілів Лапласа", "laplace_mixture_3": "Суміш 3 розподілів Лапласа",
          "normal_mixture_2": "Суміш 2 нормальних", "normal_mixture_3": "Суміш 3 нормальних"}


def plot(results, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.right": False,
                         "axes.spines.top": False, "text.color": "#162438", "axes.labelcolor": "#26384d"})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Емпіричні хвости приросту Delay та підібрані розподіли", fontsize=16, fontweight="bold")
    for ax, (dataset, (summary, x, curves)) in zip(axes, results.items()):
        top = min(summary["fits"], key=lambda name: summary["fits"][name]["ks_cdf"])
        simple = min(("normal", "logistic", "laplace", "student_t", "generalized_normal"),
                     key=lambda name: summary["fits"][name]["ks_cdf"])
        ax.plot(x, curves["empirical"], color="#172339", lw=2.5, label="Емпіричний розподіл")
        names = list(dict.fromkeys((top, simple, "laplace")))
        for model, color, style in zip(names, ("#007c83", "#a35486", "#c16a31"), ("--", "-.", ":")):
            ax.plot(x, curves[model], style, color=color, lw=1.9, label=LABELS[model])
        ax.set_title(dataset, loc="left", fontweight="bold")
        ax.set(xscale="log", yscale="log", xlabel="Поріг |ΔDelay|, мс", ylim=(.00002, 1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
        ax.grid(axis="y", color="#e4eaf0")
        ax.legend(frameon=False, loc="lower left", fontsize=9)
    axes[0].set_ylabel("Частка приростів, більших за поріг за модулем")
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results/short60"))
    parser.add_argument("--train-sample", type=int, default=180_000)
    args = parser.parse_args()
    results = {}
    for dataset in ("emulated", "testbed"):
        train, test, n_calls = increments(args.cache, dataset, args.train_sample)
        print(f"{dataset}: fitting {len(train):,} values, held out {len(test):,} values", flush=True)
        summary, x, curves = assess(train, test)
        summary["test_calls"] = n_calls
        results[dataset] = (summary, x, curves)
        for name in sorted(summary["fits"], key=lambda key: summary["fits"][key]["ks_cdf"]):
            print(name, summary["fits"][name]["ks_cdf"], summary["fits"][name]["params"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "delay_increment_fit.json").write_text(json.dumps({k: v[0] for k, v in results.items()}, indent=2), encoding="utf-8")
    plot(results, args.output / "delay_increment_fit.png")
