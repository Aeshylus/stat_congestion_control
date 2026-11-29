"""Check one-step probability forecasts and free trajectories on held-out calls."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import logsumexp
import torch

from arima_delay import get_delay, split_call_ids
from delay_data import HORIZON, SHORT_MI_MS, calls
from delay_exceedance import ROOT, THRESHOLD_MS
from markov_delay import forward, log_emissions

LEVELS = np.array([.25, .5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 80, 100, 150, 250])
QUANTILES = (.5, .9, .95, .99, .999)
SIMULATIONS = 3
MODEL_FILES = {"markov_3": "testbed-markov-risk-3.npz", "markov_5": "testbed-markov-risk.npz"}


def read_models():
    with (ROOT / "results" / "short60" / "delay_increment_fit.json").open(encoding="utf-8") as file:
        fit = json.load(file)["testbed"]
    mix = fit["fits"]["laplace_mixture_3"]["params"]
    baseline = {"scale": np.array(mix["scales_ms"]), "slope": np.zeros(3),
                "weights": (1 - fit["p_zero_fit"]) * np.array(mix["weights"])}
    models = {"laplace_baseline": baseline}
    for name, filename in MODEL_FILES.items():
        with np.load(ROOT / "models" / "short60" / filename) as values:
            models[name] = {k: values[k] for k in ("transition", "p_zero", "scale", "slope", "prior")}
    return models


def prediction_weights(model, packed, mask, device):
    if "weights" in model:
        return np.broadcast_to(model["weights"], (int(mask.sum()), len(model["weights"])))
    p_zero, scale, slope, transition, init = (torch.as_tensor(model[k], device=device)
        for k in ("p_zero", "scale", "slope", "transition", "prior"))
    with torch.inference_mode():
        current = torch.as_tensor(packed, device=device)
        prior = torch.cat((torch.zeros_like(current[:1]), current[:-1]))
        log_prob = log_emissions(current, prior, p_zero, scale, slope)
        emission = (log_prob - log_prob.amax(dim=-1, keepdim=True)).exp()
        emission[0] = 1.
        filtered = forward(emission, transition, init)[0]
        weights = (filtered[:-1] @ transition) * (1 - p_zero)
    return weights.cpu().numpy()[mask].astype(np.float64)


def laplace_left(z):
    half = .5 * np.exp(-np.abs(z))
    return np.where(z < 0, half, 1 - half)


def forecast_loss(y, mu, scale, weights, zero):
    distance = np.abs(y[:, None] - mu)
    log_density = logsumexp(np.log(weights) - np.log(2 * scale) - distance / scale, axis=1)
    nll = -np.where(y == 0, np.log(zero), log_density)
    abs_to_obs = zero * np.abs(y) + (weights * (distance + scale * np.exp(-distance / scale))).sum(axis=1)
    cross = (weights**2 * (1.5 * scale)).sum(axis=1)
    abs_mu = np.abs(mu)
    cross += 2 * zero * (weights * (abs_mu + scale * np.exp(-abs_mu / scale))).sum(axis=1)
    for i, a in enumerate(scale):
        for j in range(i):
            b = scale[j]
            d = np.abs(mu[:, i] - mu[:, j])
            if a == b:
                abs_difference = d + .5 * (d + 3 * a) * np.exp(-d / a)
            else:
                abs_difference = d + (a**3 * np.exp(-d / a) - b**3 * np.exp(-d / b)) / (a*a - b*b)
            cross += 2 * weights[:, i] * weights[:, j] * abs_difference
    return abs_to_obs - .5 * cross, nll


def distribution_stats(y, previous, model, weights, uniform):
    zero = 1 - weights.sum(axis=1)
    mu = previous[:, None] * model["slope"]
    scale = model["scale"].astype(np.float64)
    crps, nll = forecast_loss(y, mu, scale, weights, zero)
    left_of_y = (weights * laplace_left((y[:, None] - mu) / scale)).sum(axis=1)
    pit = left_of_y + zero * np.where(y == 0, uniform, (y > 0).astype(float))
    hist = np.histogram(pit, bins=np.linspace(0, 1, 11))[0]
    positive_tail, negative_tail = [], []
    for level in LEVELS:
        upper = (weights * laplace_left((mu - level) / scale)).sum(axis=1)
        lower = (weights * laplace_left((-level - mu) / scale)).sum(axis=1)
        positive_tail.append(upper.sum())
        negative_tail.append(lower.sum())
        if level == 20:
            large_after_large = (upper + lower)[np.abs(previous) >= level].sum()
    return {"crps": crps.sum(), "negative_log_score": nll.sum(), "zero": zero.sum(), "pit": hist,
            "positive_tail": np.array(positive_tail), "negative_tail": np.array(negative_tail),
            "zero_after_zero": zero[previous == 0].sum(), "large_after_large": large_after_large}


def test_one_step(delays, models, device):
    totals = {}
    preceding_zero = preceding_large = count = 0
    uniform = np.random.default_rng(4482)
    for begin in range(0, len(delays), 40):
        batch = delays[begin:begin + 40]
        lengths = np.array([len(d) for d in batch])
        n = lengths.max()
        actual = np.zeros((n, len(batch)), dtype=np.float64)
        for idx, delay in enumerate(batch):
            actual[1:len(delay), idx] = np.diff(delay)
        mask = np.arange(1, n)[:, None] < lengths[None]
        y, previous = actual[1:][mask], actual[:-1][mask]
        count += len(y)
        # The first available increment has a synthetic zero predecessor.
        # Exclude it when comparing consecutive-increment behavior.
        from_second = (np.arange(1, n)[:, None] >= 2) & mask
        zero_idx = (actual[:-1] == 0) & from_second
        preceding_zero += int(zero_idx.sum())
        preceding_large += int((np.abs(previous) >= 20).sum())
        first_idx = ((np.arange(1, n)[:, None] == 1) & mask)[mask]
        rand = uniform.random(len(y))
        for name, model in models.items():
            w = prediction_weights(model, actual.astype(np.float32), mask, device)
            stats = distribution_stats(y, previous, model, w, rand)
            stats["zero_after_zero"] -= (1 - w[first_idx].sum(axis=1)).sum()
            for key, val in stats.items():
                totals.setdefault(name, {}).setdefault(key, 0)
                totals[name][key] += val
        if (begin + len(batch)) % 400 == 0 or begin + len(batch) == len(delays):
            print(f"One-step check: {begin + len(batch):,}/{len(delays):,} calls", flush=True)
    for summary in totals.values():
        for k in summary:
            divider = {"zero_after_zero": preceding_zero, "large_after_large": preceding_large}.get(k, count)
            summary[k] = (summary[k] / divider).tolist() if divider else None
    return count, totals


def simulate(model, lengths, rng):
    matrix = np.cumsum(model["transition"], axis=1, dtype=np.float64)
    matrix[:, -1] = 1
    regimes = rng.choice(len(matrix), size=len(lengths), p=model["prior"].astype(float) / model["prior"].sum(dtype=float))
    increments = np.zeros((int(max(lengths)), len(lengths)), dtype=np.float64)
    for t in range(1, len(increments)):
        regimes = (rng.random(len(lengths))[:, None] >= matrix[regimes]).sum(axis=1)
        active = rng.random(len(lengths)) >= model["p_zero"][regimes]
        increments[t] = active * (model["slope"][regimes] * increments[t - 1] + rng.laplace(size=len(lengths)) * model["scale"][regimes])
    delay = increments.cumsum(axis=0)
    return [delay[:length, i].copy() for i, length in enumerate(lengths)]


def trajectory_summary(delays):
    count = zeros = reversals = nonzero_pairs = large_next = large_previous = zero_next = zero_previous = 0
    hits = origins = 0
    positive_tail = np.zeros(len(LEVELS), dtype=np.int64)
    negative_tail = positive_tail.copy()
    horizon_values = {1: [], HORIZON: []}
    for d in delays:
        r = np.diff(d)
        count += len(r)
        iszero = r == 0
        islarge = np.abs(r) >= 20
        zeros += iszero.sum()
        both_nonzero = ~iszero[:-1] & ~iszero[1:]
        nonzero_pairs += both_nonzero.sum()
        reversals += (both_nonzero & (np.signbit(r[:-1]) != np.signbit(r[1:]))).sum()
        large_next += (islarge[:-1] & islarge[1:]).sum()
        large_previous += islarge[:-1].sum()
        zero_next += (iszero[:-1] & iszero[1:]).sum()
        zero_previous += iszero[:-1].sum()
        sorted_r = np.sort(r)
        positive_tail += len(r) - np.searchsorted(sorted_r, LEVELS, side="left")
        negative_tail += np.searchsorted(sorted_r, -LEVELS, side="right")
        horizon_values[1].append(np.abs(r).astype(np.float32))
        horizon_values[HORIZON].append(np.abs(d[HORIZON:] - d[:-HORIZON]).astype(np.float32))
        windows = sliding_window_view(d, HORIZON + 1)
        hits += np.count_nonzero(windows[:, 1:].max(axis=1) - windows[:, 0] >= THRESHOLD_MS)
        origins += len(windows)
    return {"pairs": int(count), "zero": float(zeros / count),
            "reversal_if_both_nonzero": float(reversals / nonzero_pairs) if nonzero_pairs else None,
            "zero_after_zero": float(zero_next / zero_previous) if zero_previous else None,
            "large_after_large": float(large_next / large_previous) if large_previous else None,
            "positive_tail": (positive_tail / count).tolist(), "negative_tail": (negative_tail / count).tolist(),
            "horizon_quantiles": {str(h): np.quantile(np.concatenate(values), QUANTILES).tolist()
                                  for h, values in horizon_values.items()},
            "test_origins": int(origins), "barrier_hits": int(hits), "barrier_rate": float(hits / origins)}


def plot_tails(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    measured = report["observed"]
    forecast = report["one_step"]["markov_3"]
    simulations = report["simulated_markov_3"]
    for ax, label, feature in zip(axes, ("Зростання затримки", "Падіння затримки"), ("positive_tail", "negative_tail")):
        ax.loglog(LEVELS, measured[feature], marker="o", markersize=3.5, label="Реальні дзвінки", color="#174a79")
        ax.loglog(LEVELS, forecast[feature], label="Прогноз із реальною історією", color="#c34f29")
        simulated_tail = np.mean([sim[feature] for sim in simulations], axis=0)
        ax.loglog(LEVELS, np.where(simulated_tail > 0, simulated_tail, np.nan),
                  linestyle="--", label="Згенеровані траєкторії", color="#218572")
        ax.set_title(label)
        ax.set_xlabel("Поріг зміни за 60 мс, мс")
        ax.grid(alpha=.22, which="both")
    axes[0].set_ylabel("Імовірність перевищення порогу")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main(cache, output, device):
    manifest, raw = calls(cache / "testbed")
    test_ids = split_call_ids(cache, "test")
    delays = [get_delay(manifest, raw, i).copy() for i in test_ids]
    models = read_models()
    observed = trajectory_summary(delays)
    original = json.loads((ROOT / "results" / "short60" / "markov_delay-3.json").read_text(encoding="utf-8"))
    if (len(delays), observed["test_origins"], observed["barrier_hits"]) != tuple(
        original[k] for k in ("test_calls", "test_origins", "test_events")
    ):
        raise ValueError("Held-out calls do not match the earlier Markov test")
    count, one_step = test_one_step(delays, models, device)
    if count != observed["pairs"]:
        raise ValueError("Missing held-out increments")
    lengths = [len(d) for d in delays]
    simulated = []
    for seed in range(SIMULATIONS):
        paths = simulate(models["markov_3"], lengths, np.random.default_rng(72643 + seed))
        simulated.append(trajectory_summary(paths))
        print(f"Completed trajectory simulation {seed + 1}/{SIMULATIONS}", flush=True)
    report = {"calls": len(test_ids), "step_ms": SHORT_MI_MS, "thresholds_ms": LEVELS.tolist(),
              "quantile_levels": QUANTILES, "observed": observed, "one_step": one_step,
              "simulated_markov_3": simulated}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    plot_tails(report, output.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "short60" / "markov_increment_check.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.cache, args.output, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
