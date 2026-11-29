"""Check first-passage calibration by the current observed increment."""

import json

import numpy as np
from scipy.special import expit, logit
import torch

from delay_data import calls
from evaluate_absolute_delay import HORIZONS, PATHS, PER_CALL, SEED, THRESHOLDS, prepare_evaluation, simulate
from markov_delay import ROOT, THRESHOLD_MS, packed_evaluation, predict


BIN_EDGES = np.array([0., .005, .01, .05, .10, .20, .50, .80, .95, 1.])
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 72641


def summarize(probabilities, observed, zero, call_indices, bootstrap):
    results = {}
    for name, group in (("after_zero", zero), ("after_nonzero", ~zero)):
        p = probabilities[group]
        y = observed[group]
        group_calls = call_indices[group]
        error = p - y
        n_calls = bootstrap.shape[1]
        call_counts = np.bincount(group_calls, minlength=n_calls)
        call_errors = np.bincount(group_calls, weights=error, minlength=n_calls)
        bootstrap_errors = (bootstrap @ call_errors) / (bootstrap @ call_counts)

        bins = np.searchsorted(BIN_EDGES[1:-1], p, side="right")
        bin_counts = np.bincount(bins, minlength=len(BIN_EDGES) - 1)
        bin_events = np.bincount(bins, weights=y, minlength=len(bin_counts))
        bin_predicted = np.bincount(bins, weights=p, minlength=len(bin_counts))
        results[name] = {
            "origins": len(p),
            "events": int(y.sum()),
            "observed": float(y.mean()),
            "predicted": float(p.mean()),
            "brier": float(np.mean(error**2)),
            "mean_error": float(error.mean()),
            "mean_error_call_bootstrap_95": np.quantile(bootstrap_errors, [.025, .975]).tolist(),
            "reliability": [
                {"lower": BIN_EDGES[k], "upper": BIN_EDGES[k + 1], "origins": int(bin_counts[k]),
                 "observed": bin_events[k] / bin_counts[k], "predicted": bin_predicted[k] / bin_counts[k]}
                for k in np.flatnonzero(bin_counts)
            ],
        }
    return results


def check_absolute(model, cache, device, bootstrap, reference):
    ids, _, _, sample, call_indices, eligible = prepare_evaluation(model, cache, device)
    if (len(ids), len(sample)) != (reference["test_calls"], reference["sampled"]["1"]["origins"]):
        raise ValueError("Fixed-budget origins differ from the published evaluation")
    levels, previous = sample[:, :2].T
    n_regimes = len(model["p_zero"])
    first_probability = 2 + n_regimes
    first_peak = first_probability + len(THRESHOLDS)
    probabilities = simulate(model, sample[:, 2:first_probability], previous, levels, device)
    probabilities[1] = sample[:, first_probability:first_peak]
    result = {"origins": int(eligible.sum()), "by_horizon": {}}
    zero = previous[eligible] == 0
    for j, horizon in enumerate(HORIZONS):
        observed = sample[:, first_peak + j, None] >= THRESHOLDS
        if not np.array_equal(observed.mean(axis=0), reference["sampled"][str(horizon)]["observed"]):
            raise ValueError(f"Fixed-budget outcomes differ at horizon {horizon}")
        result["by_horizon"][str(horizon)] = {
            str(int(budget)): summarize(probabilities[horizon][eligible, k], observed[eligible, k],
                                        zero, call_indices[eligible], bootstrap)
            for k, budget in enumerate(THRESHOLDS)
        }
    return result


def check_relative(model, cache, device, bootstrap, reference):
    manifest, raw = calls(cache / "testbed")
    packed = packed_evaluation(cache, manifest, raw, "test")
    increments, times, call_indices, observed, lengths = packed
    if (len(lengths), len(observed), int(observed.sum())) != (
            reference["test_calls"], reference["test_origins"], reference["test_events"]):
        raise ValueError("Relative-budget outcomes differ from the published evaluation")
    raw_probability = predict(packed, model, model["cutoffs"], device)
    offset, slope = model["calibration"]
    calibrated = expit(offset + slope * logit(raw_probability))
    eligible = times > 0
    zero = increments[times[eligible], call_indices[eligible]] == 0
    return {
        "horizon": reference["horizon"],
        "rise_ms": THRESHOLD_MS,
        "origins": int(eligible.sum()),
        "raw": summarize(raw_probability[eligible], observed[eligible], zero, call_indices[eligible], bootstrap),
        "calibrated": summarize(calibrated[eligible], observed[eligible], zero, call_indices[eligible], bootstrap),
    }


def main():
    cache = ROOT / "cache"
    evaluation = ROOT / "Esco/evaluation"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    absolute_reference = json.loads((evaluation / "absolute_thresholds.json").read_text(encoding="utf-8"))
    relative_reference = json.loads((evaluation / "markov_delay-3.json").read_text(encoding="utf-8"))
    n_calls = absolute_reference["test_calls"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = rng.multinomial(n_calls, np.full(n_calls, 1 / n_calls), size=BOOTSTRAP_DRAWS).astype(float)
    with np.load(ROOT / "models/short60/testbed-markov-risk-3.npz") as saved:
        model = {key: saved[key] for key in saved.files}
    absolute = check_absolute(model, cache, device, bootstrap, absolute_reference)
    print("Fixed-budget calibration evaluated", flush=True)
    relative = check_relative(model, cache, device, bootstrap, relative_reference)
    output = {
        "test_calls": n_calls,
        "groups": "Exact zero and nonzero recorded increments, excluding the first observation of every call",
        "mean_error": "Mean forecast minus observed event rate",
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "fixed_budget_paths_per_origin": PATHS,
        "fixed_budget_sample_per_call": PER_CALL,
        "fixed_budget_seed": SEED,
        "fixed_budget_simulation_device": device.type,
        "fixed_budgets": absolute,
        "relative_budget": relative,
    }
    (evaluation / "markov_calibration_by_increment.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Relative-budget calibration evaluated", flush=True)


if __name__ == "__main__":
    main()
