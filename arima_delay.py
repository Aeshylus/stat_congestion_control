"""Compare pooled ARIMA forecasts of a 100 ms rise within ten Delay observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, logit

from delay_data import HORIZON, TARGET_COLUMNS, calls
from delay_exceedance import ROOT, THRESHOLD_MS, evaluate, fit_calibration, losses
from forecast import history_from_file

ORDERS = ((1, 1, 0), (0, 1, 1), (1, 1, 1))


def split_call_ids(cache, split):
    with np.load(cache / "short60" / "testbed" / f"{split}.npz") as source:
        return np.unique(source["call_id"])


def get_delay(manifest, raw, i):
    start, stop = manifest["offsets"][i:i + 2]
    return raw[start:stop, TARGET_COLUMNS[1]].astype(np.float64)


def training_series(manifest, raw, ids):
    """Pad calls independently and mask padding and startup in the objective."""
    sizes = np.diff(manifest["offsets"])[ids]
    increments = np.zeros((len(ids), sizes.max()))
    for row, (i, size) in enumerate(zip(ids, sizes)):
        x = get_delay(manifest, raw, i)
        increments[row, 1:size] = np.diff(x)
    index = np.arange(increments.shape[1])
    use = (index[None, :] < sizes[:, None]) & (index[None, :] >= 24)
    return increments, use


def fit_arima(increments, use, order):
    """Conditional least squares with zero drift and a separate filter per call."""
    prior = np.zeros_like(increments)
    prior[:, 1:] = increments[:, :-1]
    reference = np.mean(increments[use] ** 2)
    enabled = np.array([bool(order[0]), bool(order[2])])

    def loss(parameters):
        pair = np.zeros(2)
        pair[enabled] = parameters
        phi, theta = pair
        residual = lfilter([1.], [1., theta], increments - phi * prior, axis=1)
        used = residual[use]
        derivatives = []
        if order[0]:
            gradient_phi = -lfilter([1.], [1., theta], prior, axis=1)
            derivatives.append(np.mean(used * gradient_phi[use]) / reference)
        if order[2]:
            gradient_theta = lfilter([0., -1.], [1., theta], residual, axis=1)
            derivatives.append(np.mean(used * gradient_theta[use]) / reference)
        return .5 * np.mean(used ** 2) / reference, np.asarray(derivatives)

    guesses = ([0., 0.], [.3, -.6]) if order == (1, 1, 1) else ([0., 0.],)
    fitted = [minimize(loss, np.asarray(guess)[enabled], jac=True, method="L-BFGS-B",
                       bounds=[(-.99, .99)] * int(enabled.sum()), options={"ftol": 1e-11}) for guess in guesses]
    valid = [item for item in fitted if item.success and np.isfinite(item.fun)]
    if not valid:
        raise RuntimeError(f"ARIMA{order} optimization failed: {[item.message for item in fitted]}")
    pair = np.zeros(2)
    pair[enabled] = min(valid, key=lambda item: item.fun).x
    phi, theta = pair
    residual = lfilter([1., -phi], [1., theta], increments, axis=1)[use]
    return (float(phi), float(theta)), residual - residual.mean()


def conditional_state(delay, phi, theta):
    r = np.diff(delay, prepend=delay[0])
    e = lfilter([1., -phi], [1., theta], r)
    return phi * r + theta * e


def critical_states(phi, theta, residual, family, n_paths):
    """Simulate the minimum next-increment mean needed for a path to hit the barrier."""
    rng = np.random.default_rng(76671)
    response = np.cumsum(phi ** np.arange(HORIZON))
    cutoffs = np.empty(n_paths)
    scale = residual.std()
    for start in range(0, n_paths, 50_000):
        stop = min(start + 50_000, n_paths)
        shape = (stop - start, HORIZON)
        innovation = (rng.normal(0., scale, shape) if family == "gaussian"
                      else rng.choice(residual, size=shape, replace=True))
        centered_increments = lfilter([1., theta], [1., -phi], innovation, axis=1)
        centered_paths = np.cumsum(centered_increments, axis=1)
        # With (p,q) <= (1,1) the conditional mean path is state * response.
        # Each response is positive for |phi| < 1, so every path has one cutoff.
        cutoffs[start:stop] = np.min((THRESHOLD_MS - centered_paths) / response, axis=1)
    cutoffs.sort()
    return cutoffs


def predict(state, cutoffs, calibration=(0., 1.)):
    hits = np.searchsorted(cutoffs, state, side="right")
    p = (hits + .5) / (len(cutoffs) + 1)
    offset, slope = calibration
    return expit(offset + slope * logit(p))


def evaluation_rows(manifest, raw, ids, coefficients, cap=None):
    labels, lengths = [], []
    states = {key: [] for key in coefficients}
    for i in ids:
        delay = get_delay(manifest, raw, i)
        n = len(delay) - HORIZON
        if n <= 0:
            continue
        rows = slice(None) if cap is None or n <= cap else np.linspace(0, n - 1, cap, dtype=np.int64)
        windows = sliding_window_view(delay, HORIZON + 1)[rows]
        target = windows[:, 1:].max(axis=1) - windows[:, 0] >= THRESHOLD_MS
        labels.append(target)
        lengths.append(len(target))
        for key, pair in coefficients.items():
            states[key].append(conditional_state(delay, *pair)[:n][rows])
    return np.concatenate(labels), np.asarray(lengths), {key: np.concatenate(value) for key, value in states.items()}


def experiment(cache, results_dir, checkpoint, fit_calls, n_paths):
    manifest, raw = calls(cache / "testbed")
    train_ids = split_call_ids(cache, "train")
    rng = np.random.default_rng(16484)
    train_ids = np.sort(rng.choice(train_ids, min(len(train_ids), fit_calls), replace=False))
    increments, use = training_series(manifest, raw, train_ids)
    used_increments = int(use.sum())
    print(f"Training on {len(train_ids):,} complete call histories", flush=True)
    coefficients, candidates = {}, {}
    for order in ORDERS:
        name = "ARIMA" + str(order).replace(" ", "")
        pair, residual = fit_arima(increments, use, order)
        coefficients[name] = pair
        print(f"{name} phi {pair[0]:.5f}  theta {pair[1]:.5f}  residual SD {residual.std():.5f} ms", flush=True)
        for family in ("gaussian", "empirical"):
            candidates[f"{name} {family}"] = {"order": order, "family": family, "name": name, "pair": pair,
                "cutoffs": critical_states(*pair, residual, family, n_paths)}
    del increments, use, residual

    val_ids = split_call_ids(cache, "validation")
    y_val, _, x_val = evaluation_rows(manifest, raw, val_ids, coefficients, cap=160)
    reports = {}
    for key, model in candidates.items():
        initial = predict(x_val[model["name"]], model["cutoffs"])
        model["calibration"] = fit_calibration(logit(initial), y_val)
        calibrated = predict(x_val[model["name"]], model["cutoffs"], model["calibration"])
        raw_score = losses(y_val, initial)[1].mean()
        fit_score = losses(y_val, calibrated)[1].mean()
        reports[key] = {"order": model["order"], "coefficients": model["pair"], "calibration": model["calibration"],
                        "validation_raw_log_loss": float(raw_score), "validation_calibrated_log_loss": float(fit_score)}
        print(f"{key:24s} validation log loss raw {raw_score:.6f}  calibrated {fit_score:.6f}", flush=True)
    selected = min(candidates, key=lambda key: reports[key]["validation_calibrated_log_loss"])
    best_gaussian = min((k for k, v in candidates.items() if v["family"] == "gaussian"),
                        key=lambda key: reports[key]["validation_calibrated_log_loss"])
    best_empirical = min((k for k, v in candidates.items() if v["family"] == "empirical"),
                         key=lambda key: reports[key]["validation_calibrated_log_loss"])
    winner = candidates[selected]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    np.savez(checkpoint, order=winner["order"], family=winner["family"], coefficients=winner["pair"],
             calibration=winner["calibration"], cutoffs=winner["cutoffs"])

    test_models = {key: candidates[key] for key in (best_gaussian, best_empirical)}
    needed = {v["name"]: v["pair"] for v in test_models.values()}
    test_ids = split_call_ids(cache, "test")
    target, lengths, states = evaluation_rows(manifest, raw, test_ids, needed)
    reference = json.loads((ROOT / "results" / "short60" / "delay_exceedance.json").read_text(encoding="utf8"))
    if (len(lengths), len(target), int(target.sum())) != tuple(reference[key] for key in ("test_calls", "test_origins", "test_events")):
        raise ValueError("The test sample differs from the baseline comparison")
    scorecard = {key: reference["scores"][key] for key in ("laplace_baseline", "logistic", "neural")}
    prior = scorecard["laplace_baseline"]["mean_probability"]
    baseline_losses = losses(target, np.broadcast_to(prior, target.shape))
    for key, model in test_models.items():
        p_raw = predict(states[model["name"]], model["cutoffs"])
        p_calibrated = predict(states[model["name"]], model["cutoffs"], model["calibration"])
        scorecard[f"{key} raw"] = evaluate(target, p_raw, lengths, baseline_losses)
        scorecard[f"{key} calibrated"] = evaluate(target, p_calibrated, lengths, baseline_losses)
        print(key, {kind: {m: scorecard[f"{key} {kind}"][m] for m in ("brier", "log_loss", "mean_probability")}
                    for kind in ("raw", "calibrated")}, flush=True)
    output = {"dataset": "testbed", "horizon": HORIZON, "threshold_ms": THRESHOLD_MS, "drift": 0,
              "fitting_calls": len(train_ids), "coefficient_fit_increments": used_increments,
              "validation_calls": len(val_ids), "validation_origins": len(y_val), "simulation_paths_per_candidate": n_paths,
              "selected": selected, "best_gaussian": best_gaussian, "best_empirical": best_empirical,
              "test_calls": len(lengths), "test_origins": len(target), "test_events": int(target.sum()),
              "test_event_rate": float(target.mean()), "candidates": reports, "scores": scorecard}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "arima_delay.json").write_text(json.dumps(output, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "short60")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "short60" / "testbed-arima-risk.npz")
    parser.add_argument("--fit-calls", type=int, default=1500)
    parser.add_argument("--paths", type=int, default=1_000_000)
    parser.add_argument("--file", type=Path, help="Predict from a challenge pickle or five Delay columns in .npy.")
    parser.add_argument("--t", type=int, help="Zero-based index of the last observed row.")
    args = parser.parse_args()
    if args.file:
        history, t = history_from_file(args.file, args.t, short_only=True)
        if history.ndim != 2 or history.shape[1] != 5 or not np.isfinite(history).all():
            parser.error("Expected finite history with five short Delay columns")
        with np.load(args.checkpoint) as model:
            state = conditional_state(history[:, 0].astype(np.float64), *model["coefficients"])[-1]
            probability = predict(state, model["cutoffs"], model["calibration"])
        print(json.dumps({"origin": t, "horizon": HORIZON, "threshold_rise_ms": THRESHOLD_MS,
                          "probability": float(probability)}))
    else:
        if args.fit_calls < 1 or args.paths < 1_000:
            parser.error("Use at least one fitting call and 1000 paths")
        experiment(args.cache, args.output, args.checkpoint, args.fit_calls, args.paths)
