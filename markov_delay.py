"""Predict the 100 ms Delay barrier with Markov-switching Laplace increments."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit, logit
import torch

from arima_delay import get_delay, split_call_ids
from delay_data import HORIZON, calls
from delay_exceedance import ROOT, THRESHOLD_MS, evaluate, fit_calibration, losses
from forecast import history_from_file

VARIANTS = ((3, False), (3, True), (5, True))
TRAIN_LENGTH = 192


def training_clips(cache, manifest, raw):
    ids = split_call_ids(cache, "train")
    rng = np.random.default_rng(7231)
    clips, previous = [], []
    for i in ids:
        r = np.diff(get_delay(manifest, raw, i)).astype(np.float32)
        if len(r) < TRAIN_LENGTH:
            continue
        start = rng.integers(len(r) - TRAIN_LENGTH + 1)
        clips.append(r[start:start + TRAIN_LENGTH])
        previous.append(r[start - 1] if start else 0.)
    now = np.ascontiguousarray(np.stack(clips, axis=1))
    prior = np.vstack((np.asarray(previous, dtype=np.float32), now[:-1]))
    return now, prior


def log_emissions(now, prior, p_zero, scale, slope):
    delta = (now[..., None] - prior[..., None] * slope).abs()
    nonzero = torch.log1p(-p_zero) - torch.log(2 * scale) - delta / scale
    return torch.where(now[..., None] == 0., torch.log(p_zero), nonzero)


def forward(emissions, transition, prior):
    """Scaled filter for independent columns of observations."""
    filtered = torch.empty_like(emissions)
    weighted = emissions[0] * prior
    normalizer = weighted.sum(dim=1, keepdim=True)
    filtered[0] = weighted / normalizer
    loglike = normalizer.log().sum()
    for t in range(1, len(emissions)):
        weighted = (filtered[t - 1] @ transition) * emissions[t]
        normalizer = weighted.sum(dim=1, keepdim=True)
        filtered[t] = weighted / normalizer
        loglike += normalizer.log().sum()
    return filtered, loglike


def smooth(emissions, transition, filtered):
    """Backward pass yielding the smoothed states and expected transition counts."""
    posterior = torch.empty_like(filtered)
    posterior[-1] = filtered[-1]
    future = torch.ones_like(filtered[0])
    counts = torch.zeros_like(transition)
    for t in range(len(filtered) - 2, -1, -1):
        likelihood = emissions[t + 1] * future
        denominator = ((filtered[t] @ transition) * likelihood).sum(dim=1, keepdim=True)
        weights = likelihood / denominator
        counts += filtered[t].T @ weights
        future = weights @ transition.T
        posterior[t] = filtered[t] * future
    return posterior, counts * transition


def stationary(transition):
    a = transition.astype(np.float64).T.copy() - np.eye(len(transition))
    a[-1] = 1.
    b = np.zeros(len(transition))
    b[-1] = 1.
    prior = np.maximum(0., np.linalg.solve(a, b))
    return (prior / prior.sum()).astype(np.float32)


def fit_markov(train, k, autoregressive, device, iterations):
    now, prior = (torch.as_tensor(r, device=device) for r in train)
    nonzero = now != 0
    p_zero = torch.linspace(.22, .04, k, device=device)
    scale = torch.as_tensor(np.geomspace(1.4, 48., k), device=device, dtype=torch.float32)
    init = scale.pow(-.7)
    init /= init.sum()
    transition = .95 * torch.eye(k, device=device) + .05 * init[None]
    slope = torch.zeros(k, device=device)
    nonzero_f = nonzero[..., None].float()
    if autoregressive:
        regression_rows = torch.nonzero((nonzero & (prior != 0.)).flatten(), as_tuple=True)[0]
        lagged = prior.flatten()[regression_rows]
        ratios = now.flatten()[regression_rows] / lagged
        sorted_ratios, order = ratios.sort()
        regression_rows = regression_rows[order]
        lag_abs = prior.flatten()[regression_rows].abs()

    previous_score = -np.inf
    for iteration in range(iterations):
        logp = log_emissions(now, prior, p_zero, scale, slope)
        maximum = logp.amax(dim=-1)
        emissions = (logp - maximum[..., None]).exp()
        filtered, ll = forward(emissions, transition, init)
        posterior, transitions = smooth(emissions, transition, filtered)
        score = ((ll + maximum.sum()) / now.numel()).item()
        if not np.isfinite(score):
            raise RuntimeError("Non-finite Markov likelihood")
        if iteration == 0 or (iteration + 1) % 10 == 0:
            print(f"{k} states AR={autoregressive} iteration {iteration + 1:2d} likelihood per increment {score:.6f}", flush=True)
        if iteration > 12 and abs(score - previous_score) < 1e-5:
            break
        previous_score = score
        transitions += .01
        transition = transitions / transitions.sum(dim=1, keepdim=True)
        init = posterior[0].mean(dim=0)
        init /= init.sum()
        effective_nz = (posterior * nonzero_f).sum(dim=(0, 1)).clamp_min(.1)
        effective_total = posterior.sum(dim=(0, 1)).clamp_min(.1)
        p_zero = (1. - effective_nz / effective_total).clamp(.0001, .9999)
        if autoregressive:
            weights = posterior.reshape(-1, k)[regression_rows] * lag_abs[:, None]
            cumulative = weights.cumsum(dim=0)
            median_index = (cumulative < .5 * cumulative[-1]).sum(dim=0)
            slope = sorted_ratios[median_index].clamp(-.9, 0.)
        residual = (now[..., None] - prior[..., None] * slope).abs()
        scale = ((posterior * nonzero_f * residual).sum(dim=(0, 1)) / effective_nz).clamp_min(.01)

    def array(t):
        return t.cpu().numpy()

    order = np.argsort(array(scale))
    a = array(transition)[np.ix_(order, order)]
    return {"transition": a, "prior": stationary(a), "p_zero": array(p_zero)[order],
            "scale": array(scale)[order], "slope": array(slope)[order], "iterations": iteration + 1,
            "training_log_likelihood_per_increment": float(score)}


def critical_increments(model, n_paths):
    """Sort critical current increments by starting regime for the 10-step barrier."""
    rng = np.random.default_rng(93472)
    transition = np.cumsum(model["transition"].astype(np.float64), axis=1)
    transition[:, -1] = 1.
    k = len(transition)
    all_cutoffs = []
    for initial in range(k):
        regime = np.full(n_paths, initial, dtype=np.int64)
        lag_factor = np.ones(n_paths)
        lag_noise = np.zeros(n_paths)
        accumulated_factor = np.zeros(n_paths)
        accumulated_noise = np.zeros(n_paths)
        cutoffs = np.full(n_paths, -np.inf)
        for _ in range(HORIZON):
            regime = np.sum(rng.random(n_paths)[:, None] >= transition[regime], axis=1)
            active = rng.random(n_paths) >= model["p_zero"][regime]
            phi = model["slope"][regime]
            lag_factor = np.where(active, phi * lag_factor, 0.)
            lag_noise = np.where(active, phi * lag_noise + rng.laplace(0., model["scale"][regime]), 0.)
            accumulated_factor += lag_factor
            accumulated_noise += lag_noise
            this_step = np.full(n_paths, -np.inf)
            np.divide(THRESHOLD_MS - accumulated_noise, accumulated_factor, out=this_step, where=accumulated_factor < 0.)
            this_step[(accumulated_factor == 0.) & (accumulated_noise >= THRESHOLD_MS)] = np.inf
            np.maximum(cutoffs, this_step, out=cutoffs)
        cutoffs.sort()
        all_cutoffs.append(cutoffs)
    return np.stack(all_cutoffs)


def packed_evaluation(cache, manifest, raw, split, cap=None):
    ids = split_call_ids(cache, split)
    widths = np.diff(manifest["offsets"])[ids]
    now = np.zeros((widths.max(), len(ids)), dtype=np.float32)
    lengths, labels, times, columns = [], [], [], []
    for col, (i, width) in enumerate(zip(ids, widths)):
        delay = get_delay(manifest, raw, i)
        now[1:width, col] = np.diff(delay)
        windows = sliding_window_view(delay, HORIZON + 1)
        n = len(windows)
        indices = (np.arange(n, dtype=np.int32) if cap is None or cap >= n
                   else np.linspace(0, n - 1, cap, dtype=np.int32))
        sample = windows[indices]
        lengths.append(len(indices))
        labels.append(sample[:, 1:].max(axis=1) - sample[:, 0] >= THRESHOLD_MS)
        times.append(indices)
        columns.append(np.full(len(indices), col, dtype=np.int16))
    return now, np.concatenate(times), np.concatenate(columns), np.concatenate(labels), np.asarray(lengths)


def predict(packed, model, cutoffs, device):
    values, times, columns, _, _ = packed
    p_zero, scale, slope, transition, init = (torch.as_tensor(model[key], device=device)
                                             for key in ("p_zero", "scale", "slope", "transition", "prior"))
    output = np.empty(len(times), dtype=np.float64)
    # Filter in blocks of calls to bound the size of the padded arrays during inference.
    with torch.inference_mode():
        for start in range(0, values.shape[1], 256):
            stop = start + 256
            a, b = np.searchsorted(columns, [start, stop])
            t = times[a:b]
            c = columns[a:b] - start
            now = torch.as_tensor(np.ascontiguousarray(values[:t.max() + 1, start:stop]), device=device)
            prior = torch.cat((torch.zeros_like(now[:1]), now[:-1]))
            likelihood = log_emissions(now, prior, p_zero, scale, slope)
            emissions = (likelihood - likelihood.amax(dim=-1, keepdim=True)).exp()
            emissions[0] = 1.
            posterior = forward(emissions, transition, init)[0][t.astype(np.int64), c.astype(np.int64)].cpu().numpy()
            current = values[t, columns[a:b]]
            p = np.zeros(b - a)
            for k, samples in enumerate(cutoffs):
                hits = len(samples) - np.searchsorted(samples, current, side="left")
                p += posterior[:, k] * ((hits + .5) / (len(samples) + 1))
            output[a:b] = p
    return output


def experiment(cache, output, checkpoint, device, paths, iterations, variants=VARIANTS):
    torch.set_num_threads(4)
    manifest, raw = calls(cache / "testbed")
    training = training_clips(cache, manifest, raw)
    val = packed_evaluation(cache, manifest, raw, "validation", cap=80)
    y_val = val[3]
    print(f"Training from {training[0].shape[1]:,} calls, {training[0].size:,} increments", flush=True)
    models = {}
    for k, ar in variants:
        name = f"{k}_states_" + ("switching_ar1" if ar else "hmm")
        model = fit_markov(training, k, ar, device, iterations)
        cutoffs = critical_increments(model, paths)
        p = predict(val, model, cutoffs, device)
        offset, slope = fit_calibration(logit(p), y_val)
        calibration = (offset, slope)
        calibrated = expit(offset + slope * logit(p))
        raw_loss = float(losses(y_val, p)[1].mean())
        validation_loss = float(losses(y_val, calibrated)[1].mean())
        models[name] = {"model": model, "cutoffs": cutoffs, "calibration": calibration,
                        "validation_raw_log_loss": raw_loss, "validation_calibrated_log_loss": validation_loss}
        print(f"{name}: validation raw {raw_loss:.6f}  calibrated {validation_loss:.6f}", flush=True)
    selected = min(models, key=lambda name: models[name]["validation_calibrated_log_loss"])
    winner = models[selected]
    del val
    test = packed_evaluation(cache, manifest, raw, "test")
    target, lengths = test[3:]
    reference = json.loads((ROOT / "results" / "short60" / "delay_exceedance.json").read_text(encoding="utf8"))
    if (len(lengths), len(target), int(target.sum())) != tuple(reference[k] for k in ("test_calls", "test_origins", "test_events")):
        raise ValueError("The held-out origins differ from the baseline comparison")
    baseline = reference["scores"]["laplace_baseline"]["mean_probability"]
    baseline_losses = losses(target, np.broadcast_to(baseline, target.shape))
    p = predict(test, winner["model"], winner["cutoffs"], device)
    a, b = winner["calibration"]
    scores = {name: reference["scores"][name] for name in ("laplace_baseline", "logistic", "neural")}
    for name, probabilities in (("markov_raw", p), ("markov_calibrated", expit(a + b * logit(p)))):
        scores[name] = evaluate(target, probabilities, lengths, baseline_losses)
        print(name, {m: scores[name][m] for m in ("brier", "log_loss", "mean_probability", "average_precision")}, flush=True)

    def metadata(entry):
        values = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in entry["model"].items()}
        return {**values, **{k: v for k, v in entry.items() if k not in ("model", "cutoffs")}}

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(checkpoint, **winner["model"], cutoffs=winner["cutoffs"], calibration=winner["calibration"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"horizon": HORIZON, "threshold_rise_ms": THRESHOLD_MS,
        "training_calls": training[0].shape[1], "training_increments": training[0].size,
        "simulation_paths_per_regime": paths, "test_calls": len(lengths), "test_origins": len(target),
        "test_events": int(target.sum()), "test_event_rate": float(target.mean()), "selected": selected,
        "candidates": {k: metadata(v) for k, v in models.items()}, "scores": scores}, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--three-regimes", action="store_true", help="Use the three-regime Markov-switching AR(1) model.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--paths", type=int, default=500_000)
    parser.add_argument("--iterations", type=int, default=45)
    parser.add_argument("--file", type=Path, help="Predict from a challenge pickle or five short Delay columns in .npy.")
    parser.add_argument("--t", type=int, help="Zero-based index of the last observed row.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if not args.file and torch.cuda.is_available() else "cpu"))
    suffix = "-3" if args.three_regimes else ""
    checkpoint = args.checkpoint or ROOT / "models" / "short60" / f"testbed-markov-risk{suffix}.npz"
    if args.file:
        history, t = history_from_file(args.file, args.t, short_only=True)
        if history.ndim != 2 or history.shape[1] != 5 or not np.isfinite(history).all():
            parser.error("Expected finite history with five short Delay columns")
        d = history[:, 0].astype(np.float64)
        now = np.diff(d, prepend=d[0]).astype(np.float32)[:, None]
        with np.load(checkpoint) as model:
            raw_p = predict((now, np.array([t]), np.array([0]), None, None), model, model["cutoffs"], device)[0]
            a, b = model["calibration"]
        print(json.dumps({"origin": t, "horizon": HORIZON, "threshold_rise_ms": THRESHOLD_MS,
                          "probability": float(expit(a + b * logit(raw_p)))}))
    else:
        if args.paths < 1000 or args.iterations < 1:
            parser.error("Use at least one EM iteration and 1000 simulated paths")
        output = args.output or ROOT / "results" / "short60" / f"markov_delay{suffix}.json"
        variants = ((3, True),) if args.three_regimes else VARIANTS
        experiment(args.cache, output, checkpoint, device, args.paths, args.iterations, variants)
