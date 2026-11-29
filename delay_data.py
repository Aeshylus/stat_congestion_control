"""Build causal features from Delay and targets from the two delay metrics."""

import hashlib
import json
from pathlib import Path

import numpy as np

HORIZON = 10
SHORT_MI_MS = 60
TARGETS = ("queue_60ms", "delay_60ms", "queue_600ms", "delay_600ms")
TARGET_COLUMNS = [0, 10, 5, 15]  # In the extracted block, original columns 30, 40, 35, 45.
LAGS = np.array([1, 2, 3, 4, 5, 7, 10, 15, 22, 32, 48, 72, 108, 160])
WINDOWS = (4, 12, 36, 120)


def features(history, t):
    """Use five Delay columns per MI width, newest first within each width."""
    t = np.asarray(t, dtype=np.int64)
    past = history[:, ::5]
    n_series = past.shape[1]
    delay = past[t]
    observed_lags = history[t] - np.repeat(delay, 5, axis=1)
    row_lags = past[np.maximum(0, t[:, None] - LAGS)] - delay[:, None]
    # A minimum of MI averages is a causal proxy for the running packet minimum.
    # Exact zeros can be initial placeholders. Include both zero-masked and raw minima.
    mins = np.minimum.accumulate(past, axis=0)[t]
    nonzero_mins = np.minimum.accumulate(np.where(past == 0, np.inf, past), axis=0)[t]
    nonzero_mins = np.where(np.isfinite(nonzero_mins), nonzero_mins, mins)
    base = mins.min(axis=1, keepdims=True)
    qproxy = np.maximum(0, delay - base)
    anchor = np.stack((qproxy, delay), axis=-1).reshape(len(t), -1)
    change = np.abs(np.diff(past, axis=0, prepend=past[:1]))
    cumulative = np.concatenate((np.zeros((1, 3 * n_series)), np.cumsum(np.column_stack((past, change, change != 0)), axis=0, dtype=np.float64)))
    summaries = []
    for window in WINDOWS:
        start = np.maximum(0, t + 1 - window)
        mean = (cumulative[t + 1] - cumulative[start]) / (t + 1 - start)[:, None]
        mean[:, :n_series] -= delay
        summaries.append(mean)
    x = np.column_stack((delay, qproxy, delay - nonzero_mins, observed_lags,
                         row_lags.reshape(len(t), -1), *summaries))
    # Low-dimensional distance for selecting analogue states, in order of importance.
    if n_series == 1:
        analog = np.column_stack((qproxy, summaries[1][:, 1], summaries[0][:, 0],
                                  summaries[2][:, 0], summaries[1][:, 2], base,
                                  observed_lags[:, 1:4].mean(axis=1)))
        scales = [6, 1.5, 2, 3, .1, 30, 3]
    else:
        analog = np.column_stack((qproxy[:, 0], qproxy[:, 1], delay[:, 0] - delay[:, 1],
                                  summaries[1][:, 2:4], summaries[0][:, 0],
                                  summaries[2][:, 0], summaries[1][:, 4], base[:, 0]))
        scales = [6, 6, 4, 1.5, 1, 2, 3, .1, 30]
    return (np.arcsinh(x / 8).astype(np.float32), anchor.astype(np.float32),
            np.arcsinh(analog / np.array(scales)).astype(np.float32))


def calls(cache):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    offsets = manifest["offsets"]
    raw = np.memmap(cache / "delays.f32", mode="r", dtype=np.float32, shape=(offsets[-1], 20))
    return manifest, raw


def split_key(call, digest, newest_delay_column=10):
    # Keep nontrivial identical prefixes together even if the file ends differently.
    prefix = np.ascontiguousarray(call[:128])
    if len(prefix) == 128 and len(np.unique(prefix[:, newest_delay_column])) >= 12:
        digest = hashlib.blake2b(prefix, digest_size=16).hexdigest()
    return int(digest[:12], 16) / 16 ** 12


def build_dataset(cache: Path, output: Path, train_per_call, eval_per_call, short_only=False):
    manifest, raw = calls(cache)
    split_size = 3
    parts = [[[], [], [], [], []] for _ in range(split_size)]
    counts = [0] * split_size
    skipped = 0
    output.mkdir(parents=True, exist_ok=True)
    target_columns = TARGET_COLUMNS[:2] if short_only else TARGET_COLUMNS
    for i, digest in enumerate(manifest["digests"]):
        start, end = manifest["offsets"][i:i + 2]
        call = raw[start:end]
        history = call[:, 10:15] if short_only else call[:, 10:20]
        targets = call[:, target_columns]
        checked = (history, targets) if short_only else (call,)
        if len(call) <= HORIZON or not all(np.isfinite(block).all() for block in checked):
            skipped += 1
            continue
        if short_only:
            digest = hashlib.blake2b(np.ascontiguousarray(history), digest_size=16).hexdigest()
            u = split_key(history, digest, newest_delay_column=0)
        else:
            u = split_key(call, digest)
        split = 0 if u < .8 else 1 if u < .9 else 2
        counts[split] += 1
        rng = np.random.default_rng(int(digest[-12:], 16))
        cap = train_per_call if split == 0 else eval_per_call
        n = len(call) - HORIZON
        # Randomize a point within each time stratum to cover the call uniformly.
        edges = np.linspace(0, n, min(cap, n) + 1, dtype=np.int64)
        t = rng.integers(edges[:-1], edges[1:])
        x, anchor, analog = features(history, t)
        y = targets[t[:, None] + np.arange(1, HORIZON + 1)]
        blocks = [x, anchor, analog, y, np.full(len(t), i, dtype=np.int32)]
        for collection, block in zip(parts[split], blocks):
            collection.append(block)
    for name, columns, count in zip(("train", "validation", "test"), parts, counts):
        arrays = dict(zip(("x", "anchor", "analog", "y", "call_id"), map(np.concatenate, columns)))
        np.savez(output / f"{name}.npz", **arrays)
        print(f"{output.name} {name}: {count:,} calls, {len(arrays['y']):,} origins", flush=True)
    (output / "sampling.json").write_text(json.dumps({"files": manifest["files"],
        "rows": len(raw), "duplicates": manifest["duplicates"], "skipped": skipped,
        "call_counts": counts, "train_per_call": train_per_call, "eval_per_call": eval_per_call}), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--train-per-call", type=int, default=96)
    parser.add_argument("--eval-per-call", type=int, default=40)
    parser.add_argument("--short-only", action="store_true", help="Use 60 ms MI columns only.")
    args = parser.parse_args()
    for dataset in ("emulated", "testbed"):
        path = args.cache / dataset
        output = args.cache / "short60" / dataset if args.short_only else path
        build_dataset(path, output, args.train_per_call, args.eval_per_call, args.short_only)
