"""Forecast a joint path from a challenge pickle or Delay history in a .npy file."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from delay_data import HORIZON, SHORT_MI_MS, TARGETS, features
from train import candidate_models, draw_paths, load_model


def predict(history, models, horizon=10, draws=4096, seed=91):
    """Return (draws, horizon, targets) from rows through and including T."""
    history = np.asarray(history, dtype=np.float32)
    input_width = 5 * models[0].n_series
    if history.ndim != 2 or history.shape[1] != input_width or len(history) == 0:
        raise ValueError(f"Expected nonempty (rows, {input_width}) Delay-only history")
    if not np.isfinite(history).all():
        raise ValueError("Delay history must be finite")
    if not 1 <= horizon <= HORIZON or draws < 1:
        raise ValueError("horizon must be in 1..10 and draws must be positive")
    x, anchor, _ = features(history, [len(history) - 1])
    device = next(models[0].parameters()).device
    inputs = tuple(torch.as_tensor(array, device=device) for array in (x, anchor))
    generator = torch.Generator(device=device).manual_seed(seed)
    chunks = []
    for start in range(0, draws, 4096):
        paths = draw_paths(models, *inputs, min(4096, draws - start), generator)
        chunks.append(paths[0, :, :horizon].cpu().numpy())
    return np.concatenate(chunks)


def history_from_file(path, t, short_only=False):
    if path.suffix.lower() == ".pkl":
        delay_columns = slice(40, 45 if short_only else 50)
        with path.open("rb") as stream:
            source = pickle.load(stream)["observations"][:, delay_columns]
    else:
        source = np.load(path, allow_pickle=False)
    if t is None:
        t = len(source) - 1
    if not 0 <= t < len(source):
        raise ValueError(f"T must be in 0..{len(source) - 1}")
    return source[:t + 1], t


def summarize(paths, threshold):
    levels = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    quantiles = np.quantile(paths, levels, axis=0)
    peaks = paths.max(axis=1)
    peak_quantiles = np.quantile(peaks, levels, axis=0)
    report = {"horizons": list(range(1, paths.shape[1] + 1)), "draws": len(paths), "targets": {}}
    for i, name in enumerate(TARGETS[:paths.shape[-1]]):
        target = {"quantiles_ms": {str(p): q[:, i].tolist() for p, q in zip(levels, quantiles)},
                  "peak_quantiles_ms": {str(p): float(q[i]) for p, q in zip(levels, peak_quantiles)}}
        if threshold is not None:
            target["peak_exceeds_threshold_probability"] = float((peaks[:, i] > threshold).mean())
        report["targets"][name] = target
    if threshold is not None:
        report["threshold_ms"] = threshold
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--dataset", required=True, choices=("emulated", "testbed"))
    parser.add_argument("--short-only", action="store_true", help="Only the 60 ms MI, using five short Delay columns.")
    parser.add_argument("--t", type=int, help="Zero-based last known row. Defaults to the last row of the file.")
    parser.add_argument("--horizon", type=int, choices=range(1, HORIZON + 1), default=10)
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--threshold", type=float, help="Also estimate P(max over the horizon > threshold).")
    root = Path(__file__).resolve().parent
    parser.add_argument("--models", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--model", type=Path, help="Use this checkpoint instead of the validation winner.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--paths", type=Path, help="Optionally save joint scenarios to this .npz file.")
    args = parser.parse_args()
    if args.threshold is not None and not np.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    if args.model:
        model_name, models = args.model.name, (load_model(args.model, args.device),)
    else:
        mode = "short60" if args.short_only else "."
        metrics_path = args.metrics or root / "results" / mode / "metrics.json"
        models_dir = args.models or root / "models" / mode
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        selection = metrics["datasets"][args.dataset]["selection"]
        selection_key = "one_step_winner" if args.short_only and args.horizon == 1 else "winner"
        model_name = selection[selection_key]
        models = candidate_models(models_dir, args.dataset, args.device, [model_name])[model_name]
    torch.set_num_threads(4)
    history, t = history_from_file(args.file, args.t, args.short_only)
    paths = predict(history, models, args.horizon, args.draws, args.seed)
    targets = TARGETS[:paths.shape[-1]]
    summary = summarize(paths, args.threshold)
    if args.short_only:
        summary["monitor_interval_ms"] = SHORT_MI_MS
        summary["nominal_horizons_ms"] = [h * SHORT_MI_MS for h in summary["horizons"]]
    if args.paths is not None:
        np.savez_compressed(args.paths, paths_ms=paths, targets=np.asarray(targets), origin=t)
    print(json.dumps({"model": model_name, "dataset": args.dataset, "origin": t,
                      **summary}, indent=2))
