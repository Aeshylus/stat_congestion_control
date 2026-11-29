"""Estimate the probability of a 100 ms Delay rise at any of the next ten rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from scipy.special import expit
import torch
from torch import nn

from delay_data import HORIZON, TARGET_COLUMNS, calls, features
from forecast import history_from_file

THRESHOLD_MS = 100.0
DATASET = "testbed"
ROOT = Path(__file__).resolve().parent


def known_split(cache, name):
    with np.load(cache / "short60" / DATASET / f"{name}.npz") as source:
        x = source["x"]
        current = source["anchor"][:, 1].astype(np.float64)
        highest = source["y"][..., 1].max(axis=1).astype(np.float64)
        return x, highest - current >= THRESHOLD_MS


def baseline_probability(fit):
    """Numerical barrier crossing under the independent Laplace mixture."""
    origin = 100_000
    dx = .02
    barrier = round(THRESHOLD_MS / dx)
    mixture = fit["fits"]["laplace_mixture_3"]["params"]
    center_mass = fit["p_zero_fit"]
    indices = np.arange(1, origin + 1)
    wings = np.zeros(origin)
    for weight, scale in zip(mixture["weights"], mixture["scales_ms"]):
        mass = (1 - fit["p_zero_fit"]) * weight
        center_mass += mass * -np.expm1(-dx / (2 * scale))
        wings += .5 * mass * np.exp(-dx * (indices - .5) / scale) * -np.expm1(-dx / scale)
    kernel = np.r_[wings[::-1], center_mass, wings]

    def crossing(bound):
        before = np.zeros_like(kernel)
        before[origin] = 1
        total = 0.
        index = 2 * origin + bound
        for _ in range(HORIZON):
            distribution = fftconvolve(before, kernel, mode="full")
            total += distribution[index:].sum()
            before.fill(0)
            before[:origin + bound] = distribution[origin:index]
        return total

    # Average the neighboring lattice cutoffs around the 100 ms boundary.
    return (crossing(barrier) + crossing(barrier + 1)) / 2


def architecture(kind, width):
    if kind == "logistic":
        return nn.Sequential(nn.Linear(width, 1))
    if kind == "neural":
        return nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Dropout(.05),
                             nn.Linear(96, 64), nn.SiLU(), nn.Dropout(.05), nn.Linear(64, 1))
    raise ValueError(f"Unknown estimator {kind}")


def fit_calibration(logits, target):
    """Estimate an intercept and positive slope from validation predictions."""
    def loss(theta):
        a, b = theta
        z = a + b * logits
        residual = expit(z) - target
        return (np.logaddexp(0, z) - target * z).mean(), np.array([residual.mean(), (residual * logits).mean()])

    solved = minimize(loss, [0., 1.], method="L-BFGS-B", jac=True, bounds=[(None, None), (.05, 5.)])
    if not solved.success:
        raise RuntimeError(solved.message)
    return tuple(map(float, solved.x))


def fit_estimators(train, validation, device, kinds=("logistic", "neural"), seed=4739):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    tx, ty = (torch.as_tensor(v, device=device, dtype=torch.float32) for v in train)
    vx, vy = (torch.as_tensor(v, device=device, dtype=torch.float32) for v in validation)
    mean = tx.mean(dim=0)
    scale = tx.std(dim=0).clamp_min(.04)
    tx = (tx - mean) / scale
    vx = (vx - mean) / scale
    result = {}
    for kind in kinds:
        torch.manual_seed(seed)
        model = architecture(kind, tx.shape[1]).to(device)
        with torch.no_grad():
            model[-1].bias.fill_(torch.logit(ty.mean()).item())
        if kind == "logistic":
            optimizer = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe",
                                          tolerance_grad=1e-7, tolerance_change=1e-9)

            def closure():
                optimizer.zero_grad(set_to_none=True)
                prediction = model(tx).squeeze(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(prediction, ty)
                loss = loss + .00001 * model[-1].weight.square().sum()
                loss.backward()
                return loss

            optimizer.step(closure)
            best_epoch = None
        else:
            epochs = 28
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, fused=device.type == "cuda")
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0001)
            best = np.inf
            best_state = None
            for epoch in range(epochs):
                model.train()
                for index in torch.randperm(len(tx), device=device).split(4096):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(tx[index]).squeeze(-1)
                    nn.functional.binary_cross_entropy_with_logits(prediction, ty[index]).backward()
                    optimizer.step()
                scheduler.step()
                model.eval()
                with torch.inference_mode():
                    score = nn.functional.binary_cross_entropy_with_logits(model(vx).squeeze(-1), vy).item()
                if score < best:
                    best = score
                    best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                    best_epoch = epoch + 1
                if epoch == 0 or (epoch + 1) % 4 == 0:
                    print(f"neural epoch {epoch + 1:2d}  validation log loss {score:.6f}", flush=True)
            if best_state is None:
                raise RuntimeError("Training did not produce a finite checkpoint")
            model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            logits = model(vx).squeeze(-1).cpu().numpy().astype(np.float64)
        a, b = fit_calibration(logits, validation[1])
        z = a + b * logits
        validation_loss = float((np.logaddexp(0, z) - validation[1] * z).mean())
        print(f"{kind} calibrated validation log loss {validation_loss:.6f}", flush=True)
        result[kind] = {"kind": kind, "state": model.state_dict(), "mean": mean, "scale": scale,
                        "calibration": (a, b), "validation_log_loss": validation_loss, "best_epoch": best_epoch}
    return result


class RiskPredictor:
    def __init__(self, checkpoint, device):
        self.device = device
        self.mean = checkpoint["mean"].to(device)
        self.scale = checkpoint["scale"].to(device)
        self.model = architecture(checkpoint["kind"], len(self.mean)).to(device)
        self.model.load_state_dict(checkpoint["state"])
        self.model.eval()
        self.offset, self.slope = checkpoint["calibration"]

    def probabilities(self, features_x):
        x = torch.as_tensor(features_x, device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            logits = self.model((x - self.mean) / self.scale).squeeze(-1)
            p = torch.sigmoid(self.offset + self.slope * logits).cpu().numpy()
        return p


def all_heldout_predictions(cache, estimators):
    manifest, raw = calls(cache / DATASET)
    with np.load(cache / "short60" / DATASET / "test.npz") as split:
        ids = np.unique(split["call_id"])
    labels, lengths = [], []
    predictions = {name: [] for name in estimators}
    for begin in range(0, len(ids), 40):
        inputs = []
        for i in ids[begin:begin + 40]:
            left, right = manifest["offsets"][i:i + 2]
            history = raw[left:right, 10:15]
            count = len(history) - HORIZON
            if count <= 0:
                continue
            feat, _, _ = features(history, np.arange(count))
            inputs.append(feat)
            y = sliding_window_view(raw[left:right, TARGET_COLUMNS[1]].astype(np.float64), HORIZON + 1)
            labels.append(y[:, 1:].max(axis=1) - y[:, 0] >= THRESHOLD_MS)
            lengths.append(count)
        if inputs:
            x = np.concatenate(inputs)
            for name, estimator in estimators.items():
                predictions[name].append(estimator.probabilities(x))
        if (begin + 40) % 400 == 0:
            print(f"Held-out calls scored {min(begin + 40, len(ids)):,}/{len(ids):,}", flush=True)
    return np.concatenate(labels), np.asarray(lengths), {name: np.concatenate(p) for name, p in predictions.items()}


def losses(y, probability):
    p = np.clip(probability, 1e-8, 1 - 1e-8)
    return (p - y) ** 2, np.where(y, -np.log(p), -np.log1p(-p))


def discrimination(y, p):
    if p.min() == p.max():
        return float(y.mean()), .5
    order = np.argsort(-p, kind="stable")
    ranked = p[order]
    boundaries = np.r_[np.flatnonzero(np.diff(ranked) != 0), len(p) - 1]
    hits = np.cumsum(y[order], dtype=np.int64)[boundaries]
    sizes = boundaries + 1
    recall = hits / hits[-1]
    false_positive_rate = (sizes - hits) / (sizes[-1] - hits[-1])
    average_precision = np.dot(np.diff(recall, prepend=0.), hits / sizes)
    auroc = np.trapezoid(np.r_[0., recall], np.r_[0., false_positive_rate])
    return float(average_precision), float(auroc)


def evaluate(target, probability, lengths, baseline_losses):
    p = np.broadcast_to(probability, target.shape).astype(np.float64, copy=False)
    brier, logloss = losses(target, p)
    ap, auc = discrimination(target, p)
    result = {"brier": float(brier.mean()), "log_loss": float(logloss.mean()),
              "mean_probability": float(p.mean()), "average_precision": ap, "roc_auc": auc}
    if p.min() != p.max():
        cutoff = np.quantile(p, .99)
        high = p >= cutoff
        result["top_1pct"] = {"call_origins": int(high.sum()), "risk_cutoff": float(cutoff),
                              "mean_probability": float(p[high].mean()), "event_rate": float(target[high].mean()),
                              "fraction_of_events": float(target[high].sum() / target.sum())}
    limits = [0., .001, .003, .01, .03, .1, .3, .6, 1.]
    reliability = []
    for low, high in zip(limits, limits[1:]):
        indices = (p >= low) & (p < high)
        if indices.any():
            reliability.append({"count": int(indices.sum()), "prediction": float(p[indices].mean()),
                                "observed": float(target[indices].mean())})
    result["reliability"] = reliability
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    rng = np.random.default_rng(791)
    for name, actual, baseline in zip(("brier", "log_loss"), (brier, logloss), baseline_losses):
        per_call_a = np.add.reduceat(actual, starts)
        per_call_b = np.add.reduceat(baseline, starts)
        estimates = []
        for _ in range(20):
            sampled = rng.integers(len(starts), size=(100, len(starts)))
            estimates.append(1 - per_call_a[sampled].sum(axis=1) / per_call_b[sampled].sum(axis=1))
        result[f"{name}_gain"] = float(1 - actual.mean() / baseline.mean())
        result[f"{name}_gain_ci95"] = np.quantile(np.concatenate(estimates), [.025, .975]).tolist()
    return result


def train_and_evaluate(cache, output, checkpoint_path, device):
    train = known_split(cache, "train")
    validation = known_split(cache, "validation")
    print(f"Training origins {len(train[1]):,}, positive {train[1].sum():,}", flush=True)
    models = fit_estimators(train, validation, device)
    selected = min(models, key=lambda name: models[name]["validation_log_loss"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(models[selected], checkpoint_path)
    estimators = {name: RiskPredictor(checkpoint, device) for name, checkpoint in models.items()}
    target, lengths, predictions = all_heldout_predictions(cache, estimators)
    fit = json.loads((ROOT / "results" / "short60" / "delay_increment_fit.json").read_text(encoding="utf8"))[DATASET]
    prior = baseline_probability(fit)
    baseline_losses = losses(target, np.broadcast_to(prior, target.shape))
    scores = {}
    methods = {"laplace_baseline": prior, "constant_train_rate": train[1].mean(), **predictions}
    for name, p in methods.items():
        scores[name] = evaluate(target, p, lengths, baseline_losses)
        print(name, {k: scores[name][k] for k in ("brier", "log_loss", "average_precision", "mean_probability")}, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"dataset": DATASET, "nominal_step_ms": 60, "threshold_ms": THRESHOLD_MS,
        "horizon": HORIZON, "training_origins": len(train[1]), "validation_origins": len(validation[1]),
        "test_calls": len(lengths), "test_origins": len(target), "test_events": int(target.sum()),
        "test_event_rate": float(target.mean()), "selected": selected,
        "validation_log_loss": {k: v["validation_log_loss"] for k, v in models.items()},
        "scores": scores}, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "short60" / "delay_exceedance.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "short60" / "testbed-exceedance.pt")
    parser.add_argument("--file", type=Path, help="Estimate risk from a testbed pickle or five short Delay columns in a .npy file.")
    parser.add_argument("--t", type=int, help="Zero-based last known row for prediction.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.file:
        device = torch.device(args.device or "cpu")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        history, t = history_from_file(args.file, args.t, short_only=True)
        if history.ndim != 2 or history.shape[1] != 5 or not np.isfinite(history).all():
            parser.error("Expected finite history with five short Delay columns")
        x, _, _ = features(history, [len(history) - 1])
        predictor = RiskPredictor(checkpoint, device)
        print(json.dumps({"origin": t, "horizon": HORIZON, "threshold_rise_ms": THRESHOLD_MS,
                          "probability": float(predictor.probabilities(x)[0])}))
    else:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        train_and_evaluate(args.cache, args.output, args.checkpoint, device)
