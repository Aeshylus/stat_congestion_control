"""Train a delay-only conditional scenario model on a call-level split."""

import argparse
from pathlib import Path

import numpy as np
import torch

from delay_model import NOISE_DIM, N_TARGETS, ScenarioNetwork, fair_crps_torch, neural_inputs, training_loss


def fit(data, output, epochs, width, batch_size, seed, device, shared_offset):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with np.load(data / "train.npz") as f:
        x, anchor = neural_inputs(f, device)
        y = torch.as_tensor(f["y"], device=device)
    with np.load(data / "validation.npz") as f:
        rng = np.random.default_rng(431)
        take = rng.choice(len(f["call_id"]), min(len(f["call_id"]), 8192), replace=False)
        validation = tuple(torch.as_tensor(f[k][take], device=device) for k in ("x", "anchor", "y"))
    print(f"Training {output.name}: {len(y):,} origins on {device}", flush=True)
    model = ScenarioNetwork(x.shape[1], width, shared_offset, y.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.00012)
    best = np.inf
    for epoch in range(epochs):
        model.train()
        for index in torch.randperm(len(y), device=device).split(batch_size):
            z = torch.randn(len(index), 8, NOISE_DIM, device=device)
            paths = model(x[index], anchor[index], z)
            loss = training_loss(paths, y[index], anchor[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=20.)
            optimizer.step()
        scheduler.step()
        model.eval()
        scores = []
        generator = torch.Generator(device=device).manual_seed(4188)
        with torch.inference_mode():
            for vx, va, vy in zip(*(v.split(512) for v in validation)):
                z = torch.randn(len(vx), 64, NOISE_DIM, generator=generator, device=device)
                score = fair_crps_torch(model(vx, va, z), vy).mean((1, 2))
                scores.append(score)
        value = torch.cat(scores).mean().item()
        print(f"{data.name} seed={seed} epoch={epoch + 1}/{epochs} validation CRPS={value:.5f}", flush=True)
        if np.isfinite(value) and value < best:
            best = value
            settings = {"model": model.state_dict(), "input_width": x.shape[1],
                        "width": width, "validation_crps": best, "epoch": epoch + 1, "seed": seed,
                        "shared_offset": shared_offset, "n_targets": y.shape[-1]}
            temporary = output.with_suffix(".tmp")
            torch.save(settings, temporary)
            temporary.replace(output)
    if not np.isfinite(best):
        raise RuntimeError(f"Training did not produce a finite model for {data.name}")


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = ScenarioNetwork(saved["input_width"], saved["width"], saved.get("shared_offset", False),
                            saved.get("n_targets", N_TARGETS)).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


NEURAL_CHECKPOINTS = {
    "neural": ("181",),
    "neural_shared_offset": ("181-shared",),
    "neural_shared_offset_wide": ("827-shared",),
    "neural_shared_ensemble": ("181-shared", "827-shared"),
}


def candidate_models(directory, dataset, device="cpu", names=None):
    names = NEURAL_CHECKPOINTS if names is None else names
    suffixes = {suffix for name in names for suffix in NEURAL_CHECKPOINTS[name]}
    models = {suffix: load_model(directory / f"{dataset}-{suffix}.pt", device) for suffix in suffixes}
    return {name: tuple(models[suffix] for suffix in NEURAL_CHECKPOINTS[name]) for name in names}


def draw_paths(models, x, anchor, count, generator):
    with torch.inference_mode():
        z = torch.randn(len(x), count, NOISE_DIM, device=x.device, generator=generator)
        if len(models) == 1:
            return models[0](x, anchor, z)
        choose = torch.rand((len(x), count, 1, 1), device=x.device, generator=generator) < .5
        return torch.where(choose, models[0](x, anchor, z), models[1](x, anchor, z))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--dataset", choices=("emulated", "testbed"), action="append")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=181)
    parser.add_argument("--shared-offset", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.models.mkdir(parents=True, exist_ok=True)
    for dataset in args.dataset or ("emulated", "testbed"):
        suffix = "-shared" if args.shared_offset else ""
        fit(args.cache / dataset, args.models / f"{dataset}-{args.seed}{suffix}.pt", args.epochs,
            args.width, args.batch_size, args.seed, torch.device(args.device), args.shared_offset)
