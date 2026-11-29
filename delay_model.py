"""Conditional delay distributions and joint scenario generation."""

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from delay_data import HORIZON, TARGETS, WINDOWS

N_TARGETS = len(TARGETS)
NOISE_DIM = 12


class ScenarioNetwork(nn.Module):
    """A nonlinear autoregression with a shared noise vector for the entire path."""

    def __init__(self, input_width, width=128, shared_offset=False, n_targets=N_TARGETS):
        super().__init__()
        self.shared_offset = shared_offset
        self.n_targets = n_targets
        self.n_series = n_targets // 2
        outputs = self.n_series * HORIZON + 1 if shared_offset else HORIZON * n_targets
        self.encoder = nn.Sequential(nn.Linear(input_width, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU())
        self.location = nn.Linear(width, outputs)
        self.noise_layer = nn.Linear(NOISE_DIM, width)
        self.noise_scale = nn.Linear(width, width)
        self.scenario = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                      nn.Linear(width, outputs))
        with torch.no_grad():
            self.location.weight.mul_(.1)
            self.scenario[-1].weight.mul_(.4)

    def forward(self, x, anchor, noise):
        state = self.encoder(x)
        perturbation = self.noise_layer(noise) * (1 + torch.tanh(self.noise_scale(state))[:, None])
        z = self.location(state)[:, None] + self.scenario(state[:, None] + perturbation)
        # Recent absolute increments and the distance above the running minimum
        # give a local scale. Their columns are defined in delay_data.features.
        summary_start = x.shape[1] - len(WINDOWS) * 3 * self.n_series
        recent_change = 8 * torch.sinh(x[:, summary_start + self.n_series:summary_start + 2 * self.n_series])
        scale = 3 + .45 * recent_change + .045 * anchor[:, ::2]
        scale = scale.clamp(3, 160)
        if self.shared_offset:
            delay = anchor[:, None, None, 1::2] + scale[:, None, None] * z[..., :-1].unflatten(-1, (HORIZON, self.n_series))
            base = anchor[:, 0] - anchor[:, 1]
            base_scale = (6 + .05 * base.abs()).clamp(max=160)
            base = (base[:, None] + base_scale[:, None] * z[..., -1]).clamp_min(0)
            base = torch.maximum(base[..., None], -delay.amin(dim=-1)).cummax(dim=-1).values
            queue = (delay + base[..., None]).clamp_min(0)
            return torch.stack((queue, delay), dim=-1).flatten(-2)
        z = z.reshape(len(x), -1, HORIZON, self.n_targets)
        paths = anchor[:, None, None] + scale.repeat_interleave(2, dim=1)[:, None, None] * z
        lower = paths.new_tensor([0., -torch.inf]).repeat(self.n_series)
        return torch.maximum(paths, lower)


def neural_inputs(arrays, device):
    return tuple(torch.as_tensor(arrays[key], device=device) for key in ("x", "anchor"))


def fair_crps_torch(samples, truth):
    size = samples.shape[1]
    rank = torch.arange(size, device=samples.device, dtype=samples.dtype)
    weights = (2 * rank - size + 1) / (size * (size - 1))
    ordered = samples.sort(dim=1).values
    return (samples - truth[:, None]).abs().mean(dim=1) - (ordered * weights[None, :, None, None]).sum(dim=1)


def training_loss(paths, truth, anchor):
    crps = fair_crps_torch(paths, truth).mean(dim=(1, 2))
    # The cyclic pairs are independent draws and give an unbiased estimate of
    # the pair-distance term. Energy terms cover whole paths and path increments.
    def energy(p, y):
        dims = p.shape[-2] * p.shape[-1]
        return (torch.linalg.vector_norm((p - y[:, None]).flatten(2), dim=-1).mean(1)
                - .5 * torch.linalg.vector_norm((p - p.roll(1, 1)).flatten(2), dim=-1).mean(1)) / dims ** .5

    path_energy = energy(paths, truth)
    increment_energy = energy(paths.diff(dim=2), truth.diff(dim=1))
    # Reduce the gradient leverage of very large traces while keeping scores in ms.
    weight = (1 + anchor[:, ::2].mean(dim=1) / 80).rsqrt()
    return ((crps + .33 * path_energy + .17 * increment_energy) * weight).mean()


class PathBaselines:
    """Persistence, unconditional increments, linear AR, and conditional analogues."""

    def __init__(self, train, seed=308, analog_limit=350_000):
        rng = np.random.default_rng(seed)
        residual = train["y"] - train["anchor"][:, None]
        self.n_targets = residual.shape[-1]
        self.residual = residual[rng.choice(len(residual), min(150_000, len(residual)), replace=False)]
        x = train["x"].astype(np.float64)
        self.center = x.mean(axis=0)
        x -= self.center
        self.scale = np.maximum(x.std(axis=0), .04)
        x /= self.scale
        # Ridge regression in a symmetric heavy-tail transform; calibrate its
        # residuals as joint paths in the same transformed space.
        target = np.arcsinh(residual.reshape(len(x), -1) / 8)
        self.intercept = target.mean(axis=0)
        self.coefficient = np.linalg.solve(x.T @ x + 100 * np.eye(x.shape[1]), x.T @ (target - self.intercept))
        keep = rng.choice(len(x), min(150_000, len(x)), replace=False)
        self.linear_residual = (target[keep] - self.intercept - x[keep] @ self.coefficient).reshape(-1, HORIZON, self.n_targets)
        keep = rng.choice(len(x), min(analog_limit, len(x)), replace=False)
        self.analogs = cKDTree(train["analog"][keep])
        self.analog_residual = residual[keep]

    def neighbors(self, query, count):
        return self.analogs.query(query, k=min(count, self.analogs.n), eps=.15, workers=6)[1]

    def predict(self, method, data, size, rng, neighbors=None):
        anchor = data["anchor"][:, None, None]
        shape = (len(anchor), size)
        if method == "persistence":
            offset = np.zeros((1, 1, HORIZON, self.n_targets), np.float32)
        elif method == "historical_bootstrap":
            offset = self.residual[rng.integers(len(self.residual), size=shape)]
        elif method == "linear_bootstrap":
            x = (data["x"] - self.center) / self.scale
            center = (self.intercept + x @ self.coefficient).reshape(-1, 1, HORIZON, self.n_targets)
            noise = self.linear_residual[rng.integers(len(self.linear_residual), size=shape)]
            offset = (8 * np.sinh(center + noise)).astype(np.float32)
        else:
            if neighbors is None or method != "analog_bootstrap":
                raise ValueError(f"Unknown method or missing neighbors: {method}")
            selected = np.take_along_axis(neighbors, rng.integers(neighbors.shape[1], size=shape), axis=1)
            offset = self.analog_residual[selected]
        paths = np.broadcast_to(anchor + offset, (*shape, HORIZON, self.n_targets)).copy()
        paths[..., ::2] = np.maximum(paths[..., ::2], 0)
        return paths
