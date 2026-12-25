"""Operator-learning models: sensor readings in, hidden parameter out.

Both models predict a normalised log-parameter field on the 128-point grid. For the
heat problem the target field is constant, and its grid average is the kappa estimate,
so the same two architectures serve both problems.
"""

import numpy as np
import torch
from torch import nn

from .problems import MAX_SENSORS
from .solvers import NX, X


class DeepONet(nn.Module):
    """Branch: up to 32 padded readings (x, t, u, mask). Trunk: query position x."""

    def __init__(self, width=128, basis=64):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(4 * MAX_SENSORS, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, basis),
        )
        self.trunk = nn.Sequential(
            nn.Linear(1, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, basis),
        )
        self.bias = nn.Parameter(torch.zeros(1))
        self.scale = basis**-0.5
        self.register_buffer("grid", torch.tensor(X, dtype=torch.float32)[:, None])

    def forward(self, readings):
        b = self.branch(readings.flatten(1))
        return self.scale * b @ self.trunk(2 * self.grid - 1).T + self.bias


class SpectralConv(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, 2) / width)

    def forward(self, v):
        coeff = torch.fft.rfft(v)
        out = torch.zeros_like(coeff)
        out[..., : self.modes] = torch.einsum(
            "bim,iom->bom", coeff[..., : self.modes], torch.view_as_complex(self.weight)
        )
        return torch.fft.irfft(out, n=v.shape[-1])


class FNO(nn.Module):
    """Input channels on the grid: u, t and mask at sensor nodes (zero elsewhere), and x."""

    def __init__(self, width=32, modes=16, layers=4):
        super().__init__()
        self.lift = nn.Conv1d(4, width, 1)
        self.spectral = nn.ModuleList(SpectralConv(width, modes) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(layers))
        self.project = nn.Sequential(nn.Conv1d(width, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        self.register_buffer("grid", torch.tensor(X, dtype=torch.float32)[None, None])

    def forward(self, channels):
        v = self.lift(torch.cat([channels, self.grid.expand(len(channels), 1, NX)], 1))
        for spectral, local in zip(self.spectral, self.local):
            v = v + nn.functional.gelu(spectral(v) + local(v))
        return self.project(v)[:, 0]


MODELS = {"deeponet": DeepONet, "fno": FNO}


def encode(model_name, observations):
    """Turn a list of Observations into the input array of the given model."""
    if model_name == "deeponet":
        out = np.zeros((len(observations), MAX_SENSORS, 4), dtype=np.float32)
        for row, o in zip(out, observations):
            row[: len(o.x)] = np.stack([o.x, o.t, o.u, np.ones_like(o.x)], 1)
    else:
        out = np.zeros((len(observations), 3, NX), dtype=np.float32)
        for row, o in zip(out, observations):
            row[:, o.ix] = np.stack([o.u, o.t, np.ones_like(o.x)])
    return out
