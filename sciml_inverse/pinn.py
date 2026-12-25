"""PINN inverse solver: one optimisation per instance, no training data.

A small MLP represents u; the unknown is a learnable scalar (heat) or a second MLP
with softplus output (diffusion). Input derivatives are propagated forward through
the network alongside the values, which is exact and much cheaper than nested autograd.
"""

import time

import numpy as np
import torch
from torch import nn

from .problems import KAPPA_RANGE
from .solvers import SOURCE, X, heat_initial

ITERATIONS = 5000
LR = 2e-3
WIDTH = 32
N_COLLOCATION = {"heat": 512, "diffusion": 128}
N_BOUNDARY = 64
DATA_WEIGHT = 100.0
BOUNDARY_WEIGHT = 100.0
SEED = 0


class JetMLP(nn.Module):
    """Tanh MLP that can also return derivatives with respect to its inputs."""

    def __init__(self, dim_in, width=WIDTH, hidden=3):
        super().__init__()
        sizes = [dim_in] + [width] * hidden + [1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, z):
        h = 2 * z - 1
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        return self.layers[-1](h)[:, 0]

    def jet(self, z):
        """Return u, du/dz_j for every input j (list), and d2u/dz_0^2."""
        h = 2 * z - 1
        first = [torch.zeros_like(z) for _ in range(z.shape[1])]
        for j, d in enumerate(first):
            d[:, j] = 2.0
        second = torch.zeros_like(z)
        for layer in self.layers[:-1]:
            w = layer.weight.T
            a = torch.tanh(layer(h))
            s = 1 - a * a
            first = [d @ w for d in first]
            second = s * (second @ w) - 2 * a * s * first[0] ** 2
            first = [s * d for d in first]
            h = a
        w = self.layers[-1].weight.T
        return self.layers[-1](h)[:, 0], [(d @ w)[:, 0] for d in first], (second @ w)[:, 0]
