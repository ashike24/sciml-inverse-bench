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


def _inverse_softplus(y):
    return torch.log(torch.expm1(torch.as_tensor(y)))


def _solve_heat(obs, iterations, device):
    net = JetMLP(2).to(device)
    # log-parametrised so kappa stays positive; starts at the middle of the prior range
    log_kappa = nn.Parameter(torch.tensor(sum(KAPPA_RANGE) / 2, device=device).log())
    opt = torch.optim.Adam([*net.parameters(), log_kappa], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations, eta_min=LR / 50)

    sensors = torch.tensor(np.stack([obs.x, obs.t], 1), dtype=torch.float32, device=device)
    readings = torch.tensor(obs.u, dtype=torch.float32, device=device)
    xb = torch.linspace(0, 1, N_BOUNDARY, device=device)
    zero, one = torch.zeros_like(xb), torch.ones_like(xb)
    edge = torch.cat([
        torch.stack([xb, zero], 1), torch.stack([zero, xb], 1), torch.stack([one, xb], 1)
    ])
    initial = torch.tensor(heat_initial(xb.cpu().numpy()), dtype=torch.float32, device=device)
    edge_values = torch.cat([initial, zero, zero])
    fixed = torch.cat([sensors, edge])
    n = len(sensors)

    for _ in range(iterations):
        z = torch.rand(N_COLLOCATION["heat"], 2, device=device)
        _, (_, u_t), u_xx = net.jet(z)
        pred = net(fixed)
        loss = (
            ((u_t - log_kappa.exp() * u_xx) ** 2).mean()
            + DATA_WEIGHT * ((pred[:n] - readings) ** 2).mean()
            + BOUNDARY_WEIGHT * ((pred[n:] - edge_values) ** 2).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return log_kappa.exp().item()


def _solve_diffusion(obs, iterations, device):
    u_net, k_net = JetMLP(1).to(device), JetMLP(1).to(device)
    with torch.no_grad():  # start from k = 1, the median of the training prior
        k_net.layers[-1].weight.mul_(0.1)
        k_net.layers[-1].bias.fill_(_inverse_softplus(1.0).item())
    opt = torch.optim.Adam([*u_net.parameters(), *k_net.parameters()], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations, eta_min=LR / 50)

    x_fixed = torch.tensor([*obs.x, 0.0, 1.0], dtype=torch.float32, device=device)[:, None]
    readings = torch.tensor(obs.u, dtype=torch.float32, device=device)

    for _ in range(iterations):
        x = torch.rand(N_COLLOCATION["diffusion"], 1, device=device)
        _, (u_x,), u_xx = u_net.jet(x)
        raw, (raw_x,), _ = k_net.jet(x)
        k, k_x = nn.functional.softplus(raw), torch.sigmoid(raw) * raw_x
        residual = (k_x * u_x + k * u_xx) / SOURCE + 1  # divided by f to be O(1)
        pred = u_net(x_fixed)
        loss = (
            (residual**2).mean()
            + DATA_WEIGHT * ((pred[:-2] - readings) ** 2).mean()
            + BOUNDARY_WEIGHT * (pred[-2:] ** 2).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    grid = torch.tensor(X, dtype=torch.float32, device=device)[:, None]
    with torch.no_grad():
        return nn.functional.softplus(k_net(grid)).cpu().numpy()


def solve(problem, obs, device="cpu", iterations=ITERATIONS):
    """Fit one instance. Returns (estimate, wall seconds)."""
    torch.manual_seed(SEED)
    start = time.perf_counter()
    run = _solve_heat if problem == "heat" else _solve_diffusion
    estimate = run(obs, iterations, device)
    return estimate, time.perf_counter() - start
