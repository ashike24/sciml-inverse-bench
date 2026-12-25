"""Finite-difference forward solvers (numpy only), batched over instances.

Every solver returns the solution on the shared 128-point output grid, but works
on a finer grid internally so discretisation error stays well below 1% noise.
"""

import numpy as np

NX = 128  # output grid, also the FNO grid
NT = 101  # stored time levels for the heat equation
X = np.linspace(0.0, 1.0, NX)
T = np.linspace(0.0, 1.0, NT)
SOURCE = 10.0  # constant f in the diffusion problem


def heat_initial(x):
    """Fixed initial condition; it vanishes at both ends like the boundary data."""
    return np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)


def thomas(lower, diag, upper, rhs):
    """Solve batched tridiagonal systems. All arrays have shape (batch, n).

    lower[:, 0] and upper[:, -1] are ignored.
    """
    n = diag.shape[1]
    c = np.empty_like(rhs)
    d = np.empty_like(rhs)
    c[:, 0] = upper[:, 0] / diag[:, 0]
    d[:, 0] = rhs[:, 0] / diag[:, 0]
    for i in range(1, n):
        m = diag[:, i] - lower[:, i] * c[:, i - 1]
        c[:, i] = upper[:, i] / m
        d[:, i] = (rhs[:, i] - lower[:, i] * d[:, i - 1]) / m
    out = np.empty_like(rhs)
    out[:, -1] = d[:, -1]
    for i in range(n - 2, -1, -1):
        out[:, i] = d[:, i] - c[:, i] * out[:, i + 1]
    return out


def solve_heat(kappa, substeps=2):
    """Crank-Nicolson for u_t = kappa u_xx, u(0,t)=u(1,t)=0.

    kappa: (batch,). Returns u with shape (batch, NT, NX).
    """
    kappa = np.atleast_1d(np.asarray(kappa, dtype=float))
    b = len(kappa)
    dx = X[1] - X[0]
    dt = (T[1] - T[0]) / substeps
    r = (kappa * dt / (2 * dx**2))[:, None]
    n = NX - 2
    off = np.broadcast_to(-r, (b, n))
    diag = np.broadcast_to(1 + 2 * r, (b, n))

    u = np.zeros((b, NT, NX))
    u[:, 0] = heat_initial(X)
    u[:, 0, [0, -1]] = 0.0
    cur = u[:, 0].copy()
    for step in range(1, NT):
        for _ in range(substeps):
            rhs = cur[:, 1:-1] + r * (cur[:, 2:] - 2 * cur[:, 1:-1] + cur[:, :-2])
            cur[:, 1:-1] = thomas(off, diag, off, rhs)
        u[:, step] = cur
    return u


def solve_diffusion(k_fine, refine):
    """Conservative finite differences for -(k u')' = SOURCE, u(0)=u(1)=0.

    k_fine: (batch, (NX-1)*refine), the coefficient at the midpoints of the fine
    cells. Midpoint values keep the flux continuous across jumps in k.
    Returns u on the output grid, shape (batch, NX).
    """
    k = np.atleast_2d(k_fine)
    b, cells = k.shape
    h = 1.0 / cells
    u = np.zeros((b, cells + 1))
    left, right = k[:, :-1], k[:, 1:]
    rhs = np.full((b, cells - 1), SOURCE * h**2)
    u[:, 1:-1] = thomas(-left, left + right, -right, rhs)
    return u[:, ::refine]
