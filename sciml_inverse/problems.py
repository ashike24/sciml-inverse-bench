"""Problem instances: random parameters, simulated solutions, sparse noisy sensors.

Problem "heat":      recover the scalar kappa from readings u(x_i, t_i).
Problem "diffusion": recover the field k(x) from readings u(x_i).
Problem "diffusion_step" is "diffusion" with piecewise-constant k (test only).
"""

from dataclasses import dataclass

import numpy as np

from .solvers import NT, NX, T, X, solve_diffusion, solve_heat

KAPPA_RANGE = (0.01, 0.1)
LOG_K_STD = 0.5  # std of log k(x)
LENGTH_SCALE = 0.2  # correlation length of log k(x)
STEP_LOG_RANGE = (-1.0, 1.0)  # log k of each constant piece
MIN_PIECE = 0.15  # shortest piece of a step field
REFINE = 4  # fine cells per output cell

MAX_SENSORS = 32
_PROBLEM_ID = {"heat": 0, "diffusion": 1, "diffusion_step": 2}
_TEST_SEED = 9000
_X_MID = (np.arange((NX - 1) * REFINE) + 0.5) / ((NX - 1) * REFINE)


def _smooth_basis():
    """Square root of the squared-exponential covariance on output grid + midpoints."""
    pts = np.concatenate([X, _X_MID])
    cov = np.exp(-0.5 * ((pts[:, None] - pts[None]) / LENGTH_SCALE) ** 2)
    val, vec = np.linalg.eigh(cov)
    keep = val > 1e-8 * val[-1]
    return vec[:, keep] * np.sqrt(val[keep])


_BASIS = _smooth_basis()


def sample_kappa(rng, n):
    return rng.uniform(*KAPPA_RANGE, size=n)


def sample_smooth_k(rng, n):
    """Log-normal fields. Returns k on the output grid and on the fine midpoints."""
    k = np.exp(LOG_K_STD * rng.standard_normal((n, _BASIS.shape[1])) @ _BASIS.T)
    return k[:, :NX], k[:, NX:]


def sample_step_k(rng, n):
    """Piecewise-constant fields with 2 to 4 pieces."""
    grid, mid = np.empty((n, NX)), np.empty((n, len(_X_MID)))
    for i in range(n):
        pieces = rng.integers(2, 5)
        slack = np.sort(rng.uniform(0, 1 - pieces * MIN_PIECE, pieces - 1))
        breaks = slack + MIN_PIECE * np.arange(1, pieces)
        values = np.exp(rng.uniform(*STEP_LOG_RANGE, pieces))
        grid[i] = values[np.searchsorted(breaks, X)]
        mid[i] = values[np.searchsorted(breaks, _X_MID)]
    return grid, mid


def simulate(problem, rng, n):
    """Return (target, u). target is (n,) kappa or (n, NX) k; u is the clean solution."""
    if problem == "heat":
        kappa = sample_kappa(rng, n)
        return kappa, solve_heat(kappa)
    sampler = sample_smooth_k if problem == "diffusion" else sample_step_k
    k, k_mid = sampler(rng, n)
    return k, solve_diffusion(k_mid, REFINE)


@dataclass
class Observations:
    """Sensor readings for one instance, sorted by position."""

    ix: np.ndarray  # index of each sensor on the output grid
    x: np.ndarray
    t: np.ndarray  # zeros for the steady problem
    u: np.ndarray  # noisy readings


def observe(u, n_sensors, noise, rng):
    """Read u at random interior grid nodes and add Gaussian noise.

    noise is relative to the standard deviation of the clean solution u.
    Positions, times and noise draws are prefixes of fixed-length sequences, so with
    the same rng seed a noise or sensor sweep changes only the quantity being swept.
    """
    ix = rng.permutation(np.arange(1, NX - 1))[:MAX_SENSORS]
    it = rng.integers(1, NT, MAX_SENSORS)
    eps = rng.standard_normal(MAX_SENSORS)
    ix, it, eps = ix[:n_sensors], it[:n_sensors], eps[:n_sensors]
    if u.ndim == 2:
        clean, t = u[it, ix], T[it]
    else:
        clean, t = u[ix], np.zeros(n_sensors)
    order = np.argsort(ix)
    readings = clean + noise * u.std() * eps
    return Observations(ix[order], X[ix][order], t[order], readings[order])


def test_instance(problem, index, n_sensors, noise):
    """Test instance `index`. The hidden parameter depends only on (problem, index)."""
    key = [_TEST_SEED, _PROBLEM_ID[problem], index]
    target, u = simulate(problem, np.random.default_rng(key + [0]), 1)
    obs = observe(u[0], n_sensors, noise, np.random.default_rng(key + [1]))
    return target[0], obs
