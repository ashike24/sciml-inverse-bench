"""Run every method on every test setting, appending each result as it finishes.

Usage: python -m sciml_inverse.benchmark [--workers N]
Results already present in data/runs.jsonl are skipped, so a stopped run resumes.
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from . import pinn
from .operators import MODELS, encode
from .problems import test_instance
from .train import CHECKPOINTS

RUNS = Path("data/runs.jsonl")
N_PINN = 5  # instances per setting; these are also the shared, paired instances
N_OPERATOR = 50
TIMING_REPEATS = 5

SWEEP = [(16, 0.0), (16, 0.01), (16, 0.05), (16, 0.10), (8, 0.01), (32, 0.01)]
SETTINGS = (
    [("heat", n, s) for n, s in SWEEP]
    + [("diffusion", n, s) for n, s in SWEEP]
    + [("diffusion_step", 16, 0.01)]
)


def relative_error(estimate, truth):
    """|error| / |truth| for a scalar, relative L2 norm for a field."""
    difference = np.atleast_1d(estimate) - np.atleast_1d(truth)
    return float(np.linalg.norm(difference) / np.linalg.norm(np.atleast_1d(truth)))


def key(r):
    return r["problem"], r["sensors"], r["noise"], r["method"], r["instance"]


def load_runs():
    if not RUNS.exists():
        return []
    return [json.loads(line) for line in RUNS.read_text().splitlines() if line]


def record(problem, sensors, noise, method, instance, estimate, truth, seconds):
    result = {
        "problem": problem, "sensors": sensors, "noise": noise, "method": method,
        "instance": instance, "error": relative_error(estimate, truth), "seconds": seconds,
    }
    if instance < N_PINN:  # keep the estimates of the shared instances for plotting
        result["estimate"] = np.round(np.atleast_1d(estimate).astype(float), 5).tolist()
    return result


def append(result):
    RUNS.parent.mkdir(exist_ok=True)
    with RUNS.open("a") as f:
        f.write(json.dumps(result) + "\n")


def start_worker():
    """One thread per worker, and a throwaway solve so start-up cost is not timed."""
    torch.set_num_threads(1)
    pinn.solve("heat", test_instance("heat", 0, 16, 0.0)[1], iterations=5)


def run_pinn(problem, sensors, noise, instance):
    truth, obs = test_instance(problem, instance, sensors, noise)
    estimate, seconds = pinn.solve(problem, obs)
    return record(problem, sensors, noise, "pinn", instance, estimate, truth, seconds)


class Operator:
    """A trained model that maps one Observations object to a parameter estimate."""

    def __init__(self, problem, name, device):
        # the step fields are the out-of-distribution test of the smooth-field model
        self.scalar = problem == "heat"
        trained_on = "heat" if self.scalar else "diffusion"
        saved = torch.load(CHECKPOINTS / f"{trained_on}_{name}.pt", map_location=device)
        self.name, self.device = name, device
        self.mean, self.std = saved["mean"], saved["std"]
        self.model = MODELS[name]().to(device).eval()
        self.model.load_state_dict(saved["state"])

    @torch.no_grad()
    def __call__(self, obs):
        inputs = torch.from_numpy(encode(self.name, [obs])).to(self.device)
        log_field = self.model(inputs)[0] * self.std + self.mean
        if self.scalar:
            return log_field.mean().exp().item()
        return log_field.exp().cpu().numpy()

    def timed(self, obs):
        """Estimate and median wall time of a single query, encoding included.

        Copying the answer back to the CPU waits for the GPU, so no extra sync is needed.
        """
        times = []
        for _ in range(TIMING_REPEATS):
            start = time.perf_counter()
            estimate = self(obs)
            times.append(time.perf_counter() - start)
        return estimate, statistics.median(times)


def run_operators(done):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for problem in dict.fromkeys(s[0] for s in SETTINGS):
        for name in MODELS:
            operator = Operator(problem, name, device)
            warm_up = test_instance(problem, 0, 16, 0.0)[1]
            for _ in range(20):
                operator(warm_up)
            for p, sensors, noise in SETTINGS:
                if p != problem:
                    continue
                for i in range(N_OPERATOR):
                    if (p, sensors, noise, name, i) in done:
                        continue
                    truth, obs = test_instance(p, i, sensors, noise)
                    estimate, seconds = operator.timed(obs)
                    append(record(p, sensors, noise, name, i, estimate, truth, seconds))
            # Reference that ignores the sensors: the training prior's geometric mean.
            if name == "fno":
                guess = np.exp(operator.mean)
                for p, sensors, noise in SETTINGS:
                    if p != problem:
                        continue
                    for i in range(N_OPERATOR):
                        if (p, sensors, noise, "prior", i) not in done:
                            truth, _ = test_instance(p, i, sensors, noise)
                            estimate = guess * np.ones_like(truth)
                            append(record(p, sensors, noise, "prior", i, estimate, truth, None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4,
                        help="PINN instances solved at once, one CPU thread each")
    args = parser.parse_args()

    done = {key(r) for r in load_runs()}
    run_operators(done)
    print("operators done", flush=True)
    jobs = [(p, n, s, i) for i in range(N_PINN) for p, n, s in SETTINGS
            if (p, n, s, "pinn", i) not in done]
    with ProcessPoolExecutor(args.workers, initializer=start_worker) as pool:
        futures = [pool.submit(run_pinn, *job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            r = future.result()
            append(r)
            print(f"pinn {count}/{len(jobs)} {key(r)[:3]} #{r['instance']} "
                  f"error {r['error']:.3f} in {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
