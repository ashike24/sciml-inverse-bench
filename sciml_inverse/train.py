"""Offline training: one DeepONet and one FNO per problem.

Usage: python -m sciml_inverse.train   (finished checkpoints are skipped)
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from .operators import MODELS, encode
from .problems import MAX_SENSORS, observe, simulate

N_TRAIN = 2000
EPOCHS = 300
BATCH = 50
LR = 1e-3
VIEWS = 20  # pre-generated sensor/noise draws per training instance
MIN_SENSORS = 8
MAX_NOISE = 0.10
SEED = 1234

CHECKPOINTS = Path("checkpoints")
SUMMARY = Path("data/training.json")


def make_dataset(problem):
    """Simulate N_TRAIN instances, each observed through VIEWS random sensor layouts."""
    rng = np.random.default_rng([SEED, 0 if problem == "heat" else 1])
    target, u = simulate(problem, rng, N_TRAIN)
    observations = [
        observe(u[i], int(rng.integers(MIN_SENSORS, MAX_SENSORS + 1)),
                rng.uniform(0, MAX_NOISE), rng)
        for _ in range(VIEWS) for i in range(N_TRAIN)
    ]
    return target, observations


def train(problem, name, target, observations, device):
    torch.manual_seed(SEED)
    log_target = np.log(target)
    mean, std = float(log_target.mean()), float(log_target.std())
    y = torch.tensor((log_target - mean) / std, dtype=torch.float32, device=device)
    y = y.reshape(N_TRAIN, -1)  # (N, 1) broadcasts over the grid for scalar kappa
    inputs = torch.tensor(encode(name, observations), device=device)
    inputs = inputs.reshape(VIEWS, N_TRAIN, *inputs.shape[1:])

    model = MODELS[name]().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (N_TRAIN // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(N_TRAIN, device=device).split(BATCH):
            view = torch.randint(VIEWS, (len(idx),), device=device)
            loss = ((model(inputs[view, idx]) - y[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach() * len(idx)
        if (epoch + 1) % 50 == 0:
            print(f"{problem}/{name} epoch {epoch + 1}: train mse {total.item() / N_TRAIN:.4f}",
                  flush=True)
    seconds = time.perf_counter() - start
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std},
               CHECKPOINTS / f"{problem}_{name}.pt")
    return {
        "train_seconds": seconds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "final_train_mse": total.item() / N_TRAIN,
        "steps": steps,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    for problem in ("heat", "diffusion"):
        todo = [m for m in MODELS
                if f"{problem}/{m}" not in summary
                or not (CHECKPOINTS / f"{problem}_{m}.pt").exists()]
        if not todo:
            continue
        start = time.perf_counter()
        target, observations = make_dataset(problem)
        data_seconds = time.perf_counter() - start
        print(f"{problem}: simulated {N_TRAIN} instances in {data_seconds:.1f}s", flush=True)
        for name in todo:
            result = train(problem, name, target, observations, device)
            summary[f"{problem}/{name}"] = result | {"data_seconds": data_seconds}
            SUMMARY.parent.mkdir(exist_ok=True)
            SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"{problem}/{name}: trained in {result['train_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
