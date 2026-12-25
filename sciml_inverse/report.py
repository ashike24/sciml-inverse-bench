"""Turn data/runs.jsonl into data/results.json, data/results.md, figures and README tables.

Usage: python -m sciml_inverse.report
"""

import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .benchmark import N_OPERATOR, N_PINN, SETTINGS, load_runs
from .pinn import ITERATIONS
from .problems import test_instance
from .solvers import X
from .train import SUMMARY

DATA, FIGURES, README = Path("data"), Path("figures"), Path("README.md")
METHODS = ["pinn", "deeponet", "fno"]
LABEL = {"pinn": "PINN", "deeponet": "DeepONet", "fno": "FNO", "prior": "Prior guess"}
COLOR = {"pinn": "#257de0", "deeponet": "#f47230", "fno": "#00b894"}
MARKER = {"pinn": "o", "deeponet": "s", "fno": "^"}
TITLE = {
    "heat": "Problem A: heat equation, scalar κ",
    "diffusion": "Problem B: steady diffusion, field k(x)",
    "diffusion_step": "Problem B, out of distribution: step k(x)",
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BOOTSTRAP, BOOTSTRAP_SEED = 2000, 0


def bootstrap(values):
    """Mean with a 95% percentile bootstrap interval."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = v[rng.integers(0, len(v), (BOOTSTRAP, len(v)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "low": float(low), "high": float(high), "n": len(v)}


def summarise(runs):
    rows = []
    for problem, sensors, noise in SETTINGS:
        for method in [*METHODS, "prior"]:
            r = [x for x in runs if (x["problem"], x["sensors"], x["noise"], x["method"])
                 == (problem, sensors, noise, method)]
            expected = N_PINN if method == "pinn" else N_OPERATOR
            if len(r) != expected:
                raise SystemExit(f"{problem} {sensors} {noise} {method}: "
                                 f"{len(r)}/{expected} runs; finish the benchmark first")
            row = {"problem": problem, "sensors": sensors, "noise": noise, "method": method,
                   "error": bootstrap([x["error"] for x in r]),
                   "shared_error": bootstrap([x["error"] for x in r if x["instance"] < N_PINN])}
            if method != "prior":
                row["seconds"] = bootstrap([x["seconds"] for x in r])
            rows.append(row)
    return rows


def summarise_time(runs):
    """Time per query pooled over all settings of a problem."""
    out = {}
    for problem in ("heat", "diffusion"):
        for method in METHODS:
            out[f"{problem}/{method}"] = bootstrap(
                [r["seconds"] for r in runs
                 if r["problem"].startswith(problem) and r["method"] == method])
    return out


def pct(s):
    return f"{100 * s['mean']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}]"


def duration(s):
    unit, scale = ("s", 1) if s["mean"] >= 1 else ("ms", 1000)
    return f"{scale * s['mean']:.2f} {unit} [{scale * s['low']:.2f}, {scale * s['high']:.2f}]"


def markdown(rows, times, training, hardware):
    find = {(r["problem"], r["sensors"], r["noise"], r["method"]): r for r in rows}
    lines = [
        f"Errors are relative errors in %, as mean [95% bootstrap CI]. PINN: {N_PINN} instances "
        f"per setting; DeepONet, FNO and the prior guess: {N_OPERATOR}. The *shared {N_PINN}* "
        f"columns use exactly the {N_PINN} instances the PINN solved. *Prior guess* ignores the "
        "sensors and always answers the geometric mean of the training prior; a method that "
        "does not beat it has learned nothing useful from the readings.",
    ]
    for problem in TITLE:
        lines += ["", f"### {TITLE[problem]}", "",
                  "| Sensors | Noise | PINN | DeepONet | FNO | Prior guess "
                  f"| DeepONet, shared {N_PINN} | FNO, shared {N_PINN} |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p, n, s in SETTINGS:
            if p != problem:
                continue
            cells = [pct(find[p, n, s, m]["error"]) for m in [*METHODS, "prior"]]
            cells += [pct(find[p, n, s, m]["shared_error"]) for m in ("deeponet", "fno")]
            lines.append(f"| {n} | {100 * s:.0f}% | " + " | ".join(cells) + " |")
    lines += ["", "### Cost", "",
              "| Problem | Method | Offline training | Time per query | Parameters |",
              "|---|---|---:|---:|---:|"]
    for problem, short in (("heat", "A"), ("diffusion", "B")):
        for m in METHODS:
            t = training.get(f"{problem}/{m}")
            offline = f"{t['train_seconds']:.0f} s" if t else "none"
            size = f"{t['parameters']:,}" if t else "per-instance MLPs"
            lines.append(f"| {short} | {LABEL[m]} | {offline} "
                         f"| {duration(times[f'{problem}/{m}'])} | {size} |")
    simulation = sum(training[f"{p}/fno"]["data_seconds"] for p in ("heat", "diffusion"))
    lines += ["", f"DeepONet and FNO were trained and timed on {hardware['gpu']}, one query at "
              "a time, input encoding included. The PINN ran on the CPU "
              f"({hardware['cpu']}), one thread per instance, {ITERATIONS:,} Adam iterations, "
              "with several instances solved side by side. Simulating both training sets took "
              f"{simulation:.1f} s in total."]
    return "\n".join(lines) + "\n"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_sweep(rows, name, field, values, tick_labels, xlabel, keep):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, problem in zip(axes, ("heat", "diffusion")):
        for j, m in enumerate([*METHODS, "prior"]):
            chosen = {r[field]: r["error"] for r in rows
                      if r["problem"] == problem and r["method"] == m and keep(r)}
            stats = [chosen[v] for v in values]
            mean = 100 * np.array([s["mean"] for s in stats])
            if m == "prior":
                ax.axhline(mean[0], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1,
                           label="Prior guess (ignores sensors)")
                continue
            at = np.arange(len(values)) + 0.07 * (j - 1)  # dodge so intervals stay readable
            low = 100 * np.array([s["low"] for s in stats])
            high = 100 * np.array([s["high"] for s in stats])
            ax.errorbar(at, mean, yerr=[mean - low, high - mean], color=COLOR[m],
                        marker=MARKER[m], ms=7, lw=2, elinewidth=1.4, capsize=3,
                        mec="white", mew=1, label=f"{LABEL[m]} (n={stats[0]['n']})")
        ax.set_xticks(range(len(values)), tick_labels)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylim(bottom=0)
        ax.set_title(TITLE[problem], fontsize=11, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("Relative error (%), mean and 95% CI", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               labelcolor=MUTED, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, name)


def plot_time(times):
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharex=True)
    for ax, problem in zip(axes, ("heat", "diffusion")):
        for i, m in enumerate(METHODS):
            s = times[f"{problem}/{m}"]
            ax.plot(1000 * s["mean"], i, MARKER[m], color=COLOR[m], ms=10)
            ax.annotate(duration(s).split(" [")[0], (1000 * s["mean"], i), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 3e5)
        ax.set_ylim(2.5, -0.7)
        ax.set_yticks(range(len(METHODS)), [LABEL[m] for m in METHODS])
        ax.set_xlabel("Time per query (ms, log scale)", color=MUTED)
        ax.set_title(TITLE[problem], fontsize=11, color=INK, loc="left")
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    save(fig, "time_per_query.png")


def plot_examples(runs):
    """Fixed choice of examples (the first shared instances), not picked by result."""
    panels = [("diffusion", 0), ("diffusion", 1), ("diffusion_step", 0)]
    estimates = {(r["problem"], r["instance"], r["method"]): r["estimate"] for r in runs
                 if r["sensors"] == 16 and r["noise"] == 0.01 and "estimate" in r}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (problem, i) in zip(axes, panels):
        truth, obs = test_instance(problem, i, 16, 0.01)
        ax.plot(X, truth, color=INK, lw=2.4, label="True k(x)")
        for m in METHODS:
            ax.plot(X, estimates[problem, i, m], color=COLOR[m], lw=2, label=LABEL[m])
        ax.plot(obs.x, np.zeros_like(obs.x), "|", color=MUTED, ms=9, label="Sensor positions")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("x", color=MUTED)
        kind = "Step field (never seen in training)" if problem == "diffusion_step" \
            else "Smooth field"
        ax.set_title(f"{kind}, instance {i}", fontsize=11, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("k(x)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               labelcolor=MUTED, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "recovered_fields.png")


def update_readme(table):
    """Copy the tables between the markers in README.md, if it has them."""
    begin, end = "<!-- results:begin -->", "<!-- results:end -->"
    text = README.read_text(encoding="utf-8")
    if begin in text:
        head, tail = text.split(begin)[0], text.split(end)[1]
        README.write_text(f"{head}{begin}\n{table}{end}{tail}", encoding="utf-8")


def main():
    runs = load_runs()
    training = json.loads(SUMMARY.read_text())
    rows, times = summarise(runs), summarise_time(runs)
    hardware = {"gpu": training["heat/fno"]["device"], "cpu": platform.processor(),
                "torch": torch.__version__}
    results = {"hardware": hardware, "training": training, "time_per_query": times,
               "settings": rows}
    (DATA / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    table = markdown(rows, times, training, hardware)
    (DATA / "results.md").write_text("# Results\n\n" + table, encoding="utf-8")
    update_readme(table)

    noises = [0.0, 0.01, 0.05, 0.10]
    plot_sweep(rows, "error_vs_noise.png", "noise", noises, ["0%", "1%", "5%", "10%"],
               "Sensor noise (16 sensors)", lambda r: r["sensors"] == 16)
    plot_sweep(rows, "error_vs_sensors.png", "sensors", [8, 16, 32], ["8", "16", "32"],
               "Number of sensors (1% noise)", lambda r: r["noise"] == 0.01)
    plot_time(times)
    plot_examples(runs)
    print("wrote data/results.json, data/results.md and figures/")


if __name__ == "__main__":
    main()
