# sciml-inverse-bench

A small, honest benchmark of three scientific-ML methods on inverse problems: recovering
hidden physical parameters from sparse, noisy sensor data.

- **PINN**: optimised separately for each instance, no training data
- **DeepONet** and **FNO**: trained once offline on simulated data, then instant inference

![Recovered k(x) curves](figures/recovered_fields.png)

## Problems

| | Equation | Hidden parameter | Sensors read |
|---|---|---|---|
| **A** | u_t = κ u_xx on [0,1] × [0,1], u = 0 at both ends, fixed initial condition | scalar κ, uniform in [0.01, 0.1] | u at random (x, t) |
| **B** | -(k(x) u')' = 10 on [0,1], u(0) = u(1) = 0 | field k(x), like a stiffness field | u at random x |

In Problem B, k(x) is a smooth log-normal random field (correlation length 0.2). The
**out-of-distribution test** replaces it with step fields of 2 to 4 constant pieces, which
no model saw in training.

Data comes from finite-difference solvers in numpy. Sensors sit at random nodes of a
128-point grid, and Gaussian noise is scaled to the standard deviation of the clean
solution. Test instances keep the same hidden parameter and sensor draw across a sweep, so
only the noise level or sensor count changes.

## Methods

| Method | Setup |
|---|---|
| PINN | Small tanh MLP (3 × 32) for u, plus a learnable κ (A) or a second MLP with softplus output for k(x) (B). Loss = data misfit + PDE residual + boundary terms. 5,000 Adam iterations, fixed seed. |
| DeepONet | Branch takes up to 32 zero-padded readings (x, t, u, mask); trunk takes x. |
| FNO | Readings placed on the 128-point grid with time, mask and position channels; 4 Fourier layers, 16 modes, width 32. |

DeepONet and FNO are trained once per problem on 2,000 simulated instances with random noise
(0-10%) and 8-32 random sensors, so one model covers every test setting. For Problem A they
predict a constant field whose average is the κ estimate.

## Results

<!-- results:begin -->
Errors are relative errors in %, as mean [95% bootstrap CI]. PINN: 5 instances per setting; DeepONet, FNO and the prior guess: 50. The *shared 5* columns use exactly the 5 instances the PINN solved. *Prior guess* ignores the sensors and always answers the geometric mean of the training prior; a method that does not beat it has learned nothing useful from the readings.

### Problem A: heat equation, scalar κ

| Sensors | Noise | PINN | DeepONet | FNO | Prior guess | DeepONet, shared 5 | FNO, shared 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0% | 2.3 [1.5, 3.0] | 8.7 [6.7, 11.1] | 1.3 [1.0, 1.7] | 46.5 [35.2, 60.0] | 12.8 [6.6, 20.6] | 2.8 [1.5, 3.7] |
| 16 | 1% | 1.9 [1.3, 2.5] | 8.8 [6.9, 11.1] | 1.3 [1.0, 1.7] | 46.5 [35.2, 60.0] | 13.0 [6.7, 21.2] | 2.4 [1.3, 3.3] |
| 16 | 5% | 0.9 [0.2, 2.1] | 9.3 [7.4, 11.5] | 1.9 [1.5, 2.4] | 46.5 [35.2, 60.0] | 13.6 [7.1, 23.4] | 2.1 [1.0, 3.3] |
| 16 | 10% | 2.1 [1.1, 3.2] | 10.1 [8.1, 12.4] | 3.2 [2.5, 3.9] | 46.5 [35.2, 60.0] | 14.5 [6.8, 26.7] | 4.3 [2.1, 6.3] |
| 8 | 1% | 4.2 [2.1, 6.1] | 11.1 [8.7, 13.8] | 2.8 [2.1, 3.8] | 46.5 [35.2, 60.0] | 21.8 [12.7, 30.9] | 7.6 [2.8, 13.5] |
| 32 | 1% | 1.9 [1.5, 2.3] | 6.2 [4.6, 8.0] | 1.2 [1.0, 1.5] | 46.5 [35.2, 60.0] | 6.7 [3.2, 9.4] | 0.9 [0.4, 1.4] |

### Problem B: steady diffusion, field k(x)

| Sensors | Noise | PINN | DeepONet | FNO | Prior guess | DeepONet, shared 5 | FNO, shared 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0% | 6.2 [3.9, 8.6] | 19.2 [17.2, 21.5] | 9.5 [8.1, 11.1] | 44.0 [39.7, 48.4] | 19.8 [14.4, 24.7] | 9.9 [7.8, 11.6] |
| 16 | 1% | 6.2 [4.2, 8.3] | 19.3 [17.2, 21.5] | 9.8 [8.3, 11.4] | 44.0 [39.7, 48.4] | 19.8 [14.6, 24.9] | 10.5 [8.8, 12.1] |
| 16 | 5% | 10.9 [8.3, 13.1] | 19.6 [17.5, 21.9] | 11.8 [10.4, 13.4] | 44.0 [39.7, 48.4] | 19.8 [14.3, 25.3] | 13.8 [12.6, 15.0] |
| 16 | 10% | 26.6 [15.5, 37.6] | 20.4 [18.1, 22.8] | 15.6 [13.9, 17.7] | 44.0 [39.7, 48.4] | 20.6 [15.1, 26.6] | 19.3 [16.1, 22.4] |
| 8 | 1% | 13.7 [8.1, 19.9] | 26.6 [23.5, 29.8] | 16.7 [14.3, 19.3] | 44.0 [39.7, 48.4] | 30.7 [24.8, 37.7] | 20.7 [15.5, 26.5] |
| 32 | 1% | 6.2 [3.6, 8.9] | 15.3 [13.6, 17.2] | 8.7 [7.6, 10.0] | 44.0 [39.7, 48.4] | 22.3 [17.7, 26.3] | 8.2 [6.2, 10.2] |

### Problem B, out of distribution: step k(x)

| Sensors | Noise | PINN | DeepONet | FNO | Prior guess | DeepONet, shared 5 | FNO, shared 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1% | 15.2 [10.4, 22.2] | 24.6 [21.5, 27.8] | 18.7 [16.4, 21.2] | 47.6 [43.3, 52.4] | 21.9 [14.7, 29.9] | 17.2 [13.5, 21.9] |

### Cost

| Problem | Method | Offline training | Time per query | Parameters |
|---|---|---:|---:|---:|
| A | PINN | none | 16.04 s [15.79, 16.28] | per-instance MLPs |
| A | DeepONet | 29 s | 0.62 ms [0.60, 0.65] | 82,817 |
| A | FNO | 75 s | 1.65 ms [1.60, 1.71] | 137,633 |
| B | PINN | none | 15.35 s [15.02, 15.66] | per-instance MLPs |
| B | DeepONet | 29 s | 0.63 ms [0.61, 0.65] | 82,817 |
| B | FNO | 75 s | 1.77 ms [1.72, 1.82] | 137,633 |

DeepONet and FNO were trained and timed on NVIDIA GeForce RTX 2050, one query at a time, input encoding included. The PINN ran on the CPU (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel), one thread per instance, 5,000 Adam iterations, with several instances solved side by side. Simulating both training sets took 4.2 s in total.
<!-- results:end -->

![Error vs noise](figures/error_vs_noise.png)

![Error vs number of sensors](figures/error_vs_sensors.png)

![Time per query](figures/time_per_query.png)

## Findings

1. **No method wins on both accuracy and speed.** With 16 sensors
   and 1% noise, the PINN recovers k(x) with 6.2% error against 10.5% for FNO on the same 5
   instances. For the scalar κ the two are close (1.9% and 2.4%). A PINN answer takes about
   15 s, an FNO answer under 2 ms. FNO's offline training for one problem took 75 s, about the
   time of five PINN solves, so it pays off quickly if many queries share one problem setup.
2. **The PINN is the most fragile to noise on the field problem.** Its k(x) error goes from
   6.2% without noise to 26.6% at 10% noise, while FNO goes from 9.9% to 19.3% on the same
   instances. The likely reason is that the PINN has no regularisation on k(x) and fits the
   noise, whereas the operators learned from noisy data what plausible fields look like. The
   intervals at 10% noise overlap, so the ranking there is not settled.
3. **Noise barely moves the PINN's κ error.** It stays between 0.9% and 2.3% from 0% to 10%
   noise and is not lowest at zero noise. That suggests the fixed iteration budget, not the
   data, limits accuracy there.
4. **Fewer sensors hurt every method.** From 16 to 8 sensors at 1% noise, the k(x) error rises
   from 6.2% to 13.7% (PINN), 9.8% to 16.7% (FNO) and 19.3% to 26.6% (DeepONet). Going from 16
   to 32 sensors helps much less for the PINN and FNO.
5. **Step fields are harder for all three.** At 16 sensors and 1% noise, error rises from 6.2%
   to 15.2% (PINN), 9.8% to 18.7% (FNO) and 19.3% to 24.6% (DeepONet). Never having trained on
   smooth fields does not spare the PINN: its smooth network also rounds off the jumps, as the
   example above shows. All three still clearly beat the sensor-free prior guess (47.6%).

DeepONet was the least accurate operator in every setting here. That is a statement about
this small configuration and budget, not about DeepONet in general.

## Limitations

- 1D problems only, with small networks.
- 5 PINN instances per setting, so its confidence intervals are wide. The figures compare 5
  PINN instances with 50 operator instances; use the *shared 5* columns for a like-for-like
  comparison.
- One training budget, one seed and one set of loss weights per method, with no tuning.
  Different settings could change the ranking.
- Times mix hardware: the PINN ran on CPU threads (faster than the GPU for networks this
  small), the operators on the GPU. Read the gap as orders of magnitude.
- Test data comes from the same solver as the training data, and the noise is Gaussian. Real
  sensors would add model error that is not measured here.
- No classical baseline such as regularised least squares, which could be strong on
  problems this small.

## Next steps

- 2D plate problems with a stiffness field
- More PINN instances and several seeds
- Hyperparameter sweeps, including loss weights and regularisation of k(x)
- A classical regularised inversion baseline

## How to run

Windows, Python 3.12 and an NVIDIA GPU:

```powershell
git clone https://github.com/ashike24/sciml-inverse-bench
cd sciml-inverse-bench
.\run.ps1
```

The script creates the virtual environment, trains the operators, runs the benchmark and
writes the tables and figures. Results already in `data/runs.jsonl` are skipped; delete that
file and `data/training.json` to redo everything from scratch. The steps can also be run
one at a time:

```powershell
.\.venv\Scripts\python.exe -m sciml_inverse.train
.\.venv\Scripts\python.exe -m sciml_inverse.benchmark --workers 4
.\.venv\Scripts\python.exe -m sciml_inverse.report
```

| File | Content |
|---|---|
| `sciml_inverse/solvers.py`, `problems.py` | finite-difference solvers, random fields, sensors |
| `sciml_inverse/pinn.py` | per-instance PINN |
| `sciml_inverse/operators.py`, `train.py` | DeepONet, FNO and offline training |
| `sciml_inverse/benchmark.py`, `report.py` | benchmark runs, tables and figures |
| `data/results.md`, `data/results.json` | summarised results |
| `data/runs.jsonl` | every single run |

## License

MIT
