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
<!-- results:end -->

![Error vs noise](figures/error_vs_noise.png)

![Error vs number of sensors](figures/error_vs_sensors.png)

![Time per query](figures/time_per_query.png)

## Findings

1. **The accuracy winner depends on the problem; the speed winner does not.** With 16 sensors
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
5. **Step fields degrade the PINN and FNO, and nobody recovers the jumps.** PINN error rises
   from 6.2% to 15.2% and FNO from 9.8% to 18.7%. The PINN needs no training data, but its
   smooth network still rounds off the steps. FNO's advantage over guessing survives: the
   sensor-free prior guess scores 47.6%.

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
