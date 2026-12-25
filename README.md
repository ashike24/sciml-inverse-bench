# sciml-inverse-bench

A small, honest benchmark of three scientific-ML methods on inverse problems: recovering
hidden physical parameters from sparse, noisy sensor data.

- **PINN**: optimised separately for each instance, no training data
- **DeepONet** and **FNO**: trained once offline on simulated data, then instant inference

## Results

Work in progress.

## How to run

Windows, Python 3.12, NVIDIA GPU:

```powershell
.\run.ps1
```

## License

MIT
