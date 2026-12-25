# Results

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
