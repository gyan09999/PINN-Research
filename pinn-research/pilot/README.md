# Shared error and interval coverage in entropy-penalised PINNs
## Exploratory study 01  |  Four one-dimensional conservation laws

**Question.** When the same architecture is trained from different starting weights, does adding an entropy penalty reduce the part of its error that persists after averaging?

**Finding.** At t = 0.20, the penalty reduced the ensemble mean's shock-window RMSE for the three Euler fields and Buckley–Leverett saturation. RMSE increased for Burgers and both shallow-water fields. The seven fields share four physical cases. They are dependent outcomes.

### Shock window at t = 0.20

Each arrow compares no penalty with a unit penalty. Columns on the right are empirical coverage of nominal 95% intervals for penalised models only.

| Field | Mean prediction RMSE | RMS spread | Whole domain | Shock |
|---|---:|---:|---:|---:|
| Euler density | .0581 → .0537 | .0092 → .0249 | 96.75% | 62.50% |
| Euler velocity | .5016 → .4642 | .1093 → .1893 | 94.63% | 87.50% |
| Euler pressure | .0866 → .0833 | .0213 → .0465 | 94.13% | 100% |
| Burgers u | .3044 → .3468 | .3106 → .2289 | 96.88% | 100% |
| Buckley–Leverett saturation | .2845 → .2680 | .0138 → .0198 | 93.00% | 25.00% |
| Shallow-water depth | .1530 → .1665 | .0381 → .0266 | 95.25% | 43.75% |
| Shallow-water velocity | .1413 → .1523 | .0304 → .0361 | 98.50% | 100% |

**Why report both quantities?** For shallow-water velocity the ratio fell from 4.65 to 4.22 because disagreement increased faster than error. For Burgers, complete shock coverage came with a mean interval width of 2.61 for a solution spanning only 0 to 1. The Buckley–Leverett shock shows a different failure. All three penalised models erred in the same direction at each of 32 positions, and the mean pairwise spatial correlation of signed errors was 0.9986. These observations do not identify a causal mechanism.

### Definitions and design

All data are dimensionless. Each initial step sits at x = 0.5 on [0,1]. Exact entropy solutions are evaluated at 800 cell centres. The shock window extends 0.02 either side of the exact right-moving shock (32 points). The window was chosen for diagnosis and was never given to the networks. Outside includes contacts and rarefactions. Seeds 17, 18 and 19 share the collocation design, network family and optimiser within each case. The weight comparison is paired by initialisation.

* Burgers uses flux u²/2 and initial states (1,0).
* Buckley–Leverett uses flux u²/[u²+(1−u)²] and states (1,0). Invert the high-saturation branch of the flux derivative up to the tangent state 1/√2. A shock then connects to zero.
* Shallow water uses gravity 1, depths 2 and 1, initial velocity zero. The reference joins a left expansion fan and a right shock.
* Euler uses Sod data (1,0,1) and (0.125,0,0.1) with gamma 1.4. The reference uses a pressure root and the wave relations.

The 18 new runs use one hidden layer with 16 tanh units, 240 sampled rectangles and three-point Gauss quadrature on each face. The loss sums mean squared conservation imbalance per unit area, 40 times initial and boundary squared error and optionally mean squared positive mathematical entropy imbalance. Scalar entropy is u²/2, and shallow-water entropy is mechanical energy. Only one entropy pair is enforced. This does not ensure entropy admissibility for a nonconvex flux. Six saved Euler runs use a two-layer strong-form PINN with a physical entropy penalty of opposite sign convention. Do not attribute between-equation differences solely to the physics. All runs reached their iteration limits (450 new, 1500 Euler). Scalar overshoots were retained, including unphysical saturation outside [0,1].

For member errors e and their pointwise mean d, sample spread s across three seeds obeys mean(e²) = d² + 2s²/3. The common MSE fraction averages d² over space and divides by average member MSE. This identity is exact. The empirical d includes sampling error and does not identify population bias. Pairwise correlations compare signed error shapes across space. The median pointwise BSR uses |d|/(s+1e−8). The chart uses a separate aggregate ratio sqrt(mean(d²)/mean(s²)). Neither ratio is an interval coverage probability.

For each field and penalty, the multiplier is the 95th percentile of |d|/(s+1e−6) over times .05, .075 and .10. Later intervals use the ensemble mean plus or minus that multiplier times (s+1e−6). The interval score equals width plus 40 times distance outside. Smaller scores are better. This benchmark uses empirical rescaling, separate from the previous Bayesian calibration. Later reference profiles were withheld from calibration, but all times share a trajectory and lie inside the physics training domain. No independent-case coverage guarantee follows. No bias correction was fitted.

### Reproduction

Extract this directory and run from it with Python, NumPy, SciPy, Matplotlib and threadpoolctl. The saved checkpoints are sufficient.

1. Run `python analysis.py` for diagnostics.csv and profiles.csv.
2. Run `python bands.py` for coverage.csv.
3. Run `python check.py` to check analytical derivatives, shock balances and saved Euler errors and regenerate Shared_error.png.
4. Optional retraining in a separate copy uses `python train.py Burgers`, `python train.py Buckley` and `python train.py Water`. The included train_euler.py recreates the earlier six models in memory. Saved checkpoints retain the original results. Solver paths may vary across platforms.

Before a confirmatory study, freeze the architecture, training budget, windows, metrics and interval correction. Vary independent initial states and collocation designs. Split by complete initial-value problem and assess paired differences at the case level. Do not treat adjacent grid points as independent trials. Compare any signed bias correction against both unchanged and width-only intervals at matched coverage.

### Related work

* [Psaros et al., JCP 2023](https://doi.org/10.1016/j.jcp.2022.111902) surveys uncertainty methods and calibration in scientific machine learning.
* [De Ryck, Mishra and Molinaro](https://arxiv.org/abs/2207.08483) study weak PINNs for entropy solutions.
* [Flow-Dependent Reliability](https://doi.org/10.1175/BAMS-D-17-0027.1) discusses spread and ensemble error. This pilot uses a descriptive inverse ratio without exchangeability assumptions.
* [Weak and entropy PINNs, preprint](https://arxiv.org/abs/2603.24819) studies related benchmarks. Neither the ratio nor the benchmark selection is claimed as novel.
