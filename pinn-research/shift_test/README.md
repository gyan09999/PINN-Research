# Does one displaced profile explain ensemble disagreement?

In this five-member ensemble, closer agreement sometimes makes the mean less accurate. For Euler velocity, seed 41 contributes 77.6% of squared deviations. Aligning it with the other four removes 98.5% of its squared disagreement but raises ensemble RMSE by 7.7%. For Buckley–Leverett saturation, alignment improves RMSE by 14.2%. Keep influential members until reference comparisons show how they affect prediction.

## Results on cases 101–200

Shift and offset gains are percentage reductions in mean squared disagreement with the other four. Positive RMSE change means worse accuracy against the reference. Brackets give conditional 95% bootstrap intervals for relative RMSE change.

| Field | Seed | Shift gain % | Offset gain % | RMSE change % [interval] |
|---|---:|---:|---:|---:|
| Buckley–Leverett saturation |43|97.4|79.8|−14.19 [−14.70, −13.69]|
| Burgers u |44|81.7|88.3|+1.17 [0.86, 1.49]|
| Shallow-water depth |45|88.3|95.8|+0.23 [−0.16, 0.67]|
| Shallow-water velocity |43|−1.8|−5.4|+0.22 [0.08, 0.37]|
| Euler density |41|90.4|87.3|+6.36 [5.83, 6.98]|
| Euler velocity |41|98.5|82.7|+7.70 [7.01, 8.49]|
| Euler pressure |41|98.8|79.5|+6.75 [6.12, 7.49]|

## Design

Use the frozen atlas at t = 0.2, seeds 41–45. The original reference mask identifies 32 cells per case within 0.02 of the shock. For each field, rank members by their sum of squared deviations from the five-member mean divided by the sum over all members on cases 1–100. The leader also ranks first on cases 101–200 for every field. For a share s expressed as a fraction, the ratio of mean sample variance after deletion to before deletion is (4/3)(1−5s/4), by recentering the remaining four deviations. The script checks this against direct deletion.

For each member, minimize squared distance to the mean of the remaining four on cases 1–100. Fit a single integer displacement d over ±32 cells, sampling the member at x+d/800, and separately fit a single additive offset. Evaluate both against unchanged peers on the remaining 100 cases. For accuracy, replace only that one member with its shifted profile and compare the new five-member mean with the original mean against reference values. This diagnostic uses the known front mask and makes no claim of a deployable correction or improved interval coverage.

Three fits reached +32. Expanding to ±49, the largest common range supported by all grids, gave +33 for saturation and +36 for Euler velocity and pressure. All seven RMSE change signs remained the same. An offset outperformed displacement for Burgers and water depth. A local shift can mimic amplitude or shape changes, so this test cannot isolate the training cause.

Resample whole evaluation cases with replacement 5,000 times, preserving the paired predictions and all 32 cells. Intervals are percentile summaries conditional on fitted shifts, selected members and trained weights. They exclude retraining uncertainty and have no multiple-comparison adjustment. These previously studied cases make this exploratory. Fields in the same system share cases. A fresh seed bank and new cases are needed for confirmation.

## Reproduce

Follow the [restoration guide](https://github.com/gyan09999/PINN-Research/blob/b239785dabcb2fd7b96fcb59eadf6e0c37fde2eb/pinn-research/GITHUB.md). From this directory run with Python and NumPy.

    python test_shift.py /path/to/pinn-original 32
    python test_shift.py /path/to/pinn-original 49

Each CSV includes all 35 field/member combinations. Filter selected = 1 for the table. The seven original atlas files passed the original SHA-256 manifest check.
