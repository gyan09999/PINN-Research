# Does a high-influence member improve the mean near a shock?

This is an internal replication using new initializations and problem parameters, the earlier training design, and the same reference solvers. It tests sensitivity of accuracy to member deletion. It does not estimate predictive interval calibration.

## Design and interpretation

For each equation, train 30 small tanh networks twice from the same initializations with entropy penalty weight 0 or 1. The optimization budget is 600 L-BFGS-B iterations. A fixed iteration budget does not imply convergence. All models for one equation use the same 64 training parameters and control volumes. The penalty acts on positive integrated entropy residuals. A soft penalty does not guarantee admissibility.

Group consecutive seeds from 18001 to 18030 in blocks of five. For each field and penalty setting, select the member with the largest share of squared deviations from the ensemble mean on the first 100 cases. For each member also compute the mean of its four peers. Fit a single shift for the selected member to minimize squared disagreement with its peers over those same 100 cases. Search integer offsets from −32 to +32 inclusive, sampling the member at x + shift/800. A shift at the boundary may underestimate the best fit.

Evaluate on 300 other cases per family at time 0.2. Use the 32 cell centres within 0.02 of the exact shock on an 800-cell grid. The true shock location makes this a diagnostic. All methods use the same cases. The four systems share seed identifiers, and the fields of a system share weights. Neither grid cells nor fields are independent replications. There are six seed groups per comparison.

## Reading the data

- runs.csv contains one row per field, seed group and penalty. Positive deletion_pct means that dropping the selected member increased root mean squared error against the reference. The five delete columns correspond to seeds first_seed through first_seed + 4.
- random_pct is the arithmetic mean of the five possible percentage changes in RMSE, equivalent to deleting a uniformly random member in expectation. Positive excess_pct means the selected deletion was more harmful than that baseline. This measures the contribution to the mean, which may reflect cancellation of errors.
- variance_drop is the percentage fall in mean pointwise sample variance after deletion. test_share is a percentage of total squared deviations on the test cases. Neither statistic measures correctness.
- disagreement_gain measures the percentage reduction in squared disagreement with the other four after alignment. Positive alignment_pct means the adjusted five-model mean became less accurate. Negative disagreement_gain means the shift failed to generalize.
- summary.csv gives counts out of six and unweighted means of the six run statistics. gain_and_harm counts simultaneous reductions in disagreement and increases in RMSE. No independent replication across training designs or formal multiple-comparison testing is claimed.

## Reproduction

Use Python 3.12 and the pinned dependencies. From the extracted directory run the following commands. Existing weights allow the first two commands to be skipped. Retraining overwrites checkpoints and numerical differences may accumulate across platforms.

    OPENBLAS_NUM_THREADS=1 python train.py > train.log
    OPENBLAS_NUM_THREADS=1 python train_other.py > other.log
    OPENBLAS_NUM_THREADS=1 python evaluate.py
    OPENBLAS_NUM_THREADS=1 python checks.py

The extra overlap checks run if the original robust and validate directories are present beside this folder. The original model.py and reference.py are from [the published project](https://github.com/gyan09999/PINN-Research/tree/b239785dabcb2fd7b96fcb59eadf6e0c37fde2eb/pinn-research/robust).

Run python paired.py after evaluate.py for paired.csv. Changes compare entropy weight 1 against 0 within each matched seed group. The selected member can differ between settings. The excess change is in percentage points. Min and max describe the six observed changes.
