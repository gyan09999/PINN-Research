# When does the most influential member help?

The sign depends on the equation. In Buckley–Leverett saturation, removing the member with the largest variance contribution improved shock-region accuracy in five of six groups under each penalty setting. For Euler velocity, removal harmed accuracy in all six groups without the penalty and four of six with it. With entropy regularization, the selected deletion cut average variance by 71.5% for saturation and 49.4% for Euler velocity. Thus a large reduction in ensemble spread does not determine whether the mean improves.

## Change in shock-region RMSE after deletion

Each row averages six groups. Positive values mean worse accuracy. The random baseline averages all five possible deletions per group. The last column counts how often shifting the selected profile closer to its peers reduced disagreement but worsened the ensemble mean against the reference.

| Field | Penalty | Selected | Random | Deletion hurt | Alignment reduced disagreement but hurt accuracy |
|---|---:|---:|---:|---:|---:|
| Buckley saturation | 0 | -9.60% | +0.82% | 1/6 | 2/6 |
| Buckley saturation | 1 | -9.74% | +1.03% | 1/6 | 0/6 |
| Burgers u | 0 | +0.46% | +0.04% | 4/6 | 4/6 |
| Burgers u | 1 | +0.25% | +0.04% | 3/6 | 3/6 |
| Water depth | 0 | +0.37% | +0.03% | 4/6 | 2/6 |
| Water depth | 1 | +0.08% | +0.04% | 5/6 | 3/6 |
| Water velocity | 0 | +0.69% | +0.03% | 4/6 | 2/6 |
| Water velocity | 1 | -0.31% | +0.03% | 1/6 | 0/6 |
| Euler density | 0 | +0.48% | +0.06% | 3/6 | 3/6 |
| Euler density | 1 | +1.97% | +0.09% | 4/6 | 4/6 |
| Euler velocity | 0 | +5.11% | +0.07% | 6/6 | 6/6 |
| Euler velocity | 1 | +4.07% | +0.17% | 4/6 | 4/6 |
| Euler pressure | 0 | +2.62% | +0.03% | 4/6 | 4/6 |
| Euler pressure | 1 | +4.84% | +0.07% | 5/6 | 5/6 |

## What replicated

The earlier Euler velocity result recurred with both penalty settings. The effect can arise without the entropy penalty. For every field, the change in selected-versus-random deletion cost when switching on entropy took both signs across seed groups. This comparison allows reselection, so it measures the behavior of a selection rule, not the penalty effect on a fixed individual.

The selected member may cancel a systematic error in its peers even if its own prediction is poor. No claim of superior physical fidelity follows from its contribution to the mean. A useful follow-up is to compare member error and peer error direction under independently resampled training volumes.

## Scope

All 240 fits hit the 600-iteration limit. This is a fixed-budget comparison with six groups per condition, fresh cases and initializations, shared training inputs and the original reference implementation. It is exploratory internal validation. No claim of improved uncertainty coverage or mathematical novelty is made. See protocol.md for the design and checks.txt for verification. The archive contains all weights, code, case parameters and results.
