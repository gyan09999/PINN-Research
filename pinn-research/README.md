# PINN research
## Ensemble member influence and local coverage instability

[Abstract](Research_abstract.pdf) · [60-page review](Review_and_methods.pdf) · [1,000-page compendium](PINN_compendium.pdf) · [36-source matrix](Source_matrix.csv)

The study examines how removing a trained model changes uncertainty bands near discontinuities in four conservation laws. The candidate reduced sensitivity to member deletion in the seven primary fields, with mixed effects on accuracy. This is exploratory internal validation. The method has no established guarantee of shock-specific coverage.

### Experiments

| Study | Start here |
|---|---|
| Sod reference and baselines | [Numerical](Sod.ipynb), [PINN](Sod_PINN.ipynb), [hybrid](Sod_hybrid.ipynb) |
| Entropy and Bayesian calibration | [Entropy](Entropy_PINN.ipynb), [Bayesian](Bayes_Sod.ipynb) |
| Four-equation pilot | [Protocol and findings](pilot/README.md) |
| Held-out validation | [Report](validate/Validation.pdf) |
| Member influence | [Report](influence/Influence.pdf) |
| Robust estimator | [Report](robust/Estimator.pdf) |

![Member sensitivity](robust/Stability.png)

### Navigation and reproduction

The compendium contains the literature synthesis and source comparisons on pages 1–48, analytical methods on pages 49–60 and experimental appendices on pages 61–1000. See [contents](Contents.csv), [deletion index](Deletion_index.csv) and [case index](Case_index.csv).

Use [reproduction notes](replicate.txt) and the study READMEs. Run in a working copy since scripts regenerate output files. The ZIP files preserve the original distribution packages. The atlas directory contains the numerical profile arrays. The weights folder contains the checkpoints used to rebuild the atlas. SHA256SUMS covers the folder contents excluding itself.
