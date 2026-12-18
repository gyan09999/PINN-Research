# PINN Research

This repository studies how removing one trained member from a physics-informed neural network ensemble changes uncertainty estimates near discontinuities.

## Ensemble influence experiments

- [Shift audit](pinn-research/shift_test/) and [downloadable audit](pinn-research/PINN_Shift_Audit.zip)
- [Fresh validation results](pinn-research/fresh/Results.md), [protocol](pinn-research/fresh/protocol.md) and [training data and code package with 240 checkpoints](pinn-research/PINN_Fresh_Validation.zip)

The validation uses new initializations and new evaluation cases. All 240 fits reached the 600-iteration budget. The experiments test how removing a member changes prediction error near shocks. They do not establish interval calibration.

## Research materials

- [Project guide and experiments](pinn-research/)
- [Research abstract](pinn-research/Research_abstract.pdf)
- [Review and methods](pinn-research/Review_and_methods.pdf)
- [Full compendium with numerical appendices](pinn-research/PINN_compendium.pdf)
- [Evidence matrix](pinn-research/Source_matrix.csv)
- [Reproduction instructions](pinn-research/replicate.txt)

The results are exploratory. The experiments distinguish stability under member deletion from prediction accuracy and coverage near a shock.

## Downloads and verification

See the [GitHub edition guide](pinn-research/GITHUB.md) to reconstruct the original files, including the full numerical arrays. The online PDF has been losslessly repackaged for size. The checksum manifest in the project directory covers the GitHub edition.
