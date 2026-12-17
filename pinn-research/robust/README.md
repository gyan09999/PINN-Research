# PINN uncertainty band experiment
Start with Estimator.pdf. Python 3.12 with requirements.txt. Weights and nine fitted scale tables included. Run from the extracted directory.

- python experiment.py regenerates main CSVs using models trained in the previous phase.
- python verify.py independently fits and reloads the nine full-ensemble scale tables and compares them with results.csv.
- python redraw.py checks 500 changes of the calibration cell choices.
- python plot.py renders Stability.png. report.py formats archived findings using DejaVu fonts.
- sha256sum -c frozen.sha256 verifies design and evaluation code against saved hashes, not a public preregistration.

For prediction call estimator.apply(y,state) with y shaped (problems,5,800) and state loaded with numpy.load from the matching fitted archive. It returns centre, lower and upper arrays. Input profiles must be ordered by x at t=0.20 with the original grid. See verify.py for the workflow.

cases.csv rows 0–99 are development, 100–399 calibration, 400–599 evaluation within each family. test_index in case_results.csv starts at 0 for case 400. Domain [0,1], uniform centres. Family order in model.py is Buckley, Burgers, Water and Euler. Initial step is at position. Left parameter controls saturation, scalar state, depth or gas pressure respectively. See reference.py for the exact states. Only entropy-penalised checkpoints are included. results.csv includes deletion runs; A baseline, B median and MAD, C mean with development table, D median with development table. Width matching is diagnostic. bootstrap.csv uses within-case paired differences against A. stability.csv uses maximum absolute coverage difference from the full model over five omissions. All coverages are fractions. Repeated Buckley seeds share test inputs.
