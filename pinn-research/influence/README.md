# Influence audit
Read Influence.pdf. Python 3.12, versions in requirements.txt. Run from this directory. Checkpoints included.
1. python audit.py rebuilds influence.csv, counterfactuals.csv, fronts.csv, cell_sensitivity.csv. It checks all switch sums, deletion identities and previously saved Buckley leave-one-out coverage values.
2. python inspect_runs.py checks the 70 primary comparisons and writes crossed.csv.
3. python plot.py redraws Front_shift.png. report.py lays out the fixed report text and needs DejaVu fonts.
4. Optional retraining in a separate copy via extend.py and crossed.py. These overwrite the extra weights only. The original 60 checkpoints are inputs. The primary five seed groups can be regenerated using model.py. The additional seeds 101 to 110 use the same fit function. Solver trajectories can differ with library and hardware.
A switch flag of 1 uses the reduced ensemble quantity. Coverage and deviation shares are fractions. Columns ending in pp use percentage points. Original = 80 calibration cases, 100 test. Fresh = 80 and 200, with fresh calibration cells. Extended = restart all five from 600 steps with a further 1200. Seed ranges are consecutive from first_seed. Front shift is signed relative to the exact location, positive to the right. Unconstrained predictions are retained. No selection based on test labels was applied to the primary ensemble.
