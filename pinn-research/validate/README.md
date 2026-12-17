# Independent-case validation
Read Validation.pdf first. Run from this folder under Python 3.12. Install requirements.txt with pip. Pretrained weights are included. Commands to reproduce tables and figure:

    python verify.py
    python score.py
    python sensitivity.py
    python resample.py
    python figure.py

Training is optional. In a copy of this directory run python model.py then python repeat.py to regenerate weights. Retraining may vary with numerical libraries. The latter is post hoc. The fixed training specification and protocol can be checked using sha256sum -c frozen.sha256. A checksum provides file integrity, not public preregistration. The report generation script requires system DejaVu fonts in the indicated paths and summarises the archived run only.

summary.csv records mean metrics except for ratio (median). Change = on minus off. Lower and upper are paired bootstrap percentile endpoints. Radius 1 denotes the whole grid. Fraction_lower counts strictly smaller on values. Interval score equals width plus 40 times distance outside. per_case.csv includes each test case. Join id with cases.csv within family and split test. File ranges.csv describes raw predictions for the first field. Families 0–3 correspond to Buckley, Burgers, Water, Euler. Weight names encode family, seed and penalty. In sensitivity.csv “all” retains all seeds, numeric entries identify an omitted seed. calibration_sensitivity.csv resamples one cell per calibration case with the same held-out problems. Case resampling does not account for retraining or new calibration data.
