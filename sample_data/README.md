# Sample Data

This directory contains a compact 30-day sample dataset for the sparse observation cases:

- `reg_1`
- `reg_3`
- `pv_3`
- `reg_pv_6`

Each case is provided as uncompressed NumPy arrays:

```text
X_train.npy
y_train.npy
X_val.npy
y_val.npy
X_test.npy
y_test.npy
config.yaml
```

## Sample Generation Summary

The compact sample data are generated from a 30-day contiguous segment of the processed phase-A voltage data. With 15-minute resolution, this corresponds to 2,880 time steps. Using the manuscript setting of a 576-step lookback window and a 96-step forecast horizon, each sample case contains 2,209 supervised windows:

```text
total windows: 2,209
train windows: 1,546
validation windows: 331
test windows: 332
```

The split is chronological rather than random, following the same data-leakage prevention principle used in the manuscript.

## Excluded Case

The `dense_oracle` case is intentionally excluded from the public sample data because it uses all available non-target phase-A voltage nodes. It is an upper-bound reference in the manuscript, not a practical sparse sensing deployment, and it would substantially increase the public sample size.

The sample tensors are intended for workflow verification and are not intended to reproduce the full numerical results reported in the manuscript.
